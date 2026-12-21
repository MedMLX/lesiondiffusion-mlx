"""MedMLX file runner for the pinned upstream LMNet and LINet pipeline.

``run`` takes a CT and an organ mask as NIfTI files, standardizes them to a RAS 1 mm
grid, and writes a CT with one synthetic lesion plus the lesion and organ masks. The
lesion shape comes from LMNet, or from a supplied lesion mask that LINet inpaints
directly. Geometry, options, and output compositing live in private submodules while
all public symbols remain exported here. Research software: outputs are synthetic and
need human review.
"""

from __future__ import annotations

import gc
import math
import os
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self, cast

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration, physical_extent_mm
from medmlx_core.errors import InvalidInputError, MedmlxError, ModelExecutionError
from medmlx_core.files import input_file, output_targets
from medmlx_core.outputs import artifact
from medmlx_core.postprocess import keep_largest_component
from medmlx_core.runtime import CACHE_LIMIT_VARIABLE, import_mlx
from medmlx_core.weights import weights_dir, weights_revision

from lesiondiffusion_mlx._arrays import BoolArray, FloatArray, HostArray, NumericArray
from lesiondiffusion_mlx._geometry import (
    Geometry,
    linet_latent_window,
    require_linet_coverage,
)
from lesiondiffusion_mlx._geometry import (
    StandardizedVolume as StandardizedVolume,
)
from lesiondiffusion_mlx._geometry import (
    bbox_mask as bbox_mask,
)
from lesiondiffusion_mlx._geometry import (
    bbox_slices as bbox_slices,
)
from lesiondiffusion_mlx._geometry import (
    lesion_box as lesion_box,
)
from lesiondiffusion_mlx._geometry import (
    prepare_geometry as _prepare_geometry_impl,
)
from lesiondiffusion_mlx._geometry import (
    prepare_lesion_mask as _prepare_lesion_mask_impl,
)
from lesiondiffusion_mlx._geometry import (
    prepare_organ_mask as prepare_organ_mask,
)
from lesiondiffusion_mlx._geometry import (
    resolve_bbox_center as resolve_bbox_center,
)
from lesiondiffusion_mlx._options import (
    DECODER_REACH_VOXELS as DECODER_REACH_VOXELS,
)
from lesiondiffusion_mlx._options import (
    DEFAULT_DIFFUSION_STEPS as DEFAULT_DIFFUSION_STEPS,
)
from lesiondiffusion_mlx._options import (
    DEFAULT_INFERENCE_MODE as DEFAULT_INFERENCE_MODE,
)
from lesiondiffusion_mlx._options import (
    DEFAULT_OUTPUT_REGION as DEFAULT_OUTPUT_REGION,
)
from lesiondiffusion_mlx._options import (
    DEFAULT_SEED as DEFAULT_SEED,
)
from lesiondiffusion_mlx._options import (
    LESION_MASK,
    ORGAN_MASK,
    RAW_SYNTHETIC_CT,
    SYNTHETIC_CT,
    PathArg,
    linet_attributes,
    lmnet_attributes,
    parse_options,
    resolved_steps,
    structured_report,
)
from lesiondiffusion_mlx._options import (
    LOCALIZATION_MARGIN_MM as LOCALIZATION_MARGIN_MM,
)
from lesiondiffusion_mlx._options import (
    MODEL_ID as MODEL_ID,
)
from lesiondiffusion_mlx._options import (
    SOURCE_INFERENCE_STAGES as SOURCE_INFERENCE_STAGES,
)
from lesiondiffusion_mlx._options import (
    SOURCE_ORGAN_LABELS as SOURCE_ORGAN_LABELS,
)
from lesiondiffusion_mlx._options import (
    SOURCE_REF as SOURCE_REF,
)
from lesiondiffusion_mlx._options import (
    TOKENIZER_FILE as TOKENIZER_FILE,
)
from lesiondiffusion_mlx._options import (
    WARNING as WARNING,
)
from lesiondiffusion_mlx._options import (
    WEIGHT_STAGES as WEIGHT_STAGES,
)
from lesiondiffusion_mlx._options import (
    WEIGHTS_HINT as WEIGHTS_HINT,
)
from lesiondiffusion_mlx._options import (
    GenerationSpec as GenerationSpec,
)
from lesiondiffusion_mlx._options import (
    LesionDiffusionOptions as LesionDiffusionOptions,
)
from lesiondiffusion_mlx._options import (
    NativeRuntime as NativeRuntime,
)
from lesiondiffusion_mlx._options import (
    OutputValidation as OutputValidation,
)
from lesiondiffusion_mlx._options import (
    RunDetails as RunDetails,
)
from lesiondiffusion_mlx._options import (
    RunResult as RunResult,
)
from lesiondiffusion_mlx._options import (
    VqSelection as VqSelection,
)
from lesiondiffusion_mlx._options import (
    json_safe as _json_safe,
)
from lesiondiffusion_mlx._options import (
    load_stage as load_stage,
)
from lesiondiffusion_mlx._options import (
    require_weights as require_weights,
)
from lesiondiffusion_mlx._options import (
    source_organ_label as source_organ_label,
)
from lesiondiffusion_mlx._outputs import (
    apply_lesion_change as apply_lesion_change,
)
from lesiondiffusion_mlx._outputs import (
    input_grid as _input_grid,
)
from lesiondiffusion_mlx._outputs import (
    localize_output as localize_output,
)
from lesiondiffusion_mlx._outputs import (
    materialize_arrays as materialize_arrays,
)
from lesiondiffusion_mlx._outputs import (
    output_paths as output_paths,
)
from lesiondiffusion_mlx._scaled_vq import ScaledVqDecoder
from lesiondiffusion_mlx._slab_vq import SlabVqAutoencoder, require_slab_capacity
from lesiondiffusion_mlx._spatial import resize_nearest

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array, Dtype

from lesiondiffusion_mlx.mlx_model import (
    LINET_CONFIG,
    LMNET_CONFIG,
    BiomedTextEncoder,
    LdmUnet,
    VqAutoencoder,
    nax_available,
)
from lesiondiffusion_mlx.mlx_pipeline import (
    LINET_CROP,
    LMNET_CROP,
    encode_attributes,
    encode_source,
    piecewise_ct,
    ras_to_source,
    source_crop,
    source_to_ras,
)
from lesiondiffusion_mlx.mlx_sampling import (
    DdimSampler,
    Dpmpp2mSampler,
)

# Measured defaults. Scaled decoder: a 4 GiB cap was swept against the native default
# and 2, 1 and 0 GiB (docs/technical.md); it cut process footprint 11.124 to 6.907 GB
# with no established latency cost. Slab VQ: the stage profiles and slab measurements
# in docs/technical.md were taken with a 1 GiB cap (no sweep of other values).
# MEDMLX_MLX_CACHE_LIMIT_MB replaces either default.
_SCALED_CACHE_LIMIT_BYTES: Final = 4 << 30
_SLAB_CACHE_LIMIT_BYTES: Final = 1 << 30
# The whole-volume VQ peaks at about this many full-resolution 96-channel FP32
# activations. With NAX (M5 Max, "Slab measurements on M5 Max" in docs/technical.md)
# 93.3 GB on 440x440x248 is 5.1; without it (M1 Max, "Whole-volume stage peaks on
# M1 Max") 2.31 GB per million voxels is 6.0.
_WHOLE_VQ_ACTIVATIONS_NAX: Final = 5
_WHOLE_VQ_ACTIVATIONS: Final = 6
_VQ_CHANNELS: Final = 96
# Measured peak_memory_gb covers a 160x160x128 1 mm RAS crop (AMOS case 0008).
_REFERENCE_VOXELS: Final = 160 * 160 * 128
# Slab VQ avoids whole-volume 96-channel activations, but _decode_ct still holds
# the decoded CT and its piecewise_ct remapping in float32 simultaneously.
_SLAB_FLOAT32_BUFFERS: Final = 2

MODEL: Final[ModelDeclaration] = {
    "id": MODEL_ID,
    "label": "LesionDiffusion CT lesion insertion",
    "task": "generation",
    "run": "lesiondiffusion_mlx.medmlx:run",
    "validate_arguments": "lesiondiffusion_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "lesiondiffusion_mlx.medmlx:estimate_peak_bytes",
    "cohort": "lesiondiffusion_mlx.medmlx:load_model",
    "summary": (
        "Insert one phenotype-controlled synthetic lesion into a CT, given a binary organ "
        "mask, or inpaint a supplied binary lesion mask. Outputs use a RAS 1 mm grid."
    ),
    # README: conditioned mode (the larger of the two modes, with its FP32 VQ decoder),
    # 200 steps, 160x160x128 RAS 1 mm AMOS case 0008 crop, M5 Max.
    "peak_memory_gb": 5.36,
    "example_arguments": {
        "image_path": "ct_1mm_ras.nii.gz",
        "organ_mask_path": "liver_mask.nii.gz",
        "output_dir": "lesiondiffusion_out",
        "organ": "liver",
        "lesion_type": "tumor",
        "bbox_size_mm": [30, 30, 20],
        "placement": "inside_parenchyma",
    },
}


@dataclass(frozen=True, slots=True)
class _PreparedIdentity:
    """Process-local input/model identity without reading or digesting file contents."""

    files: tuple[tuple[str, int, int, int, int, int], ...]
    organ: str
    inference_mode: str
    decoder_mode: str
    vq_mode: str
    output_region: str


def prepare_geometry(
    *,
    source: Path,
    supplied_mask: Path,
    options: LesionDiffusionOptions,
    supplied_anatomy: Path | None = None,
    supplied_lesion: Path | None = None,
) -> Geometry:
    """Standardize inputs and place the lesion box using current crop constants."""
    return _prepare_geometry_impl(
        source=source,
        supplied_mask=supplied_mask,
        options=options,
        supplied_anatomy=supplied_anatomy,
        supplied_lesion=supplied_lesion,
        lmnet_crop=LMNET_CROP,
        linet_crop=LINET_CROP,
    )


def prepare_lesion_mask(
    *,
    reference: StandardizedVolume,
    supplied_mask: Path,
    organ_mask: BoolArray,
    resampling: Literal["source", "affine"] = "source",
) -> tuple[BoolArray, dict[str, object]]:
    """Load a supplied binary lesion mask using current LINet crop constants."""
    return _prepare_lesion_mask_impl(
        reference=reference,
        supplied_mask=supplied_mask,
        organ_mask=organ_mask,
        resampling=resampling,
        linet_crop=LINET_CROP,
    )


@dataclass(slots=True)
class _PreparedState:
    """One host's bounded in-memory preparation, released with its session."""

    geometry: Geometry | None = None
    latent: Array | None = None
    reconstruction: FloatArray | None = None


class _Preparation:
    """One CT's validated geometry, pristine latent and reconstruction, owned by a model."""

    def __init__(self) -> None:
        self._identity: _PreparedIdentity | None = None
        self.state = _PreparedState()

    def bind(self, files: Sequence[Path], options: LesionDiffusionOptions) -> None:
        """Reject changed files/settings before any cached data can be reused."""
        records: list[tuple[str, int, int, int, int, int]] = []
        for path in files:
            resolved = path.resolve()
            stat = resolved.stat()
            records.append((
                str(resolved), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                stat.st_dev, stat.st_ino,
            ))
        identity = _PreparedIdentity(
            tuple(records), options.organ, options.inference_mode,
            options.decoder_mode, options.vq_mode, options.output_region,
        )
        if self._identity is not None and self._identity != identity:
            raise InvalidInputError(
                "LesionDiffusion model inputs, weights or execution modes changed; "
                "load a new model for another CT, lesion mask or mode"
            )
        self._identity = identity


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object],
    reference_peak_bytes: int | None = None,
) -> int | None:
    """Project LesionDiffusion MLX peak bytes on the standardized 1 mm RAS grid."""
    if (
        reference_peak_bytes is None
        or type(reference_peak_bytes) is not int
        or reference_peak_bytes <= 0
        or arguments.get("weights_path") is not None
    ):
        return None
    image = next((item for item in images if item["parameter"] == "image_path"), None)
    if image is None:
        return None
    shape, spacing = image["shape"], image["spacing_mm"]
    if spacing is None or any(type(dim) is not int for dim in shape):
        return None
    if any(
        isinstance(cast(object, mm), bool)
        or not isinstance(cast(object, mm), int | float)
        for mm in spacing
    ):
        return None
    extent = physical_extent_mm(image)
    if extent is None:
        return None
    inference_mode = arguments.get("inference_mode", DEFAULT_INFERENCE_MODE)
    decoder_mode = arguments.get("decoder_mode", "reference")
    vq_mode = arguments.get("vq_mode", "auto")
    if inference_mode not in {"conditioned", "source"}:
        return None
    if decoder_mode not in {"reference", "scaled_fp16"}:
        return None
    if vq_mode not in {"auto", "whole", "slab"}:
        return None
    if decoder_mode == "scaled_fp16" and inference_mode != "conditioned":
        return None
    if vq_mode == "slab" and (inference_mode != "conditioned" or decoder_mode != "reference"):
        return None
    # Standardization rounds to the nearest 1 mm grid, then pads odd axes to even.
    grid = (max(1, round(x)) for x in extent)
    voxels = math.prod(n + n % 2 for n in grid)
    extra = max(0, voxels - _REFERENCE_VOXELS)
    half = inference_mode == "source" or decoder_mode == "scaled_fp16"
    element_bytes = 2 if half else 4
    use_slab = vq_mode == "slab"
    if vq_mode == "auto" and inference_mode == "conditioned" and decoder_mode == "reference":
        working_set = device.get("max_recommended_working_set_size")
        min_whole_vq = _WHOLE_VQ_ACTIVATIONS_NAX * voxels * _VQ_CHANNELS * element_bytes
        if type(working_set) is int and working_set > 0 and min_whole_vq > working_set:
            use_slab = True
    if use_slab:
        return reference_peak_bytes + 4 * _SLAB_FLOAT32_BUFFERS * extra
    return reference_peak_bytes + _WHOLE_VQ_ACTIVATIONS * _VQ_CHANNELS * element_bytes * extra


def validate_arguments(
    *,
    anatomy_mask_path: PathArg | None = None,
    lesion_mask_path: PathArg | None = None,
    organ: str,
    lesion_type: str,
    bbox_size_mm: Sequence[float] | None = None,
    placement: str,
    shape: str = "irregular",
    density: str = "hypodense lesion",
    density_variation: str = "heterogeneous",
    enhancement: str = "non-contrast CT",
    surface: str = "ill-defined margin",
    adjacent_relationship: str = "no close relationship with surrounding organs",
    specific_features: str = "",
    bbox_center_voxel: Sequence[int] | None = None,
    diffusion_steps: int | None = None,
    lmnet_diffusion_steps: int | None = None,
    linet_diffusion_steps: int | None = None,
    sampler: str | None = None,
    decoder_mode: str = "reference",
    vq_mode: str = "auto",
    preset: Literal["default", "fast"] = "default",
    seed: int = DEFAULT_SEED,
    inference_mode: str = DEFAULT_INFERENCE_MODE,
    output_region: str = DEFAULT_OUTPUT_REGION,
    **_: object,
) -> None:
    """Validate bound LesionDiffusion arguments without touching files, weights, or MLX."""
    if anatomy_mask_path is not None and lesion_mask_path is not None:
        raise InvalidInputError(
            "LesionDiffusion anatomy_mask_path conditions only LMNet, which "
            "lesion_mask_path skips; omit anatomy_mask_path"
        )
    parse_options(
        organ=organ,
        lesion_type=lesion_type,
        bbox_size_mm=bbox_size_mm,
        placement=placement,
        shape=shape,
        density=density,
        density_variation=density_variation,
        enhancement=enhancement,
        surface=surface,
        adjacent_relationship=adjacent_relationship,
        specific_features=specific_features,
        bbox_center_voxel=bbox_center_voxel,
        diffusion_steps=diffusion_steps,
        lmnet_diffusion_steps=lmnet_diffusion_steps,
        linet_diffusion_steps=linet_diffusion_steps,
        sampler=sampler,
        decoder_mode=decoder_mode,
        vq_mode=vq_mode,
        preset=preset,
        seed=seed,
        inference_mode=inference_mode,
        output_region=output_region,
        lesion_mask_supplied=lesion_mask_path is not None,
    )


def run(
    *,
    image_path: PathArg,
    organ_mask_path: PathArg,
    anatomy_mask_path: PathArg | None = None,
    lesion_mask_path: PathArg | None = None,
    output_dir: PathArg,
    weights_path: PathArg | None = None,
    organ: str,
    lesion_type: str,
    bbox_size_mm: Sequence[float] | None = None,
    placement: str,
    shape: str = "irregular",
    density: str = "hypodense lesion",
    density_variation: str = "heterogeneous",
    enhancement: str = "non-contrast CT",
    surface: str = "ill-defined margin",
    adjacent_relationship: str = "no close relationship with surrounding organs",
    specific_features: str = "",
    bbox_center_voxel: Sequence[int] | None = None,
    diffusion_steps: int | None = None,
    lmnet_diffusion_steps: int | None = None,
    linet_diffusion_steps: int | None = None,
    sampler: str | None = None,
    decoder_mode: str = "reference",
    vq_mode: str = "auto",
    preset: Literal["default", "fast"] = "default",
    seed: int = DEFAULT_SEED,
    inference_mode: str = DEFAULT_INFERENCE_MODE,
    output_region: str = DEFAULT_OUTPUT_REGION,
    overwrite: bool = False,
) -> RunResult:
    """Insert one synthetic lesion into a CT and write NIfTI outputs.

    Supply a lesion size to generate a mask, or a lesion mask to inpaint a
    known shape. The CT and masks must be finite, axis-aligned volumes that
    share a grid after reorientation and resampling to 1 mm RAS.

    Args:
        image_path: 3D CT in Hounsfield units, stored as .nii or .nii.gz.
        organ_mask_path: Binary NIfTI mask of the target organ (1) and background (0).
        anatomy_mask_path: Optional 104-label anatomy map for mask generation.
            Omit when supplying a lesion mask.
        lesion_mask_path: Binary NIfTI lesion mask to inpaint. The mask determines
            the box and skips mask generation. Omit both box arguments,
            anatomy_mask_path and lmnet_diffusion_steps.
        output_dir: Directory for the synthetic CT and masks, created if missing.
        weights_path: Folder containing model.safetensors and tokenizer.json.
            Omit to download the model automatically.
        organ: Target organ name from SOURCE_ORGAN_LABELS, such as "liver".
        lesion_type: Nonempty text describing the lesion, such as "tumor".
        bbox_size_mm: Box dimensions [X, Y, Z] in millimeters, each at least 2.
            Required for mask generation and incompatible with lesion_mask_path.
        placement: One of "inside_parenchyma", "protruding_from_parenchyma",
            "within_lumen" or "wall_thickening".
        shape: Text describing the lesion shape.
        density: Text describing lesion attenuation relative to the surrounding tissue.
        density_variation: Text describing how attenuation varies within the lesion.
        enhancement: Text describing the contrast phase or enhancement pattern.
        surface: Text describing the lesion margin.
        adjacent_relationship: Text describing how the lesion relates to nearby organs.
        specific_features: Optional text describing other lesion features.
        bbox_center_voxel: Nonnegative integer [I, J, K] indices on the 1 mm RAS
            grid. Omit for automatic placement or when supplying a lesion mask.
        diffusion_steps: Sampling steps for both stages unless overridden per stage.
            The default preset uses 200.
        lmnet_diffusion_steps: Step override for mask generation only.
            Omit when supplying a lesion mask.
        linet_diffusion_steps: Step override for CT inpainting only.
        sampler: "ddim" or "dpmpp_2m". Source mode requires "ddim".
        decoder_mode: "reference" or "scaled_fp16". The latter requires
            conditioned mode and enabled neural accelerators.
        vq_mode: "whole" processes the full volume. "slab" streams axial slabs
            in conditioned mode with the reference decoder. "auto" checks memory
            and uses slabs if needed and supported.
        preset: "default" uses DDIM. "fast" requires conditioned mode and defaults
            to DPM-Solver++ with 10 steps per stage, or 5 inpainting steps with a
            supplied lesion mask. Explicit sampler and step choices take precedence.
        seed: Integer sampling seed from 0 through 2**32 - 1.
        inference_mode: "conditioned" uses the inpainting network's text context.
            "source" follows the upstream inference configuration.
        output_region: "full" reconstructs the entire CT. "box" blends the
            reconstruction into the input near the box. "lesion" applies the
            change only within 33 voxels of the lesion along each axis.
        overwrite: Allow replacement of existing outputs.
    """
    options = parse_options(
        organ=organ,
        lesion_type=lesion_type,
        bbox_size_mm=bbox_size_mm,
        placement=placement,
        shape=shape,
        density=density,
        density_variation=density_variation,
        enhancement=enhancement,
        surface=surface,
        adjacent_relationship=adjacent_relationship,
        specific_features=specific_features,
        bbox_center_voxel=bbox_center_voxel,
        diffusion_steps=diffusion_steps,
        lmnet_diffusion_steps=lmnet_diffusion_steps,
        linet_diffusion_steps=linet_diffusion_steps,
        sampler=sampler,
        decoder_mode=decoder_mode,
        vq_mode=vq_mode,
        preset=preset,
        seed=seed,
        inference_mode=inference_mode,
        output_region=output_region,
        lesion_mask_supplied=lesion_mask_path is not None,
    )
    return _generate(
        None,
        options,
        image_path=image_path,
        organ_mask_path=organ_mask_path,
        anatomy_mask_path=anatomy_mask_path,
        lesion_mask_path=lesion_mask_path,
        output_dir=output_dir,
        weights_path=weights_path,
        overwrite=overwrite,
    )


class LesionDiffusionModel:
    """Repeated LesionDiffusion draws on one CT and supplied lesion mask."""

    def __init__(self, *, weights_path: PathArg | None = None) -> None:
        """Resolve (downloading if omitted) the weights folder; nothing is prepared yet."""
        self._folder = weights_dir(MODEL_ID) if weights_path is None else weights_path
        self._preparation: _Preparation | None = _Preparation()

    def run(
        self,
        *,
        image_path: PathArg,
        organ_mask_path: PathArg,
        lesion_mask_path: PathArg,
        output_dir: PathArg,
        organ: str,
        lesion_type: str,
        placement: str,
        shape: str = "irregular",
        density: str = "hypodense lesion",
        density_variation: str = "heterogeneous",
        enhancement: str = "non-contrast CT",
        surface: str = "ill-defined margin",
        adjacent_relationship: str = "no close relationship with surrounding organs",
        specific_features: str = "",
        diffusion_steps: int | None = None,
        linet_diffusion_steps: int | None = None,
        sampler: str | None = None,
        decoder_mode: str = "reference",
        vq_mode: str = "auto",
        preset: Literal["default", "fast"] = "default",
        seed: int = DEFAULT_SEED,
        inference_mode: str = DEFAULT_INFERENCE_MODE,
        output_region: str = DEFAULT_OUTPUT_REGION,
        overwrite: bool = False,
    ) -> RunResult:
        """Draw one lesion into the bound CT; see :func:`run` for each argument."""
        preparation = self._preparation
        if preparation is None:
            raise RuntimeError("LesionDiffusion model is closed")
        options = parse_options(
            organ=organ,
            lesion_type=lesion_type,
            bbox_size_mm=None,
            placement=placement,
            shape=shape,
            density=density,
            density_variation=density_variation,
            enhancement=enhancement,
            surface=surface,
            adjacent_relationship=adjacent_relationship,
            specific_features=specific_features,
            bbox_center_voxel=None,
            diffusion_steps=diffusion_steps,
            lmnet_diffusion_steps=None,
            linet_diffusion_steps=linet_diffusion_steps,
            sampler=sampler,
            decoder_mode=decoder_mode,
            vq_mode=vq_mode,
            preset=preset,
            seed=seed,
            inference_mode=inference_mode,
            output_region=output_region,
            lesion_mask_supplied=True,
        )
        return _generate(
            preparation,
            options,
            image_path=image_path,
            organ_mask_path=organ_mask_path,
            anatomy_mask_path=None,
            lesion_mask_path=lesion_mask_path,
            output_dir=output_dir,
            weights_path=self._folder,
            overwrite=overwrite,
        )

    def close(self) -> None:
        """Release the retained preparation; later :meth:`run` calls raise."""
        self._preparation = None

    def __enter__(self) -> Self:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(*, weights_path: PathArg | None = None) -> LesionDiffusionModel:
    """Return a model for repeated draws on one CT and supplied lesion mask."""
    return LesionDiffusionModel(weights_path=weights_path)


def draw_lesion_masks(
    *,
    image_path: PathArg,
    organ_mask_path: PathArg,
    anatomy_mask_path: PathArg | None = None,
    weights_path: PathArg | None = None,
    organ: str,
    lesion_type: str,
    bbox_size_mm: Sequence[float],
    bbox_center_voxel: Sequence[int],
    seeds: Sequence[int],
    shape: str = "irregular",
    enhancement: str = "non-contrast CT",
    surface: str = "ill-defined margin",
    adjacent_relationship: str = "no close relationship with surrounding organs",
    specific_features: str = "",
    diffusion_steps: int | None = None,
    sampler: str | None = None,
    preset: Literal["default", "fast"] = "default",
    inference_mode: str = DEFAULT_INFERENCE_MODE,
) -> list[BoolArray]:
    """Draw LMNet lesion masks for several seeds in one box, without inpainting."""
    if cast(object, bbox_center_voxel) is None:
        raise InvalidInputError("LesionDiffusion mask draws need bbox_center_voxel")
    if isinstance(seeds, str | bytes) or not isinstance(cast(object, seeds), Sequence) or not seeds:
        raise InvalidInputError("LesionDiffusion seeds must be a nonempty sequence")
    # Density and placement validate here but do not reach LMNet (see ``lmnet_attributes``).
    draws = [
        parse_options(
            organ=organ,
            lesion_type=lesion_type,
            bbox_size_mm=bbox_size_mm,
            placement="inside_parenchyma",
            shape=shape,
            density="hypodense lesion",
            density_variation="heterogeneous",
            enhancement=enhancement,
            surface=surface,
            adjacent_relationship=adjacent_relationship,
            specific_features=specific_features,
            bbox_center_voxel=bbox_center_voxel,
            diffusion_steps=diffusion_steps,
            sampler=sampler,
            preset=preset,
            seed=seed,
            inference_mode=inference_mode,
        )
        for seed in seeds
    ]
    options = draws[0]
    source, supplied_mask = _scan_paths(image_path, organ_mask_path)
    anatomy_path = (
        input_file("anatomy_mask_path", anatomy_mask_path)
        if anatomy_mask_path is not None
        else None
    )
    folder = weights_dir(MODEL_ID) if weights_path is None else weights_path
    directory = require_weights(folder, inference_mode=options.inference_mode)
    try:
        geometry = prepare_geometry(
            source=source,
            supplied_mask=supplied_mask,
            supplied_anatomy=anatomy_path,
            options=options,
        )
        organ_id, _ = source_organ_label(options.organ)
        report = structured_report(
            image_data=cast(NumericArray, geometry.reference.data),
            organ_mask=geometry.organ_mask,
            organ_label=organ_id,
            center=geometry.center,
            bbox_size=geometry.bbox_size_voxel,
            options=options,
        )
        attributes = cast(dict[str, object], cast(list[object], report[str(organ_id)])[2])
        mx = import_mlx()
        organ_source = ras_to_source(geometry.organ_mask).astype(bool)
        anatomy = (
            ras_to_source(geometry.anatomy_mask)
            if geometry.anatomy_mask is not None
            else organ_source.astype(np.uint8) * organ_id
        )
        draw, _ = _lmnet_sampler(
            organ_source,
            ras_to_source(geometry.bbox_mask) == 2,
            options,
            lmnet_attributes(attributes, options),
            directory,
            directory / TOKENIZER_FILE,
            mx,
            anatomy=anatomy,
        )
        masks: list[BoolArray] = []
        try:
            for item in draws:
                mx.random.seed(item.seed)
                lesion, _ = draw()
                mask = source_to_ras(lesion)[_input_grid(geometry.output_reference)].astype(bool)
                if not np.any(mask):
                    raise ModelExecutionError(
                        "LesionDiffusion mask output does not contain lesion label 2"
                    )
                masks.append(mask)
        finally:
            del draw
            gc.collect()
            mx.clear_cache()
    except MedmlxError:
        raise
    except RuntimeError as exc:
        raise ModelExecutionError(f"LesionDiffusion failed during execution: {exc}") from exc
    return masks


def _scan_paths(image_path: PathArg, organ_mask_path: PathArg) -> tuple[Path, Path]:
    """Resolve the CT and organ mask paths and require both files."""
    return input_file("image_path", image_path), input_file("organ_mask_path", organ_mask_path)


def _run_paths(
    *,
    image_path: PathArg,
    organ_mask_path: PathArg,
    anatomy_mask_path: PathArg | None,
    lesion_mask_path: PathArg | None,
    output_dir: PathArg,
    output_region: str,
    overwrite: bool,
) -> tuple[Path, Path, Path | None, Path | None, dict[str, Path]]:
    """Resolve input and output paths and prevent output collisions."""
    source, supplied_mask = _scan_paths(image_path, organ_mask_path)
    anatomy_path = (
        input_file("anatomy_mask_path", anatomy_mask_path)
        if anatomy_mask_path is not None
        else None
    )
    lesion_path = (
        input_file("lesion_mask_path", lesion_mask_path)
        if lesion_mask_path is not None
        else None
    )
    roles: dict[str, str] = {
        "image": SYNTHETIC_CT,
        "mask": LESION_MASK,
        "organ_mask": ORGAN_MASK,
    }
    if output_region in {"box", "lesion"}:
        roles["raw_image"] = RAW_SYNTHETIC_CT
    inputs = [path for path in (source, supplied_mask, anatomy_path, lesion_path) if path]
    outputs = output_targets(output_dir, roles, overwrite=overwrite, inputs=inputs)
    return source, supplied_mask, anatomy_path, lesion_path, outputs


def _generate(
    prepared: _Preparation | None,
    options: LesionDiffusionOptions,
    *,
    image_path: PathArg,
    organ_mask_path: PathArg,
    anatomy_mask_path: PathArg | None,
    lesion_mask_path: PathArg | None,
    output_dir: PathArg,
    weights_path: PathArg | None,
    overwrite: bool,
) -> RunResult:
    """Check inputs and targets, resolve weights, then run one draw with ``prepared``."""
    source, supplied_mask, anatomy_path, lesion_path, outputs = _run_paths(
        image_path=image_path,
        organ_mask_path=organ_mask_path,
        anatomy_mask_path=anatomy_mask_path,
        lesion_mask_path=lesion_mask_path,
        output_dir=output_dir,
        output_region=options.output_region,
        overwrite=overwrite,
    )
    if anatomy_path is not None and lesion_path is not None:
        raise InvalidInputError(
            "LesionDiffusion anatomy_mask_path conditions only LMNet, which "
            "lesion_mask_path skips; omit anatomy_mask_path"
        )
    folder = weights_dir(MODEL_ID) if weights_path is None else weights_path
    directory = require_weights(folder, inference_mode=options.inference_mode)
    if prepared is not None:
        if lesion_path is None:
            raise InvalidInputError("LesionDiffusion model draws need lesion_mask_path")
        prepared.bind(
            (
                source,
                supplied_mask,
                lesion_path,
                directory / "model.safetensors",
                directory / TOKENIZER_FILE,
            ),
            options,
        )
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    try:
        geometry = prepared.state.geometry if prepared is not None else None
        if geometry is None:
            geometry = prepare_geometry(
                source=source,
                supplied_mask=supplied_mask,
                supplied_anatomy=anatomy_path,
                supplied_lesion=lesion_path,
                options=options,
            )
            if prepared is not None:
                prepared.state.geometry = geometry
        options, selection = select_vq_mode(
            options, geometry.source_data.shape, import_mlx()
        )
        spec, stages = _execute_run(geometry, options, directory, outputs, prepared=prepared)
    except MedmlxError:
        raise
    except RuntimeError as exc:
        raise ModelExecutionError(f"LesionDiffusion failed during execution: {exc}") from exc
    result = _run_result(
        options, geometry, outputs, directory, spec, stages, started_at, started
    )
    if selection is not None:
        result["details"]["vq_selection"] = selection
    return result


def select_vq_mode(
    options: LesionDiffusionOptions, shape: Sequence[int], mx: MlxRuntime
) -> tuple[LesionDiffusionOptions, VqSelection | None]:
    """Resolve ``vq_mode="auto"`` from the padded 1 mm grid and this Mac's working set.

    Whole-volume VQ runs when its estimated peak fits Metal's recommended working
    set. Otherwise conditioned inference with the reference decoder streams the VQ
    in slabs, which matches whole-volume VQ up to GroupNorm rounding on grids where
    whole-volume VQ cannot use the native kernel; other modes raise rather than
    start a run that would page to swap.
    """
    if options.vq_mode != "auto":
        return options, None
    half = options.inference_mode == "source" or options.decoder_mode == "scaled_fp16"
    activations = _WHOLE_VQ_ACTIVATIONS_NAX if nax_available(mx) else _WHOLE_VQ_ACTIVATIONS
    estimate = activations * math.prod(shape) * _VQ_CHANNELS * (2 if half else 4)
    working_set = int(mx.device_info()["max_recommended_working_set_size"])
    selection: VqSelection = {
        "requested": "auto",
        "estimated_whole_vq_gb": round(estimate / 1e9, 1),
        "working_set_gb": round(working_set / 1e9, 1),
    }
    if estimate <= working_set:
        return replace(options, vq_mode="whole"), selection
    if options.inference_mode == "conditioned" and options.decoder_mode == "reference":
        return replace(options, vq_mode="slab"), selection
    grid = "x".join(str(int(size)) for size in shape)
    raise InvalidInputError(
        f"LesionDiffusion whole-volume VQ on the {grid} 1 mm grid needs about "
        f"{estimate / 1e9:.0f} GB, more than this Mac's {working_set / 1e9:.0f} GB "
        "Metal working set. Use inference_mode='conditioned' with "
        "decoder_mode='reference' to stream the VQ in slabs, crop the CT around the "
        "organ, or pass vq_mode='whole' to run it anyway."
    )


def _cache_limit_override() -> int | None:
    """Return ``MEDMLX_MLX_CACHE_LIMIT_MB`` in bytes, or None when it is unset."""
    raw = os.environ.get(CACHE_LIMIT_VARIABLE)
    if raw is None or not raw.strip():
        return None
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return -1
    if not (text.isascii() and text.isdigit()):
        raise InvalidInputError(
            f"{CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
            f"'unlimited'; got {raw!r}"
        )
    return int(text) << 20


@contextmanager
def _generation_cache_limit(
    mx: MlxRuntime, options: LesionDiffusionOptions
) -> Generator[int | None]:
    """Cap free MLX buffers for memory-saving modes and restore the caller's limit.

    ``MEDMLX_MLX_CACHE_LIMIT_MB`` (MiB, or ``off``/``unlimited``/``none`` to leave the
    current limit) replaces the mode's default cap. A stricter caller limit is kept.
    """
    if options.vq_mode == "slab":
        cap = _SLAB_CACHE_LIMIT_BYTES
    elif options.decoder_mode == "scaled_fp16":
        cap = _SCALED_CACHE_LIMIT_BYTES
    else:
        yield None
        return
    override = _cache_limit_override()
    if override == -1:
        yield None
        return
    if override is not None:
        cap = override
    previous = mx.set_cache_limit(cap)
    try:
        limit = min(previous, cap)
        if limit != cap:
            mx.set_cache_limit(limit)
        yield limit
    finally:
        mx.set_cache_limit(previous)


def _execute_run(
    geometry: Geometry,
    options: LesionDiffusionOptions,
    directory: Path,
    outputs: dict[str, Path],
    *,
    prepared: _Preparation | None = None,
) -> tuple[GenerationSpec, dict[str, dict[str, object]]]:
    """Run native generation and write its validated outputs."""
    model_label, _ = source_organ_label(options.organ)
    report = structured_report(
        image_data=cast(NumericArray, geometry.reference.data),
        organ_mask=geometry.organ_mask,
        organ_label=model_label,
        center=geometry.center,
        bbox_size=geometry.bbox_size_voxel,
        options=options,
    )
    attributes = cast(dict[str, object], cast(list[object], report[str(model_label)])[2])
    mx = import_mlx()
    stages: dict[str, dict[str, object]] = {}
    with _generation_cache_limit(mx, options) as cache_limit:
        image, reconstruction, mask, facts = run_native_pipeline(
            source_ct_ras=geometry.source_data,
            organ_mask_ras=geometry.organ_mask,
            bbox_mask_ras=geometry.bbox_mask,
            options=options,
            attributes=attributes,
            weights_dir=directory,
            mx=mx,
            on_stage_completed=stages.__setitem__,
            anatomy_mask_ras=geometry.anatomy_mask,
            lesion_mask_ras=geometry.lesion_mask,
            prepared=prepared,
        )
    if cache_limit is not None:
        facts["cache_limit_bytes"] = cache_limit
    validation, compositing = materialize_arrays(
        outputs=outputs,
        geometry=geometry,
        image_data=image,
        lesion_data=mask,
        output_region=options.output_region,
        input_reconstruction=reconstruction,
    )
    spec: GenerationSpec = {
        "source_ref": SOURCE_REF,
        "bbox_center_voxel": list(geometry.center),
        "bbox_size_voxel": list(geometry.bbox_size_voxel),
        "placement": options.placement,
        "output_mapping": "source_las_zyx_to_input_ras_grid",
        "resampling": "source_zoom" if options.inference_mode == "source" else "affine_ras_1mm",
        "native_runtime": facts,
        "output_validation": validation,
    }
    if geometry.anatomy_mask is not None:
        spec["anatomy_mask"] = geometry.organ_source["anatomy_mask"]
    if geometry.lesion_mask is not None:
        spec["lesion_mask"] = geometry.organ_source["lesion_mask"]
    if compositing is not None:
        spec["compositing"] = compositing
    return spec, stages


def _run_result(
    options: LesionDiffusionOptions,
    geometry: Geometry,
    outputs: dict[str, Path],
    directory: Path,
    spec: GenerationSpec,
    stages: dict[str, dict[str, object]],
    started_at: datetime,
    started: float,
) -> RunResult:
    """Build the output paths and generation metadata for a completed run."""
    default_steps, sampler_name = resolved_steps(options)
    grid = [int(value) for value in geometry.output_reference.shape]
    details: RunDetails = {
        "model_id": MODEL_ID,
        "source_ref": SOURCE_REF,
        "organ": options.organ,
        "lesion_type": options.lesion_type,
        "seed": options.seed,
        "preset": options.preset,
        "diffusion_steps": default_steps,
        "linet_diffusion_steps": (
            default_steps
            if options.linet_diffusion_steps is None
            else options.linet_diffusion_steps
        ),
        "sampler": sampler_name,
        "decoder_mode": options.decoder_mode,
        "vq_mode": options.vq_mode,
        "generation_spec": spec,
        "stages": stages,
        "output_region": options.output_region,
        "output_kind_by_role": {
            "image": "synthetic_image",
            "mask": "label_map",
            "organ_mask": "label_map",
            **({"raw_image": "synthetic_image"} if "raw_image" in outputs else {}),
        },
        "output_shape_by_role": {role: grid for role in outputs},
        "output_dtype_by_role": {
            "image": "float32",
            "mask": "uint8",
            "organ_mask": "uint8",
            **({"raw_image": "float32"} if "raw_image" in outputs else {}),
        },
        "output_labels_by_role": {
            "mask": [{"name": options.lesion_type, "value": 1}],
            "organ_mask": [{"name": options.organ, "value": geometry.organ_label}],
        },
        "weights_path": directory.as_posix(),
        "weights_revision": weights_revision(directory),
        "started_at": started_at.isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - started, 4),
        "requires_human_review": True,
        "warning": WARNING,
    }
    if geometry.lesion_mask is None:
        details["lmnet_diffusion_steps"] = (
            default_steps
            if options.lmnet_diffusion_steps is None
            else options.lmnet_diffusion_steps
        )
    artifacts = {
        "image": artifact(kind="synthetic_image", coordinate_space="image_physical", units="HU"),
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            labels=[{"value": 1, "name": options.lesion_type}],
        ),
        "organ_mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            labels=[{"value": geometry.organ_label, "name": options.organ}],
        ),
    }
    if "raw_image" in outputs:
        artifacts["raw_image"] = artifact(
            kind="synthetic_image", coordinate_space="image_physical", units="HU"
        )
    return {
        "outputs": {role: path.as_posix() for role, path in outputs.items()},
        "artifacts": artifacts,
        "details": cast(RunDetails, _json_safe(details)),
    }


def run_native_pipeline(
    *,
    source_ct_ras: NumericArray,
    organ_mask_ras: BoolArray,
    bbox_mask_ras: HostArray,
    options: LesionDiffusionOptions,
    attributes: Mapping[str, object],
    weights_dir: Path,
    mx: MlxRuntime,
    on_stage_completed: Callable[[str, dict[str, object]], None],
    anatomy_mask_ras: HostArray | None = None,
    lesion_mask_ras: BoolArray | None = None,
    prepared: _Preparation | None = None,
) -> tuple[HostArray, HostArray | None, HostArray, NativeRuntime]:
    """Run LMNet, then LINet and the VQ decoder, with the released EMA weights."""
    if anatomy_mask_ras is not None and lesion_mask_ras is not None:
        raise InvalidInputError(
            "LesionDiffusion anatomy context conditions only LMNet, which a supplied "
            "lesion mask skips"
        )
    if prepared is not None and prepared.state.geometry is None:
        raise InvalidInputError("Bind the model through its file runner first")
    if options.vq_mode == "slab":
        require_slab_capacity(source_ct_ras.shape)
    directory = weights_dir
    tokenizer_path = directory / TOKENIZER_FILE
    if options.decoder_mode == "scaled_fp16" and not nax_available(mx):
        raise InvalidInputError("LesionDiffusion scaled_fp16 decoding requires enabled NAX")
    mx.random.seed(options.seed)
    image = ras_to_source(source_ct_ras).astype(np.float32)
    organ = ras_to_source(organ_mask_ras).astype(bool)
    organ_id, _ = source_organ_label(options.organ)
    lm_attributes: dict[str, object]
    lm_stage: dict[str, object]
    if lesion_mask_ras is None:
        bbox = ras_to_source(bbox_mask_ras) == 2
        anatomy = (
            ras_to_source(anatomy_mask_ras)
            if anatomy_mask_ras is not None
            else organ.astype(np.uint8) * organ_id
        )
        lm_attributes = lmnet_attributes(attributes, options)
        lesion, lm_stage = _run_lmnet(
            organ, bbox, options, lm_attributes, directory, tokenizer_path, mx, anatomy=anatomy
        )
        require_linet_coverage(lesion, linet_crop=LINET_CROP)
    else:
        lm_attributes = {}
        lesion = ras_to_source(lesion_mask_ras).astype(bool)
        lm_stage = {"status": "skipped", "reason": "supplied_lesion_mask"}
    on_stage_completed("lmnet", lm_stage)
    lin_attributes = linet_attributes(attributes, options)
    generated_ras, reconstruction_ras, lin_stage = _run_linet(
        image, lesion, options, lin_attributes, directory, tokenizer_path, mx, prepared=prepared,
    )
    on_stage_completed("linet", lin_stage)
    lesion_ras = source_to_ras(np.where(lesion, 2, organ.astype(np.uint8)))
    details: NativeRuntime = {
        "device": str(mx.default_device()),
        "dtype": {
            "lmnet": "float32",
            "linet": "float16",
            "vq_encoder": "float16",
            "vq_decoder": (
                "float16"
                if options.inference_mode == "source" or options.decoder_mode == "scaled_fp16"
                else "float32"
            ),
        },
        "inference_mode": options.inference_mode,
        "convolution_arithmetic": (
            "torch_cpu_source_reduction" if options.inference_mode == "source" else "mlx_native"
        ),
        "lesion_mask_source": "lmnet" if lesion_mask_ras is None else "supplied",
        "lmnet_attempts": cast(int, lm_stage.get("attempts", 0)),
        "lmnet_conditioning": lm_attributes,
        "lmnet_anatomy_context": (
            "lmnet_skipped"
            if lesion_mask_ras is not None
            else "supplied_source_labels"
            if anatomy_mask_ras is not None
            else "target_organ_only"
        ),
        "linet_conditioning": lin_attributes,
        "linet_skip_context": options.inference_mode == "source",
        "lmnet_stage": lm_stage,
        "linet_stage": lin_stage,
        "model_organ_label": organ_id,
        "sampling": (
            "source_uniform_ddim_eta_1"
            if resolved_steps(options)[1] == "ddim"
            else "dpmpp_2m_linspace_deterministic"
        ),
        "synchronization": (
            "mx.eval_each_ddim_step_and_export"
            if resolved_steps(options)[1] == "ddim"
            else "mx.eval_each_solver_step_and_export"
        ),
        "seed_contract": (
            "MLX native RNG; same seed is reproducible within MLX, not identical to Torch RNG"
        ),
    }
    return generated_ras, reconstruction_ras, lesion_ras, details


def _lmnet_sampler(
    organ: BoolArray,
    bbox: BoolArray,
    options: LesionDiffusionOptions,
    lm_attributes: Mapping[str, object],
    directory: Path,
    tokenizer_path: Path,
    mx: MlxRuntime,
    *,
    anatomy: HostArray,
) -> tuple[Callable[[], tuple[BoolArray, int]], int]:
    """Load LMNet for one box and return its mask draw and actual step count."""
    crop = source_crop(bbox, LMNET_CROP)
    optimized = options.inference_mode == "conditioned"
    lmnet = LdmUnet(
        load_stage(directory, "lmnet", mx, dtype=mx.float32),
        mx,
        LMNET_CONFIG,
        fused_attention=optimized,
        native_kernels=optimized,
    )
    text = BiomedTextEncoder(load_stage(directory, "lmnet_text", mx, dtype=mx.float32), mx)
    condition = encode_attributes(lm_attributes, text, tokenizer_path, mx)
    del text
    conditioning = mx.array(
        np.stack((anatomy[crop].astype(np.float64) / 104.0, organ[crop], bbox[crop]))[None],
        dtype=mx.float32,
    )
    default_steps, sampler_name = resolved_steps(options)
    diffusion_steps = (
        default_steps
        if options.lmnet_diffusion_steps is None
        else options.lmnet_diffusion_steps
    )
    sampler_class = DdimSampler if sampler_name == "ddim" else Dpmpp2mSampler
    sampler = sampler_class(lmnet.weights["alphas_cumprod"], mx, diffusion_steps)
    sample = (
        sampler.prepare(lmnet.prepare_denoiser(condition), conditioning)
        if optimized
        else partial(sampler, lmnet.__call__, condition, conditioning)
    )

    def draw() -> tuple[BoolArray, int]:
        lesion = np.zeros(bbox.shape, dtype=bool)
        attempts = 0
        for attempt in range(1, 3):
            attempts = attempt
            samples = sample()
            mx.eval(samples)
            if not bool(mx.all(mx.isfinite(samples)).item()):
                raise ModelExecutionError("Native LMNet produced non-finite samples")
            component = select_lesion_component(
                cast(FloatArray, np.array(samples))[0, 0], bbox[crop]
            )
            lesion[crop] = component
            if int(np.sum(component)) > (50 if "stone" in options.lesion_type else 400):
                break
        if not np.any(lesion):
            raise ModelExecutionError(
                "LesionDiffusion LMNet QC rejected this seed: mask has no lesion label 2"
            )
        return lesion, attempts

    return draw, len(sampler.timesteps)


def _run_lmnet(
    organ: BoolArray,
    bbox: BoolArray,
    options: LesionDiffusionOptions,
    lm_attributes: Mapping[str, object],
    directory: Path,
    tokenizer_path: Path,
    mx: MlxRuntime,
    *,
    anatomy: HostArray,
) -> tuple[BoolArray, dict[str, object]]:
    """Generate and validate a lesion mask within the selected crop."""
    lm_started = time.perf_counter()
    optimized = options.inference_mode == "conditioned"
    default_steps, sampler_name = resolved_steps(options)
    diffusion_steps = (
        default_steps
        if options.lmnet_diffusion_steps is None
        else options.lmnet_diffusion_steps
    )
    draw, actual_steps = _lmnet_sampler(
        organ, bbox, options, lm_attributes, directory, tokenizer_path, mx, anatomy=anatomy
    )
    load_elapsed = time.perf_counter() - lm_started
    sampling_started = time.perf_counter()
    try:
        lesion, attempts = draw()
        sampling_elapsed = time.perf_counter() - sampling_started
    finally:
        del draw
        gc.collect()
        mx.clear_cache()
    lm_stage: dict[str, object] = {
        "status": "completed",
        "device": str(mx.default_device()),
        "dtype": "float32",
        "crop_shape": list(LMNET_CROP),
        "diffusion_steps_requested": diffusion_steps,
        "diffusion_steps_actual": actual_steps,
        "sampler": sampler_name,
        "attempts": attempts,
        "lesion_voxels": int(np.sum(lesion)),
        "finite": True,
        "attention": "flash_fp32_self_mlx_fused_padded_cross" if optimized else "source_explicit",
        "denoiser_compiled": optimized,
        "sampler_compiled": optimized,
        "load_and_condition_s": load_elapsed,
        "sampling_and_qc_s": sampling_elapsed,
        "synchronized_elapsed_s": time.perf_counter() - lm_started,
    }
    return lesion, lm_stage


def _run_linet(
    image: FloatArray,
    lesion: BoolArray,
    options: LesionDiffusionOptions,
    lin_attributes: Mapping[str, object],
    directory: Path,
    tokenizer_path: Path,
    mx: MlxRuntime,
    *,
    prepared: _Preparation | None = None,
) -> tuple[HostArray, HostArray | None, dict[str, object]]:
    """Generate the lesion image using the selected mask and attributes."""
    lin_started = time.perf_counter()
    source_arithmetic = options.inference_mode == "source"
    autoencoder = SlabVqAutoencoder if options.vq_mode == "slab" else VqAutoencoder
    encoder_reused = prepared is not None and prepared.state.latent is not None
    if prepared is not None and prepared.state.latent is not None:
        latent = mx.array(prepared.state.latent)
        load_elapsed = encode_elapsed = 0.0
        nax_convolutions = 0
    else:
        vq = autoencoder(
            load_stage(directory, "vq", mx, dtype=mx.float16, prefixes=("encoder.", "quant_conv.")),
            mx,
            source_arithmetic=source_arithmetic,
        )
        mx.eval(*vq.weights.values())
        load_elapsed = time.perf_counter() - lin_started
        encode_started = time.perf_counter()
        native_image = piecewise_ct(mx.array(image[None, None]), mx).astype(mx.float16)
        latent = encode_source(vq, native_image, mx)
        if not bool(mx.all(mx.isfinite(latent)).item()):
            raise ModelExecutionError("Native VQ encoder produced non-finite latents")
        mx.eval(latent)
        if prepared is not None:
            prepared.state.latent = mx.array(latent)
        encode_elapsed = time.perf_counter() - encode_started
        nax_convolutions = len(vq.nax_weights)
        del vq, native_image
    mask = resize_nearest(
        mx.array(lesion[None, None], dtype=mx.float16),
        tuple(int(value) for value in latent.shape[2:]),
        mx=mx,
    )
    mask = (mask > 0.5).astype(mx.float16)
    mx.eval(mask)
    load_started = time.perf_counter()
    linet = LdmUnet(
        load_stage(directory, "linet", mx, dtype=mx.float16),
        mx,
        replace(LINET_CONFIG, skip_context=source_arithmetic),
        source_arithmetic=source_arithmetic,
        fused_attention=not source_arithmetic,
    )
    condition: Array | None = None
    if not source_arithmetic:
        text = BiomedTextEncoder(load_stage(directory, "linet_text", mx, dtype=mx.float32), mx)
        condition = encode_attributes(lin_attributes, text, tokenizer_path, mx)
        del text
    mx.eval(*linet.weights.values())
    load_elapsed += time.perf_counter() - load_started
    nax_convolutions += len(linet.nax_weights)
    selection = (slice(None), slice(None), *linet_latent_window(lesion, linet_crop=LINET_CROP))
    default_steps, sampler_name = resolved_steps(options)
    diffusion_steps = (
        default_steps
        if options.linet_diffusion_steps is None
        else options.linet_diffusion_steps
    )
    sampler_class = DdimSampler if sampler_name == "ddim" else Dpmpp2mSampler
    sampler = sampler_class(linet.weights["alphas_cumprod"], mx, diffusion_steps)
    actual_steps = len(sampler.timesteps)
    sampling_started = time.perf_counter()
    input_window = latent[selection]
    mx.eval(input_window)
    sample = (
        partial(sampler, linet.__call__, condition, input_window, mask=mask[selection])
        if source_arithmetic
        else sampler.prepare(linet.prepare_denoiser(condition), input_window, mask=mask[selection])
    )
    generated = sample()
    latent[selection] = generated.astype(mx.float16)
    mx.eval(latent)
    if not bool(mx.all(mx.isfinite(latent)).item()):
        raise ModelExecutionError("Native LINet produced non-finite latents before quantization")
    sampling_elapsed = time.perf_counter() - sampling_started
    del linet, sample, sampler, generated, mask, condition
    gc.collect()
    mx.clear_cache()
    load_started = time.perf_counter()
    decode_dtype = mx.float16 if source_arithmetic else mx.float32
    decoder: VqAutoencoder
    decoder_prefixes = ("decoder.", "post_quant_conv.", "quantize.")
    if not source_arithmetic and options.decoder_mode == "scaled_fp16":
        codebook = load_stage(
            directory, "vq", mx, dtype=mx.float32, prefixes=("quantize.",)
        )["quantize.embedding.weight"]
        decoder = ScaledVqDecoder(
            load_stage(
                directory, "vq", mx, dtype=mx.float16, prefixes=("decoder.", "post_quant_conv.")
            ),
            codebook,
            mx,
        )
    else:
        decoder = autoencoder(
            load_stage(directory, "vq", mx, dtype=decode_dtype, prefixes=decoder_prefixes),
            mx,
            source_arithmetic=source_arithmetic,
        )
    mx.eval(*decoder.weights.values())
    load_elapsed += time.perf_counter() - load_started
    decode_started = time.perf_counter()
    generated_ras = _decode_ct(decoder, latent, decode_dtype, mx)
    reconstruction_ras: HostArray | None = None
    reconstruction_reused = prepared is not None and prepared.state.reconstruction is not None
    if options.output_region == "lesion":
        if prepared is not None and prepared.state.reconstruction is not None:
            reconstruction_ras = prepared.state.reconstruction
        else:
            mx.clear_cache()
            latent[selection] = input_window
            reconstruction_ras = _decode_ct(decoder, latent, decode_dtype, mx)
            if prepared is not None:
                prepared.state.reconstruction = reconstruction_ras
    decode_elapsed = time.perf_counter() - decode_started
    nax_convolutions += len(decoder.nax_weights)
    lin_stage: dict[str, object] = {
        "status": "completed",
        "device": str(mx.default_device()),
        "dtype": "float16",
        "decode_dtype": (
            "float16" if source_arithmetic or options.decoder_mode == "scaled_fp16" else "float32"
        ),
        "quantization_dtype": "float16" if source_arithmetic else "float32",
        "decoder_mode": options.decoder_mode,
        "vq_mode": options.vq_mode,
        "input_reconstruction_decoded": reconstruction_ras is not None,
        "prepared_encoder_reused": encoder_reused,
        "prepared_reconstruction_reused": reconstruction_reused,
        "crop_shape": list(LINET_CROP),
        "latent_shape": list(latent.shape),
        "output_shape": list(image.shape),
        "diffusion_steps_requested": diffusion_steps,
        "diffusion_steps_actual": actual_steps,
        "sampler": sampler_name,
        "finite": True,
        "attention": (
            "source_explicit"
            if source_arithmetic
            else "flash_fp16_self_mlx_fused_padded_cross"
            if nax_available(mx)
            else "mlx_fused_padded_fp16"
        ),
        "nax_convolution_enabled": bool(nax_convolutions),
        "denoiser_compiled": not source_arithmetic,
        "sampler_compiled": not source_arithmetic,
        "nax_convolutions": nax_convolutions,
        "load_and_condition_s": load_elapsed,
        "encode_s": encode_elapsed,
        "sampling_s": sampling_elapsed,
        "decode_and_export_s": decode_elapsed,
        "synchronized_elapsed_s": time.perf_counter() - lin_started,
    }
    return generated_ras, reconstruction_ras, lin_stage


def _decode_ct(decoder: VqAutoencoder, latent: Array, dtype: Dtype, mx: MlxRuntime) -> FloatArray:
    """Decode a source-layout latent to a RAS CT in HU (float32, clipped to +-1000)."""
    decoded = decoder.decode(latent.astype(dtype))
    mx.eval(decoded)
    if not bool(mx.all(mx.isfinite(decoded)).item()):
        precision = " (non-finite FP16 decoder output)" if decoded.dtype == mx.float16 else ""
        raise ModelExecutionError(
            f"Native VQ decoder produced non-finite voxels before CT remapping{precision}"
        )
    decoded = piecewise_ct(decoded.astype(mx.float32), mx, inverse=True)
    mx.eval(decoded)
    if not bool(mx.all(mx.isfinite(decoded)).item()):
        raise ModelExecutionError("Native LINet/VQ produced non-finite CT voxels")
    return source_to_ras(np.array(decoded)[0, 0]).astype(np.float32)


def select_lesion_component(samples: NumericArray, reference: BoolArray) -> BoolArray:
    """Pick the lesion mask from LMNet samples as upstream does."""
    best: BoolArray | None = None
    difference = float("inf")
    target_voxels = int(np.sum(reference))
    for threshold in np.arange(0.9, 0.2, -0.1):
        mask = keep_largest_component(samples > threshold, connectivity=1, keep_ties=False)
        current = abs(int(np.sum(mask)) - target_voxels)
        if current < difference:
            difference, best = current, mask.copy()
    if best is None:
        raise ModelExecutionError("LesionDiffusion lesion selection found no threshold")
    return best


__all__ = [
    "MODEL",
    "LesionDiffusionModel",
    "LesionDiffusionOptions",
    "draw_lesion_masks",
    "load_model",
    "load_stage",
    "require_weights",
    "run",
    "run_native_pipeline",
    "select_lesion_component",
    "source_organ_label",
]
