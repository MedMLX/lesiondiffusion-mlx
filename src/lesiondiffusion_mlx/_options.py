"""Validated options, metadata schemas, weight stage loading, and attribute builders."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NotRequired, TypedDict, cast

import numpy as np
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import RunResult as _RunResult

from lesiondiffusion_mlx._arrays import BoolArray, NumericArray
from lesiondiffusion_mlx._reference import REFERENCE as _REFERENCE
from lesiondiffusion_mlx._schedules import (
    dpm_solver_timesteps,
    is_integer,
    lesion_diffusion_timesteps,
)

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array, Dtype

MODEL_ID: Final = "lesiondiffusion"
DEFAULT_DIFFUSION_STEPS: Final = 200
DEFAULT_SEED: Final = 23
DEFAULT_INFERENCE_MODE: Final = "conditioned"
DEFAULT_OUTPUT_REGION: Final = "full"
LOCALIZATION_MARGIN_MM: Final = 6.0
DECODER_REACH_VOXELS: Final = 33
SOURCE_REF: Final[str] = _REFERENCE["revision"]
WEIGHT_STAGES: Final = ("lmnet", "linet", "vq", "lmnet_text", "linet_text")
SOURCE_INFERENCE_STAGES: Final = tuple(name for name in WEIGHT_STAGES if name != "linet_text")
TOKENIZER_FILE: Final = "tokenizer.json"
WARNING: Final = (
    "Synthetic lesion output requires human review and is not patient data or ground truth."
)
WEIGHTS_HINT: Final = (
    "Omit weights_path to download MedMLX/lesiondiffusion-mlx automatically, "
    "or supply a folder containing model.safetensors and tokenizer.json."
)

SOURCE_ORGAN_LABELS: Final[dict[str, tuple[int, str]]] = {
    name.lower().replace(" ", "_"): (int(label), name)
    for label, name in _REFERENCE["organ_labels"].items()
}
# Hollow organs for box placement, as in upstream preprocess.py. LMNet's cavity phrase
# follows the upstream inference code instead, whose hollow set also has gallbladder.
HOLLOW_ORGANS = frozenset({"colon", "stomach", "esophagus", "urinary_bladder"})
_LMNET_HOLLOW_ORGANS = frozenset({*HOLLOW_ORGANS, "gallbladder"})
_CAVITY_TEXT = {
    "inside_parenchyma": "within the parenchymal organ",
    "protruding_from_parenchyma": "protruding from the parenchymal organ",
    "within_lumen": "within the lumen of a hollow organ",
    "wall_thickening": "wall thickening",
}

SYNTHETIC_CT = "synthetic_ct.nii.gz"
RAW_SYNTHETIC_CT = "raw_synthetic_ct.nii.gz"
LESION_MASK = "lesion_mask.nii.gz"
ORGAN_MASK = "organ_mask.nii.gz"

type PathArg = str | PathLike[str]


class NativeRuntime(TypedDict):
    """Runtime facts recorded under ``details.generation_spec.native_runtime``."""

    device: str
    dtype: dict[str, str]
    inference_mode: str
    convolution_arithmetic: str
    lesion_mask_source: str
    lmnet_attempts: int
    lmnet_conditioning: dict[str, object]
    lmnet_anatomy_context: str
    linet_conditioning: dict[str, object]
    linet_skip_context: bool
    lmnet_stage: dict[str, object]
    linet_stage: dict[str, object]
    model_organ_label: int
    sampling: str
    synchronization: str
    seed_contract: str
    cache_limit_bytes: NotRequired[int]


class OutputValidation(TypedDict):
    """Checks applied to the written outputs; ``lesion_voxel_count`` is on the output grid."""

    lesion_voxel_count: int
    finite: bool
    method: str


class GenerationSpec(TypedDict):
    """Provenance of one lesion: box, placement, runtime facts, and output checks."""

    source_ref: str
    bbox_center_voxel: list[int]
    bbox_size_voxel: list[int]
    placement: str
    output_mapping: str
    resampling: str
    native_runtime: NativeRuntime
    output_validation: OutputValidation
    anatomy_mask: NotRequired[object]
    lesion_mask: NotRequired[object]
    compositing: NotRequired[dict[str, object]]


class VqSelection(TypedDict):
    """How ``vq_mode="auto"`` chose whole-volume or slab VQ for the 1 mm grid."""

    requested: str
    estimated_whole_vq_gb: float
    working_set_gb: float


class RunDetails(TypedDict):
    """JSON-safe run record with effective requested step counts for each stage."""

    model_id: str
    source_ref: str
    organ: str
    lesion_type: str
    seed: int
    preset: str
    diffusion_steps: int
    lmnet_diffusion_steps: NotRequired[int]
    linet_diffusion_steps: int
    sampler: str
    decoder_mode: str
    vq_mode: str
    vq_selection: NotRequired[VqSelection]
    generation_spec: GenerationSpec
    stages: dict[str, dict[str, object]]
    output_region: str
    output_kind_by_role: dict[str, str]
    output_shape_by_role: dict[str, list[int]]
    output_dtype_by_role: dict[str, str]
    output_labels_by_role: dict[str, list[dict[str, str | int]]]
    weights_path: str
    weights_revision: str | None
    started_at: str
    elapsed_s: float
    requires_human_review: bool
    warning: str


type RunResult = _RunResult[RunDetails]


@dataclass(frozen=True, slots=True)
class LesionDiffusionOptions:
    """Validated controls for one run."""

    organ: str
    lesion_type: str
    bbox_size_mm: tuple[float, float, float] | None
    placement: str
    shape: str = "irregular"
    density: str = "hypodense lesion"
    density_variation: str = "heterogeneous"
    enhancement: str = "non-contrast CT"
    surface: str = "ill-defined margin"
    adjacent_relationship: str = "no close relationship with surrounding organs"
    specific_features: str = ""
    bbox_center_voxel: tuple[int, int, int] | None = None
    diffusion_steps: int | None = None
    seed: int = DEFAULT_SEED
    inference_mode: str = DEFAULT_INFERENCE_MODE
    output_region: str = DEFAULT_OUTPUT_REGION
    lmnet_diffusion_steps: int | None = None
    linet_diffusion_steps: int | None = None
    sampler: str | None = None
    decoder_mode: str = "reference"
    vq_mode: str = "auto"
    preset: Literal["default", "fast"] = "default"

    def __post_init__(self) -> None:
        """Validate inference, geometry, and lesion-generation options."""
        if self.preset not in {"default", "fast"}:
            raise InvalidInputError("LesionDiffusion preset must be default or fast")
        if self.inference_mode not in {"conditioned", "source"}:
            raise InvalidInputError("LesionDiffusion inference_mode must be conditioned or source")
        if self.inference_mode == "source" and self.preset != "default":
            raise InvalidInputError(
                "LesionDiffusion preset='fast' is not supported with inference_mode='source'"
            )
        if self.sampler is None:
            object.__setattr__(
                self, "sampler", "dpmpp_2m" if self.preset == "fast" else "ddim"
            )
        if self.diffusion_steps is None:
            if self.preset == "fast":
                object.__setattr__(self, "diffusion_steps", 10)
                if self.lmnet_diffusion_steps is None:
                    object.__setattr__(self, "lmnet_diffusion_steps", 10)
                if self.linet_diffusion_steps is None:
                    object.__setattr__(self, "linet_diffusion_steps", 10)
            else:
                object.__setattr__(self, "diffusion_steps", DEFAULT_DIFFUSION_STEPS)
        if self.output_region not in {"full", "box", "lesion"}:
            raise InvalidInputError("LesionDiffusion output_region must be full, box or lesion")
        if self.sampler not in {"ddim", "dpmpp_2m"}:
            raise InvalidInputError("LesionDiffusion sampler must be ddim or dpmpp_2m")
        if self.inference_mode == "source" and self.sampler != "ddim":
            raise InvalidInputError("LesionDiffusion source mode requires sampler='ddim'")
        if self.decoder_mode not in {"reference", "scaled_fp16"}:
            raise InvalidInputError("LesionDiffusion decoder_mode must be reference or scaled_fp16")
        if self.inference_mode == "source" and self.decoder_mode != "reference":
            raise InvalidInputError("LesionDiffusion source mode requires decoder_mode='reference'")
        if self.vq_mode not in {"auto", "whole", "slab"}:
            raise InvalidInputError("LesionDiffusion vq_mode must be auto, whole or slab")
        if self.vq_mode == "slab" and (
            self.inference_mode != "conditioned" or self.decoder_mode != "reference"
        ):
            raise InvalidInputError(
                "LesionDiffusion slab VQ requires conditioned inference and the reference decoder"
            )
        if self.organ not in SOURCE_ORGAN_LABELS:
            raise InvalidInputError(f"Unknown upstream organ: {self.organ}")
        if not self.lesion_type.strip():
            raise InvalidInputError("LesionDiffusion lesion_type must not be empty")
        if self.bbox_size_mm is not None:
            if len(self.bbox_size_mm) != 3:
                raise InvalidInputError("LesionDiffusion bbox_size_mm must contain X, Y, Z")
            for value in self.bbox_size_mm:
                if not math.isfinite(value):
                    raise InvalidInputError("LesionDiffusion bbox_size_mm must be finite")
                if value < 2:
                    raise InvalidInputError("LesionDiffusion bbox dimensions must be at least 2 mm")
        if self.placement not in _CAVITY_TEXT:
            raise InvalidInputError(f"Unknown LesionDiffusion placement: {self.placement}")
        for name, value in (
            ("shape", self.shape),
            ("density_variation", self.density_variation),
            ("density", self.density),
            ("enhancement", self.enhancement),
            ("surface", self.surface),
            ("adjacent_relationship", self.adjacent_relationship),
        ):
            if not value.strip():
                raise InvalidInputError(f"LesionDiffusion {name} must not be empty")
        if self.bbox_center_voxel is not None:
            if len(self.bbox_center_voxel) != 3:
                raise InvalidInputError("LesionDiffusion bbox_center_voxel must contain I, J, K")
            if any(not is_integer(value) for value in self.bbox_center_voxel):
                raise InvalidInputError("LesionDiffusion bbox_center_voxel values must be integers")
            if any(value < 0 for value in self.bbox_center_voxel):
                raise InvalidInputError("LesionDiffusion bbox_center_voxel must not be negative")
        for name, steps in (
            ("diffusion_steps", self.diffusion_steps),
            ("lmnet_diffusion_steps", self.lmnet_diffusion_steps),
            ("linet_diffusion_steps", self.linet_diffusion_steps),
        ):
            if steps is None and name != "diffusion_steps":
                continue
            if not is_integer(steps):
                raise InvalidInputError(f"LesionDiffusion {name} must be an integer")
            try:
                schedule = (
                    lesion_diffusion_timesteps if self.sampler == "ddim" else dpm_solver_timesteps
                )
                schedule(steps)
            except ValueError as exc:
                raise InvalidInputError(f"LesionDiffusion {name}: {exc}") from exc
        if not is_integer(self.seed):
            raise InvalidInputError("LesionDiffusion seed must be an integer")
        if self.seed < 0:
            raise InvalidInputError("LesionDiffusion seed must not be negative")
        if self.seed >= 2**32:
            raise InvalidInputError("LesionDiffusion seed must be less than 2**32 for MT19937")


def source_organ_label(organ: str) -> tuple[int, str]:
    """Return ``(upstream label id, report name)`` for an organ key of ``SOURCE_ORGAN_LABELS``."""
    return SOURCE_ORGAN_LABELS[organ]


def require_weights(path: PathArg, *, inference_mode: str = DEFAULT_INFERENCE_MODE) -> Path:
    """Validate the native directory and required safetensors stage prefixes."""
    directory = Path(path).expanduser()
    if not directory.is_dir():
        raise AssetNotReadyError(
            f"LesionDiffusion MLX weights directory is missing: {directory}",
            reason=f"missing {directory.as_posix()}",
            hint=WEIGHTS_HINT,
        )
    packed = directory / "model.safetensors"
    for file in (packed, directory / TOKENIZER_FILE):
        if not file.is_file():
            raise AssetNotReadyError(
                f"Native MLX LesionDiffusion weights are not ready: missing {file}",
                reason=f"Missing native LesionDiffusion asset: {file}",
                hint=WEIGHTS_HINT,
            )
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(packed, framework="np") as tensors:
            names = tensors.keys()
    except (SafetensorError, OSError) as exc:
        raise AssetNotReadyError(
            f"Native MLX LesionDiffusion weights are not readable: {packed}: {exc}",
            reason=f"Unreadable {packed.name}",
            hint=WEIGHTS_HINT,
        ) from exc
    present = {key.split(".", 1)[0] for key in names}
    stages = SOURCE_INFERENCE_STAGES if inference_mode == "source" else WEIGHT_STAGES
    for name in stages:
        if name not in present:
            raise AssetNotReadyError(
                f"Native MLX LesionDiffusion weights are missing stage {name}",
                reason=f"Missing stage in {packed.name}",
                hint=WEIGHTS_HINT,
            )
    return directory


_SAFETENSORS_NUMPY_DTYPES: Final[dict[str, str]] = {
    "BOOL": "bool",
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
    "I8": "<i1",
    "U8": "<u1",
    "I16": "<i2",
    "U16": "<u2",
    "I32": "<i4",
    "U32": "<u4",
    "I64": "<i8",
    "U64": "<u8",
}


def load_stage(
    directory: Path,
    name: str,
    mx: MlxRuntime,
    *,
    dtype: Dtype,
    prefixes: tuple[str, ...] | None = None,
) -> dict[str, Array]:
    """Load one stage from the native safetensors bundle by header byte ranges and cast."""
    weights_file = directory / "model.safetensors"
    prefix = name + "."
    loaded: dict[str, Array] = {}
    with weights_file.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {weights_file}")
        (header_len,) = struct.unpack("<Q", raw_len)
        raw_header = stream.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"Truncated safetensors header in {weights_file}")
        header = cast(dict[str, object], json.loads(raw_header.decode("utf-8")))
        data_start = 8 + header_len
        for key, entry in header.items():
            if key == "__metadata__" or not key.startswith(prefix):
                continue
            short_key = key.removeprefix(prefix)
            if prefixes is not None and not short_key.startswith(prefixes):
                continue
            meta = cast(dict[str, object], entry)
            tensor_dtype = cast(str, meta["dtype"])
            shape = tuple(int(dim) for dim in cast(list[int], meta["shape"]))
            start, end = (int(pos) for pos in cast(list[int], meta["data_offsets"]))
            if start < 0 or end < start:
                raise ValueError(f"Invalid safetensors byte offsets for {key}: {(start, end)}")
            stream.seek(data_start + start)
            payload = stream.read(end - start)
            if len(payload) != end - start:
                raise ValueError(f"Truncated safetensors tensor {key} in {weights_file}")
            if tensor_dtype == "BF16":
                raw_u16 = np.frombuffer(payload, dtype="<u2").reshape(shape).copy()
                tensor = mx.array(raw_u16).view(mx.bfloat16)
            else:
                np_dtype = _SAFETENSORS_NUMPY_DTYPES.get(tensor_dtype)
                if np_dtype is None:
                    raise ValueError(f"Unsupported safetensors dtype {tensor_dtype!r} for {key}")
                host = np.frombuffer(payload, dtype=np_dtype).reshape(shape).copy()
                tensor = mx.array(host)
            loaded[short_key] = tensor.astype(dtype)
    return loaded


def check_box_source(
    *,
    bbox_size_mm: object,
    bbox_center_voxel: object,
    lesion_mask_supplied: bool,
) -> None:
    """Require one source for the box: ``bbox_size_mm`` or a supplied lesion mask."""
    if not lesion_mask_supplied:
        if bbox_size_mm is None:
            raise InvalidInputError(
                "LesionDiffusion bbox_size_mm is required unless lesion_mask_path is supplied"
            )
        return
    for name, value in (("bbox_size_mm", bbox_size_mm), ("bbox_center_voxel", bbox_center_voxel)):
        if value is not None:
            raise InvalidInputError(
                f"LesionDiffusion derives the box from lesion_mask_path; omit {name}"
            )


def parse_options(
    *,
    organ: object,
    lesion_type: object,
    bbox_size_mm: object,
    placement: object,
    shape: object,
    density: object,
    density_variation: object,
    enhancement: object,
    surface: object,
    adjacent_relationship: object,
    specific_features: object,
    bbox_center_voxel: object,
    diffusion_steps: object = None,
    seed: object,
    inference_mode: object,
    output_region: object = DEFAULT_OUTPUT_REGION,
    lesion_mask_supplied: bool = False,
    lmnet_diffusion_steps: object = None,
    linet_diffusion_steps: object = None,
    sampler: object = None,
    decoder_mode: object = "reference",
    vq_mode: object = "auto",
    preset: object = "default",
) -> LesionDiffusionOptions:
    """Validate request values and construct generation options."""
    for name, value in (
        ("organ", organ),
        ("lesion_type", lesion_type),
        ("placement", placement),
        ("shape", shape),
        ("density", density),
        ("density_variation", density_variation),
        ("enhancement", enhancement),
        ("surface", surface),
        ("adjacent_relationship", adjacent_relationship),
        ("specific_features", specific_features),
        ("inference_mode", inference_mode),
        ("output_region", output_region),
        ("decoder_mode", decoder_mode),
        ("vq_mode", vq_mode),
        ("preset", preset),
    ):
        if not isinstance(value, str):
            raise InvalidInputError(f"LesionDiffusion {name} must be a string")
    if sampler is not None and not isinstance(sampler, str):
        raise InvalidInputError("LesionDiffusion sampler must be a string")
    if (
        preset == "fast"
        and lesion_mask_supplied
        and diffusion_steps is None
        and linet_diffusion_steps is None
    ):
        linet_diffusion_steps = 5
    check_box_source(
        bbox_size_mm=bbox_size_mm,
        bbox_center_voxel=bbox_center_voxel,
        lesion_mask_supplied=lesion_mask_supplied,
    )
    if lesion_mask_supplied and lmnet_diffusion_steps is not None:
        raise InvalidInputError(
            "LesionDiffusion skips LMNet when lesion_mask_path is supplied; "
            "omit lmnet_diffusion_steps"
        )
    size: tuple[float, float, float] | None = None
    if bbox_size_mm is not None:
        if isinstance(bbox_size_mm, str | bytes) or not isinstance(bbox_size_mm, Sequence):
            raise InvalidInputError("LesionDiffusion bbox_size_mm must contain X, Y, Z")
        size_values = cast(Sequence[object], bbox_size_mm)
        if any(
            isinstance(value, bool) or not isinstance(value, int | float) for value in size_values
        ):
            raise InvalidInputError("LesionDiffusion bbox_size_mm values must be numbers")
        size = cast(
            tuple[float, float, float],
            tuple(float(value) for value in cast(Sequence[int | float], size_values)),
        )
    center: tuple[int, int, int] | None = None
    if bbox_center_voxel is not None:
        if isinstance(bbox_center_voxel, str | bytes) or not isinstance(
            bbox_center_voxel, Sequence
        ):
            raise InvalidInputError("LesionDiffusion bbox_center_voxel must contain I, J, K")
        center = cast(tuple[int, int, int], tuple(cast(Sequence[object], bbox_center_voxel)))
    if not is_integer(seed):
        raise InvalidInputError("LesionDiffusion seed must be an integer")
    return LesionDiffusionOptions(
        organ=cast(str, organ),
        lesion_type=cast(str, lesion_type),
        bbox_size_mm=size,
        placement=cast(str, placement),
        shape=cast(str, shape),
        density=cast(str, density),
        density_variation=cast(str, density_variation),
        enhancement=cast(str, enhancement),
        surface=cast(str, surface),
        adjacent_relationship=cast(str, adjacent_relationship),
        specific_features=cast(str, specific_features),
        bbox_center_voxel=center,
        diffusion_steps=cast(int | None, diffusion_steps),
        lmnet_diffusion_steps=cast(int | None, lmnet_diffusion_steps),
        linet_diffusion_steps=cast(int | None, linet_diffusion_steps),
        sampler=sampler,
        decoder_mode=cast(str, decoder_mode),
        vq_mode=cast(str, vq_mode),
        preset=cast(Literal["default", "fast"], preset),
        seed=seed,
        inference_mode=cast(str, inference_mode),
        output_region=cast(str, output_region),
    )


def resolved_steps(options: LesionDiffusionOptions) -> tuple[int, str]:
    """Return concrete default diffusion steps and sampler after option resolution."""
    if options.diffusion_steps is None or options.sampler is None:
        raise InvalidInputError("LesionDiffusion options must be resolved before execution")
    return options.diffusion_steps, options.sampler


def linet_attributes(
    attributes: Mapping[str, object], options: LesionDiffusionOptions
) -> dict[str, object]:
    """Build image-synthesis text attributes for the selected organ and mode."""
    _, organ_name = source_organ_label(options.organ)
    omitted = {"size"}
    if options.inference_mode == "conditioned":
        omitted.add("CT value")
    return {
        **{
            key: value
            for key, value in attributes.items()
            if key not in omitted and (options.inference_mode == "source" or value != "")
        },
        "lesion location": organ_name,
    }


def lmnet_attributes(
    attributes: Mapping[str, object],
    options: LesionDiffusionOptions,
) -> dict[str, object]:
    """Build mask-synthesis text attributes using the pinned source conventions."""
    _, organ_name = source_organ_label(options.organ)
    lm_attributes = dict(attributes)
    lm_attributes["lesion location"] = organ_name
    for key in ("size", "CT value", "density variations", "density"):
        lm_attributes.pop(key, None)
    if not lm_attributes.get("specific features"):
        lm_attributes.pop("specific features", None)
    # The pinned inference path (pipeline/inference/models.py, InferMaskDiffusion) picks
    # the parenchymal phrase from coarseg minus target, and its maskdiffusion_test.yaml
    # supplies the same file for both, so solid organs always receive the protruding
    # phrase. ``placement`` does not enter here; it shapes box placement and LINet's text.
    if options.organ in _LMNET_HOLLOW_ORGANS:
        cavity = "within_lumen" if "stone" in options.lesion_type else "wall_thickening"
    else:
        cavity = "protruding_from_parenchyma"
    lm_attributes["cavity"] = with_comma(_CAVITY_TEXT[cavity])
    return lm_attributes


def structured_report(
    *,
    image_data: NumericArray,
    organ_mask: BoolArray,
    organ_label: int,
    center: tuple[int, int, int],
    bbox_size: tuple[int, int, int],
    options: LesionDiffusionOptions,
) -> dict[str, object]:
    """Build upstream's structured report for one lesion."""
    organ_values = image_data[organ_mask]
    mean_hu = float(np.mean(organ_values)) if organ_values.size else 0.0
    details = {
        "enhancement status": with_comma(options.enhancement),
        "lesion location": str(organ_label),
        "shape": with_comma(options.shape),
        "size": f"[[{' '.join(str(value) for value in bbox_size)}]] pixel,",
        "density": with_comma(options.density),
        "density variations": with_comma(options.density_variation),
        "CT value": f"Mean density of the lesion region is approximately {mean_hu:.1f} HU,",
        "surface characteristics": with_comma(options.surface),
        "relationship with adjacent organs": with_comma(options.adjacent_relationship),
        "specific features": with_comma(options.specific_features)
        if options.specific_features
        else "",
        "cavity": with_comma(_CAVITY_TEXT[options.placement]),
    }
    return {
        str(organ_label): [
            with_comma(options.shape),
            "",
            details,
            [[[int(value) for value in center]], [[int(value) for value in bbox_size]]],
        ]
    }


def with_comma(value: str) -> str:
    """Normalize an upstream report phrase to end with one comma."""
    stripped = value.strip().rstrip(",")
    return f"{stripped},"


def json_safe(value: object) -> object:
    """Convert nested mappings, sequences, and NumPy scalars to JSON-compatible values."""
    if isinstance(value, Mapping):
        return {
            str(key): json_safe(item) for key, item in cast(Mapping[object, object], value).items()
        }
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in cast(Sequence[object], value)]
    if isinstance(value, np.generic):
        return cast(object, value.item())
    return value
