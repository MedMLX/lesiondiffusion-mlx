"""Output validation, region compositing (box/lesion), and atomic NIfTI publication."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from medmlx_core.errors import ModelExecutionError
from medmlx_core.files import publish
from medmlx_core.runtime import import_mlx
from medmlx_core.volumes import Volume, write_like

from lesiondiffusion_mlx._arrays import BoolArray, FloatArray, HostArray, NumericArray
from lesiondiffusion_mlx._geometry import Geometry, StandardizedVolume, bbox_slices
from lesiondiffusion_mlx._options import (
    DECODER_REACH_VOXELS,
    DEFAULT_OUTPUT_REGION,
    LESION_MASK,
    LOCALIZATION_MARGIN_MM,
    ORGAN_MASK,
    RAW_SYNTHETIC_CT,
    SYNTHETIC_CT,
    OutputValidation,
)

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array


def input_grid(reference: StandardizedVolume) -> tuple[slice, ...]:
    """Drop the trailing ``_pad_to_even`` voxels; the origin is unchanged."""
    return tuple(slice(0, int(size)) for size in reference.shape[:3])


def _save_like_reference(
    destination: Path,
    *,
    data: HostArray,
    reference: Volume[np.generic],
    dtype: type[np.generic],
) -> None:
    """Write ``data`` cropped to ``reference``'s grid, keeping its affine, qform and sform."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    cropped = np.asarray(data, dtype=dtype)[tuple(slice(0, size) for size in reference.data.shape)]
    write_like(destination, cropped, reference, dtype=dtype)


def output_paths(output: Path, output_region: str = DEFAULT_OUTPUT_REGION) -> dict[str, Path]:
    """Map each output role to its file; ``box`` and ``lesion`` add ``raw_image``."""
    paths = {
        "image": output / SYNTHETIC_CT,
        "mask": output / LESION_MASK,
        "organ_mask": output / ORGAN_MASK,
    }
    if output_region in {"box", "lesion"}:
        paths["raw_image"] = output / RAW_SYNTHETIC_CT
    return paths


@lru_cache(maxsize=2)
def _compiled_feather(
    mx: MlxRuntime, margin_mm: float
) -> Callable[[Array, Array, Array, Array, Array], tuple[Array, Array]]:
    """Compile the 3-D cosine feathering blend on Metal once per runtime and margin."""
    inv_margin = math.pi / margin_mm

    def blend(
        orig: Array, gen: Array, o0: Array, o1: Array, o2: Array
    ) -> tuple[Array, Array]:
        distance = mx.sqrt(o0 * o0 + o1 * o1 + o2 * o2)
        affected = distance < margin_mm
        weight = mx.where(affected, 0.5 * (1.0 + mx.cos(inv_margin * distance)), 0.0)
        transition = (weight > 0.0) & (weight < 1.0)
        mixed = mx.where(transition, gen * weight + orig * (1.0 - weight), orig)
        return mixed.astype(mx.float32), mx.sum(affected.astype(mx.uint32))

    return mx.compile(blend)


def localize_output(
    *,
    original: NumericArray,
    generated: NumericArray,
    bbox: tuple[slice, slice, slice],
    spacing_mm: tuple[float, float, float],
    margin_mm: float = LOCALIZATION_MARGIN_MM,
) -> tuple[FloatArray, dict[str, object]]:
    """Composite the generated CT into the original CT around the box using Metal."""
    if original.shape != generated.shape:
        raise ModelExecutionError("LesionDiffusion raw output shape does not match the original CT")
    spacing = np.asarray(spacing_mm, dtype=np.float64)
    radius = np.ceil(max(0.0, margin_mm) / spacing).astype(int)
    start = np.asarray([int(value.start) for value in bbox])
    stop = np.asarray([int(value.stop) for value in bbox])
    low = np.maximum(0, start - radius)
    high = np.minimum(np.asarray(original.shape[:3]), stop + radius)
    region = cast(
        tuple[slice, slice, slice],
        tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True)),
    )
    localized = np.asarray(original, dtype=np.float32).copy()
    if margin_mm > 0 and all(int(b) > int(a) for a, b in zip(low, high, strict=True)):
        mx = import_mlx()
        offsets: list[Array] = []
        for axis in range(3):
            coordinates = np.arange(int(low[axis]), int(high[axis]))
            offset = (
                np.where(
                    coordinates < start[axis],
                    start[axis] - coordinates,
                    np.where(coordinates >= stop[axis], coordinates - (stop[axis] - 1), 0),
                )
                * spacing[axis]
            ).astype(np.float32)
            shape = [1, 1, 1]
            shape[axis] = offset.size
            offsets.append(mx.array(offset.reshape(shape), dtype=mx.float32))
        blended, count = _compiled_feather(mx, float(margin_mm))(
            mx.array(np.ascontiguousarray(localized[region]), dtype=mx.float32),
            mx.array(np.ascontiguousarray(generated[region]), dtype=mx.float32),
            offsets[0],
            offsets[1],
            offsets[2],
        )
        mx.eval(blended, count)
        localized[region] = np.asarray(blended, dtype=np.float32)
        weighted_count = int(cast(int | float, count.item()))
    else:
        weighted_count = int(np.prod(np.maximum(0, stop - start))) if margin_mm > 0 else 0
    localized[bbox] = generated[bbox]
    return localized, {
        "policy": "bbox_generated_cosine_feather_to_original_ct",
        "margin_mm": margin_mm,
        "blend_weight": "0.5 * (1 + cos(pi * distance_mm / margin_mm))",
        "distance_metric": "euclidean_voxel_center_distance_in_physical_mm",
        "bounding_box": {
            "start_voxel": [int(value) for value in start],
            "stop_voxel_exclusive": [int(value) for value in stop],
        },
        "affected_region": {
            "start_voxel": [int(value) for value in low],
            "stop_voxel_exclusive": [int(value) for value in high],
            "weighted_voxel_count": weighted_count,
        },
        "outside_affected_region": "original_ct_cast_float32",
    }


def apply_lesion_change(
    *,
    original: NumericArray,
    generated: NumericArray,
    reconstruction: NumericArray,
    lesion: BoolArray,
    reach_voxels: int = DECODER_REACH_VOXELS,
) -> tuple[FloatArray, dict[str, object]]:
    """Add the lesion's change to the original CT around the lesion."""
    from scipy.ndimage import maximum_filter

    if not original.shape == generated.shape == reconstruction.shape == lesion.shape:
        raise ModelExecutionError("LesionDiffusion lesion change arrays differ in shape")
    points = np.argwhere(lesion)
    if points.size == 0:
        raise ModelExecutionError("LesionDiffusion lesion change needs a non-empty lesion")
    low = np.maximum(points.min(axis=0) - reach_voxels, 0)
    high = np.minimum(points.max(axis=0) + reach_voxels + 1, np.asarray(original.shape[:3]))
    region = cast(
        tuple[slice, slice, slice],
        tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True)),
    )
    reached = maximum_filter(lesion[region].astype(np.uint8), size=2 * reach_voxels + 1) > 0
    change = np.asarray(generated[region], dtype=np.float32) - np.asarray(
        reconstruction[region], dtype=np.float32
    )
    localized = np.asarray(original, dtype=np.float32).copy()
    window = localized[region]
    window[reached] += change[reached]
    input_window = np.asarray(original[region], dtype=np.float64)
    surroundings = reached & ~lesion[region] & (np.abs(input_window) < 1000)
    offset = (
        np.asarray(reconstruction[region], dtype=np.float64)[surroundings]
        - input_window[surroundings]
    )
    return localized, {
        "policy": "original_plus_generated_minus_input_reconstruction",
        "reach_voxels": reach_voxels,
        "reach_metric": "per_axis_voxel_distance_from_nearest_lesion_voxel",
        "changed_region": {
            "start_voxel": [int(value) for value in low],
            "stop_voxel_exclusive": [int(value) for value in high],
            "voxel_count": int(np.count_nonzero(reached)),
        },
        "input_reconstruction_offset_hu": round(float(offset.mean()), 3) if offset.size else None,
        "outside_changed_region": "original_ct_cast_float32",
    }


def materialize_arrays(
    *,
    outputs: Mapping[str, Path],
    geometry: Geometry,
    image_data: HostArray,
    lesion_data: HostArray,
    output_region: str = DEFAULT_OUTPUT_REGION,
    input_reconstruction: HostArray | None = None,
) -> tuple[OutputValidation, dict[str, object] | None]:
    """Validate the generated arrays and publish every output NIfTI file atomically."""
    if (
        image_data.shape != geometry.reference.shape
        or lesion_data.shape != geometry.reference.shape
    ):
        raise ModelExecutionError("LesionDiffusion generated arrays differ from the input grid")
    if not np.all(np.isfinite(image_data)) or not np.all(np.isfinite(lesion_data)):
        raise ModelExecutionError("LesionDiffusion generated arrays contain non-finite voxels")
    if output_region == "lesion":
        if input_reconstruction is None or input_reconstruction.shape != image_data.shape:
            raise ModelExecutionError(
                "LesionDiffusion lesion output needs the input reconstruction"
            )
        if not np.all(np.isfinite(input_reconstruction)):
            raise ModelExecutionError(
                "LesionDiffusion input reconstruction contains non-finite voxels"
            )
    lesion = (lesion_data[input_grid(geometry.output_reference)] == 2).astype(np.uint8)
    if not np.any(lesion):
        raise ModelExecutionError("LesionDiffusion mask output does not contain lesion label 2")
    images: list[tuple[HostArray, str]] = [(image_data, "image")]
    compositing: dict[str, object] | None = None
    if output_region == "box":
        box = cast(
            tuple[slice, slice, slice],
            bbox_slices(geometry.center, geometry.bbox_size_voxel, geometry.reference.shape),
        )
        points = np.argwhere(lesion)
        low, high = points.min(axis=0), points.max(axis=0) + 1
        kept = cast(
            tuple[slice, slice, slice],
            tuple(
                slice(min(int(part.start), int(a)), max(int(part.stop), int(b)))
                for part, a, b in zip(box, low, high, strict=True)
            ),
        )
        localized, compositing = localize_output(
            original=geometry.source_data,
            generated=cast(NumericArray, image_data),
            bbox=kept,
            spacing_mm=geometry.reference.zooms,
        )
        compositing["kept_region"] = (
            "lesion_mask_box"
            if geometry.lesion_mask is not None
            else "requested_box_union_lesion_bounding_box"
        )
        compositing["requested_box"] = {
            "start_voxel": [int(part.start) for part in box],
            "stop_voxel_exclusive": [int(part.stop) for part in box],
        }
        images = [(localized, "image"), (image_data, "raw_image")]
    elif output_region == "lesion":
        localized, compositing = apply_lesion_change(
            original=geometry.source_data,
            generated=cast(NumericArray, image_data),
            reconstruction=cast(NumericArray, input_reconstruction),
            lesion=lesion_data == 2,
        )
        images = [(localized, "image"), (image_data, "raw_image")]
    if output_region in {"box", "lesion"} and not np.all(np.isfinite(images[0][0])):
        raise ModelExecutionError("LesionDiffusion localized output contains non-finite voxels")
    organ = np.where(geometry.organ_mask, geometry.organ_label, 0).astype(np.uint8)
    writes: list[tuple[HostArray, str, type[np.generic]]] = [
        *((data, role, np.float32) for data, role in images),
        (lesion, "mask", np.uint8),
        (organ, "organ_mask", np.uint8),
    ]
    reference = cast(Volume[np.generic], geometry.output_reference)
    publish(
        {
            outputs[role]: partial(
                _save_like_reference, data=data, reference=reference, dtype=dtype
            )
            for data, role, dtype in writes
        }
    )
    validation: OutputValidation = {
        "schema_version": 1,
        "lesion_voxel_count": int(lesion.sum()),
        "finite": True,
        "method": "input_grid_shape_and_finite_voxels",
    }
    return validation, compositing
