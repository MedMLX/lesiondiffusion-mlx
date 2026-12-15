"""Volume standardization, RAS 1 mm Metal resampling, and mask/box geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.metal_resample import nearest_labels
from medmlx_core.transforms import axis_codes, orient, spatial_resample
from medmlx_core.volumes import StoredScalar, Volume, read_volume

from lesiondiffusion_mlx._arrays import BoolArray, HostArray, NumericArray
from lesiondiffusion_mlx._options import (
    HOLLOW_ORGANS,
    LesionDiffusionOptions,
    check_box_source,
    source_organ_label,
)
from lesiondiffusion_mlx.mlx_pipeline import (
    LINET_CROP,
    LMNET_CROP,
    foreground_box,
    ras_to_source,
    source_crop,
)

_RAS_AXCODES: Final = "RAS"
_LABEL_RANGE_ERRORS: Final = {
    "organ mask": (
        "Supplied organ mask must be binary with label 1 for the selected organ; "
        "extract that organ from a labeled anatomy map first"
    ),
    "anatomy mask": "Anatomy mask must use upstream TotalSegmentator v1 labels 0-104",
    "lesion mask": (
        "Supplied lesion mask must be binary with label 1 for the lesion; "
        "extract one lesion from a labeled segmentation first"
    ),
}


@dataclass(frozen=True, eq=False)
class StandardizedVolume(Volume[StoredScalar]):
    """``medmlx_core.volumes.Volume`` exposing ``shape`` and ``dataobj`` compatibility."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return voxel array shape."""
        return self.data.shape

    @property
    def dataobj(self) -> HostArray:
        """Return the underlying voxel array."""
        return self.data

    @classmethod
    def from_volume(cls, volume: Volume[StoredScalar], data: NumericArray) -> StandardizedVolume:
        """Rebuild a standardized volume preserving header geometry."""
        return cls(
            data=cast("np.ndarray[tuple[int, ...], np.dtype[StoredScalar]]", data),
            affine=volume.affine,
            path=volume.path,
            zooms=volume.zooms,
            sform=volume.sform,
            sform_code=volume.sform_code,
            qform=volume.qform,
            qform_code=volume.qform_code,
            header=volume.header,
        )


@dataclass(frozen=True, slots=True)
class Geometry:
    """Standardized inputs shared by every stage."""

    reference: StandardizedVolume
    output_reference: StandardizedVolume
    source_data: NumericArray
    organ_mask: BoolArray
    organ_label: int
    organ_source: dict[str, object]
    bbox_mask: HostArray
    bbox_size_voxel: tuple[int, int, int]
    center: tuple[int, int, int]
    anatomy_mask: HostArray | None = None
    lesion_mask: BoolArray | None = None


def linet_latent_window(
    lesion: BoolArray, *, linet_crop: tuple[int, int, int] = LINET_CROP
) -> tuple[slice, slice, slice]:
    """Return LINet's sampling window on the latent grid for a source-order lesion."""
    crop = source_crop(lesion, linet_crop)
    latent_box = foreground_box(lesion[::2, ::2, ::2])
    slices: list[slice] = []
    for axis, (part, requested) in enumerate(zip(crop, linet_crop, strict=True)):
        start = int(part.start)
        if start % 2 != 0:
            max_start = int(lesion.shape[axis]) - requested
            candidates = [s for s in (start - 1, start + 1) if 0 <= s <= max_start]
            if latent_box is not None:
                lbox = latent_box[axis]
                fitting = [
                    s
                    for s in candidates
                    if s // 2 <= lbox.start and lbox.stop <= (s + requested) // 2
                ]
                if fitting:
                    candidates = fitting
            if candidates:
                start = candidates[0]
        stop = start + requested
        slices.append(slice(start // 2, stop // 2))
    return slices[0], slices[1], slices[2]


def require_linet_coverage(
    lesion: BoolArray, *, linet_crop: tuple[int, int, int] = LINET_CROP
) -> None:
    """Refuse a source-order lesion that LINet would leave partly or wholly unpainted."""
    latent = lesion[::2, ::2, ::2]
    if not np.any(latent):
        raise InvalidInputError(
            "Lesion mask has no voxel on LINet's half-resolution latent grid; "
            "supply a lesion at least two voxels thick on each axis"
        )
    window = linet_latent_window(lesion, linet_crop=linet_crop)
    if np.count_nonzero(latent[window]) != np.count_nonzero(latent):
        points = np.argwhere(lesion)
        extent = tuple(int(size) for size in (points.max(axis=0) - points.min(axis=0) + 1)[::-1])
        raise InvalidInputError(
            f"Lesion of {extent} voxels (RAS X, Y, Z) on the 1 mm grid does not fit "
            f"LINet's inpainting crop of {linet_crop[::-1]} voxels"
        )


def require_box_in_lmnet_crop(
    bbox_size: tuple[int, int, int], *, lmnet_crop: tuple[int, int, int] = LMNET_CROP
) -> None:
    """Refuse a box, in RAS voxels of the 1 mm grid, larger than LMNet's mask crop."""
    if any(size > limit for size, limit in zip(bbox_size, lmnet_crop[::-1], strict=True)):
        raise InvalidInputError(
            f"LesionDiffusion box of {bbox_size} voxels (RAS X, Y, Z) on the 1 mm grid "
            f"exceeds LMNet's mask crop of {lmnet_crop[::-1]} voxels; reduce bbox_size_mm"
        )


def require_network_crops(
    shape: tuple[int, ...],
    crops: Sequence[tuple[str, tuple[int, int, int]]],
) -> None:
    """Reject a padded RAS grid smaller than a network's fixed crop, before it loads."""
    for stage, crop in crops:
        required = crop[::-1]
        if any(size < minimum for size, minimum in zip(shape, required, strict=True)):
            raise InvalidInputError(
                f"Pinned LesionDiffusion {stage} crop requires RAS shape >= {required}; got {shape}"
            )


def is_ras_1mm_axis_aligned(volume: Volume[StoredScalar]) -> bool:
    """True when ``volume`` is already RAS, 1 mm isotropic, and axis-aligned."""
    return bool(
        axis_codes(volume.affine) == _RAS_AXCODES
        and np.allclose(volume.zooms, (1.0, 1.0, 1.0), atol=0.01, rtol=0)
        and np.allclose(volume.affine[:3, :3], np.eye(3), atol=1e-4, rtol=0)
    )


def _resample_affine_metal(
    reoriented: NumericArray,
    reoriented_affine: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    new_affine: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    output_shape: tuple[int, int, int],
    *,
    order: Literal[0, 1],
) -> NumericArray:
    """Resample an axis-aligned RAS volume on Metal matching SciPy affine conventions."""
    if order == 1:
        source = reoriented[None].astype(np.float32, copy=False)
        resampled, _ = spatial_resample(
            source,
            reoriented_affine,
            new_affine,
            output_shape,
            mode="bilinear",
            backend="metal",
        )
        return cast(NumericArray, resampled[0])
    xform = np.linalg.solve(reoriented_affine, new_affine)
    raw = [np.arange(output_shape[a]) * xform[a, a] + xform[a, 3] for a in range(3)]
    oob = [(r < 0) | (r > reoriented.shape[a] - 1) for a, r in enumerate(raw)]
    coords = [
        np.clip(np.floor(r + 0.5).astype(np.intp), 0, reoriented.shape[a] - 1)
        for a, r in enumerate(raw)
    ]
    labels = nearest_labels(reoriented.astype(np.uint8, copy=False), coords)
    for axis, mask in enumerate(oob):
        if mask.any():
            sl: list[slice | np.ndarray[tuple[int, ...], np.dtype[np.bool_]]] = [
                slice(None),
                slice(None),
                slice(None),
            ]
            sl[axis] = mask
            labels[tuple(sl)] = 0
    return cast(NumericArray, labels.astype(reoriented.dtype, copy=False))


def _updated_volume(
    volume: Volume[StoredScalar],
    data: NumericArray,
    affine: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
) -> StandardizedVolume:
    """Build a ``StandardizedVolume`` whose NIfTI header matches ``affine`` and ``data.dtype``."""
    header = volume.header.copy()
    header.set_xyzt_units("mm")
    header.set_data_dtype(data.dtype.type)
    sform_code = int(volume.sform_code) if volume.sform_code else 1
    qform_code = int(volume.qform_code) if volume.qform_code else 1
    header.set_sform(affine, sform_code)
    header.set_qform(affine, qform_code)
    zooms = tuple(float(value) for value in np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0)))
    return StandardizedVolume(
        data=cast("np.ndarray[tuple[int, ...], np.dtype[StoredScalar]]", data),
        affine=affine,
        path=volume.path,
        zooms=(zooms[0], zooms[1], zooms[2]),
        sform=affine,
        sform_code=sform_code,
        qform=affine,
        qform_code=qform_code,
        header=header,
    )


def standardize_to_ras_1mm(
    volume: Volume[StoredScalar],
    data: NumericArray,
    *,
    order: Literal[0, 1],
    resampling: Literal["source", "affine"] = "source",
) -> tuple[StandardizedVolume, NumericArray]:
    """Reorient and resample a millimeter ``Volume`` to an axis-aligned RAS 1 mm grid."""
    if is_ras_1mm_axis_aligned(volume):
        if (int(volume.header["xyzt_units"]) & 0x07) != 2:
            standardized = _updated_volume(volume, data, volume.affine)
            return standardized, data
        return StandardizedVolume.from_volume(volume, data), data
    reoriented_4d, reoriented_affine = orient(
        cast(HostArray, data)[None], volume.affine, _RAS_AXCODES
    )
    reoriented = cast(NumericArray, reoriented_4d[0])
    linear = reoriented_affine[:3, :3]
    if not np.allclose(linear, np.diag(np.diagonal(linear)), atol=1e-4, rtol=0):
        raise InvalidInputError(
            "LesionDiffusion requires an axis-aligned grid; this NIfTI's transform is "
            "oblique and is not resampled automatically"
        )
    zoom_factors = tuple(float(value) for value in np.abs(np.diagonal(linear)))
    if np.allclose(zoom_factors, 1.0, atol=1e-6):
        resampled, new_affine = reoriented, reoriented_affine
    else:
        new_affine = np.array(reoriented_affine, dtype=np.float64, copy=True)
        new_affine[:3, :3] = np.diag(np.sign(np.diagonal(linear)))
        if resampling == "source":
            from scipy.ndimage import zoom

            resampled = cast(NumericArray, zoom(reoriented, zoom_factors, order=order))
        else:
            output_shape = cast(
                tuple[int, int, int],
                tuple(
                    max(1, round(size * spacing))
                    for size, spacing in zip(reoriented.shape, zoom_factors, strict=True)
                ),
            )
            resampled = _resample_affine_metal(
                reoriented, reoriented_affine, new_affine, output_shape, order=order
            )
    return _updated_volume(volume, resampled, new_affine), resampled


def pad_to_even(
    image: StandardizedVolume, data: NumericArray, *, mode: Literal["edge", "constant"]
) -> tuple[StandardizedVolume, NumericArray]:
    """Pad trailing voxels so every spatial axis is even, keeping the origin fixed."""
    pad_width = tuple((0, 1) if size % 2 else (0, 0) for size in data.shape)
    if not any(width[1] for width in pad_width):
        return image, data
    padded = (
        np.pad(data, pad_width, mode="edge")
        if mode == "edge"
        else np.pad(data, pad_width, mode="constant", constant_values=0)
    )
    header = image.header.copy()
    header.set_data_dtype(padded.dtype.type)
    padded_volume = StandardizedVolume(
        data=cast("np.ndarray[tuple[int, ...], np.dtype[StoredScalar]]", padded),
        affine=image.affine,
        path=image.path,
        zooms=image.zooms,
        sform=image.sform,
        sform_code=image.sform_code,
        qform=image.qform,
        qform_code=image.qform_code,
        header=header,
    )
    return padded_volume, padded


def load_standardized_ct(
    path: Path, *, resampling: Literal["source", "affine"] = "source"
) -> tuple[StandardizedVolume, NumericArray]:
    """Load a finite 3-D NIfTI CT and standardize it to the RAS 1 mm grid (unpadded)."""
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise InvalidInputError("LesionDiffusion input must be a .nii or .nii.gz NIfTI")
    volume = read_volume(path, role="input CT NIfTI", dtype=None)
    return standardize_to_ras_1mm(
        volume, cast(NumericArray, volume.data), order=1, resampling=resampling
    )


def load_label_map(
    reference: StandardizedVolume,
    supplied_mask: Path,
    role: str,
    *,
    max_label: Literal[1, 104],
    resampling: Literal["source", "affine"] = "source",
) -> NumericArray:
    """Load an integer label map onto ``reference``'s grid (nearest-neighbor, zero-padded)."""
    volume = read_volume(supplied_mask, role=f"{role} NIfTI", dtype=None)
    data = cast(NumericArray, volume.data)
    if data.dtype.kind in "biu":
        # Integer maps need only a range check. Avoid sorting an entire volume.
        values = np.asarray([data.min(initial=0), data.max(initial=0)])
    else:
        if not np.all(np.isfinite(data)):
            raise InvalidInputError(f"LesionDiffusion {role} contains non-finite values")
        values = np.unique(data)
    if np.any(values < 0) or np.any(values != np.floor(values)):
        raise InvalidInputError(f"{role.capitalize()} labels must be non-negative integers")
    if np.any(values > max_label):
        raise InvalidInputError(_LABEL_RANGE_ERRORS[role])
    image, data = standardize_to_ras_1mm(volume, data, order=0, resampling=resampling)
    image, data = pad_to_even(image, data, mode="constant")
    if image.shape != reference.shape or not np.allclose(
        image.affine, reference.affine, atol=1e-4, rtol=0
    ):
        raise InvalidInputError(f"LesionDiffusion {role} must share the input CT grid")
    return data


def prepare_organ_mask(
    *,
    reference: StandardizedVolume,
    supplied_mask: Path,
    resampling: Literal["source", "affine"] = "source",
) -> tuple[BoolArray, dict[str, object]]:
    """Load the binary organ mask on the CT's even-padded grid."""
    provenance: dict[str, object] = {
        "producer": "supplied_organ_mask",
        "mask": supplied_mask.as_posix(),
        "binary_label_id": 1,
        "requires_human_review": True,
        "is_ground_truth": False,
    }
    data = load_label_map(
        reference, supplied_mask, "organ mask", max_label=1, resampling=resampling
    )
    # Labels are already restricted to 0 and 1 before nearest-neighbor resampling.
    organ = data > 0
    if not np.any(organ):
        raise InvalidInputError(
            "Organ mask must contain exactly one foreground label; multi-label maps are ambiguous"
        )
    return organ, provenance


def prepare_lesion_mask(
    *,
    reference: StandardizedVolume,
    supplied_mask: Path,
    organ_mask: BoolArray,
    resampling: Literal["source", "affine"] = "source",
    linet_crop: tuple[int, int, int] = LINET_CROP,
) -> tuple[BoolArray, dict[str, object]]:
    """Load a supplied binary lesion mask that replaces LMNet's output."""
    from scipy import ndimage

    data = load_label_map(
        reference, supplied_mask, "lesion mask", max_label=1, resampling=resampling
    )
    lesion = data > 0
    box = foreground_box(lesion)
    if box is None:
        raise InvalidInputError(
            "Lesion mask contains no lesion voxels (label 1) after standardization to RAS 1 mm"
        )
    # Outside the box every voxel is background, so connectivity is unchanged.
    crop = lesion[box]
    _, components = ndimage.label(crop)
    if components != 1:
        raise InvalidInputError(
            "Lesion mask must be one connected lesion; found "
            f"{components} components after standardization to RAS 1 mm"
        )
    voxels_inside_organ = int(np.count_nonzero(crop & organ_mask[box]))
    if voxels_inside_organ == 0:
        raise InvalidInputError(
            "Lesion mask does not overlap the organ mask; place the lesion in the selected organ"
        )
    require_linet_coverage(cast(BoolArray, ras_to_source(lesion)), linet_crop=linet_crop)
    provenance: dict[str, object] = {
        "producer": "supplied_lesion_mask",
        "mask": supplied_mask.as_posix(),
        "binary_label_id": 1,
        "voxel_count": int(np.count_nonzero(crop)),
        "voxels_inside_organ": voxels_inside_organ,
    }
    return lesion, provenance


def resolve_bbox_center(
    *,
    organ_mask: BoolArray,
    bbox_size: tuple[int, int, int],
    placement: str,
    requested_center: tuple[int, int, int] | None,
    seed: int,
    organ: str = "liver",
) -> tuple[int, int, int]:
    """Return the box center ``(I, J, K)`` in voxels, as upstream preprocessing places it."""
    from scipy.ndimage import binary_erosion, minimum_filter

    if requested_center is not None:
        if bbox_slices(requested_center, bbox_size, organ_mask.shape) is None:
            raise InvalidInputError("Requested bbox_center_voxel does not fit the image grid")
        return requested_center
    rng = np.random.RandomState(seed)
    region = organ_mask
    if organ in HOLLOW_ORGANS and placement in {"within_lumen", "wall_thickening"}:
        eroded = binary_erosion(organ_mask, iterations=5)
        region = eroded if placement == "within_lumen" else organ_mask & ~eroded
        if not np.any(region):
            region = organ_mask
    # Flat indices follow argwhere's C order. RandomState shuffles the
    # same number of positions without having to swap coordinate rows.
    candidates = np.flatnonzero(region)
    if not len(candidates):
        raise InvalidInputError("No organ voxels available for box placement")
    half = np.asarray(bbox_size) // 2
    center = None
    if organ not in HOLLOW_ORGANS and placement == "inside_parenchyma":
        rng.shuffle(candidates)
        # Most boxes fit within a few probes. For thin organs, test all
        # remaining centers at once rather than scanning them in Python.
        probes = candidates[:64]
        for index in probes:
            candidate = np.asarray(np.unravel_index(int(index), region.shape))
            low, high = candidate - half, candidate + half
            if np.any(low < 0) or np.any(high >= organ_mask.shape):
                continue
            if np.all(organ_mask[tuple(slice(a, b + 1) for a, b in zip(low, high, strict=True))]):
                center = candidate
                break
        if center is None and candidates.size > probes.size:
            # Source includes both endpoints even when a box size is even.
            footprint = tuple(int(2 * radius + 1) for radius in half)
            valid = minimum_filter(region, size=footprint, mode="constant")
            eligible = valid.ravel()[candidates]
            if np.any(eligible):
                index = candidates[eligible.argmax()]
                center = np.asarray(np.unravel_index(int(index), region.shape))
        if center is None:
            # The fallback draws from the original order after the shuffle.
            candidates = np.flatnonzero(region)
    if center is None:
        index = candidates[rng.randint(len(candidates))]
        center = np.asarray(np.unravel_index(int(index), region.shape))
    center = np.maximum(center, half)
    center = np.minimum(center, np.asarray(organ_mask.shape) - half - 1)
    return int(center[0]), int(center[1]), int(center[2])


def bbox_slices(
    center: tuple[int, int, int],
    size: tuple[int, int, int],
    shape: tuple[int, ...],
) -> tuple[slice, slice, slice] | None:
    """Return the box as slices ``[center - size // 2, center + size // 2)``, or ``None``."""
    half = np.asarray(size) // 2
    low, high = np.asarray(center) - half, np.asarray(center) + half
    if np.any(low < 0) or np.any(high > shape):
        return None
    slices = [slice(int(a), int(b)) for a, b in zip(low, high, strict=True)]
    return slices[0], slices[1], slices[2]


def bbox_mask(
    shape: tuple[int, ...],
    center: tuple[int, int, int],
    size: tuple[int, int, int],
) -> HostArray:
    """Return a uint8 volume of ``shape`` with 2 inside the box and 0 elsewhere."""
    slices = bbox_slices(center, size, shape)
    if slices is None:
        raise InvalidInputError("Resolved LesionDiffusion bbox extends outside the image")
    mask = np.zeros(shape, dtype=np.uint8)
    mask[slices] = 2
    return mask


def lesion_box(lesion: BoolArray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return ``(center, size)`` in voxels of the box a supplied lesion mask defines."""
    box = foreground_box(lesion)
    if box is None:
        raise ValueError("Cannot calculate a bounding box for an empty lesion")
    low = np.asarray([part.start for part in box]) // 2 * 2
    high = (np.asarray([part.stop for part in box]) + 1) // 2 * 2
    size = high - low
    center = low + size // 2
    return (
        (int(center[0]), int(center[1]), int(center[2])),
        (int(size[0]), int(size[1]), int(size[2])),
    )


def prepare_geometry(
    *,
    source: Path,
    supplied_mask: Path,
    options: LesionDiffusionOptions,
    supplied_anatomy: Path | None = None,
    supplied_lesion: Path | None = None,
    lmnet_crop: tuple[int, int, int] = LMNET_CROP,
    linet_crop: tuple[int, int, int] = LINET_CROP,
) -> Geometry:
    """Standardize the inputs and place the box."""
    check_box_source(
        bbox_size_mm=options.bbox_size_mm,
        bbox_center_voxel=options.bbox_center_voxel,
        lesion_mask_supplied=supplied_lesion is not None,
    )
    resampling: Literal["source", "affine"] = (
        "source" if options.inference_mode == "source" else "affine"
    )
    output_reference, standardized = load_standardized_ct(source, resampling=resampling)
    reference, source_data = pad_to_even(output_reference, standardized, mode="edge")
    organ_label = 1
    organ_mask, organ_source = prepare_organ_mask(
        reference=reference,
        supplied_mask=supplied_mask,
        resampling=resampling,
    )
    anatomy_mask = None
    if supplied_anatomy is not None:
        anatomy_mask = load_label_map(
            reference, supplied_anatomy, "anatomy mask", max_label=104, resampling=resampling
        )
        values = np.unique(anatomy_mask)
        source_label, _ = source_organ_label(options.organ)
        if not np.array_equal(anatomy_mask == source_label, organ_mask):
            raise InvalidInputError(
                "Anatomy mask selected-organ label must match the binary organ mask"
            )
        anatomy_mask = anatomy_mask.astype(np.uint8)
        organ_source["anatomy_mask"] = {
            "path": supplied_anatomy.as_posix(),
            "label_vocabulary": "upstream_totalsegmentator_v1_104",
            "labels_present": [int(value) for value in values],
        }
    lesion_mask = None
    if supplied_lesion is None:
        size_mm = cast(tuple[float, float, float], options.bbox_size_mm)
        spacing_mm = reference.zooms
        bbox_size = tuple(round(size_mm[index] / spacing_mm[index]) for index in range(3))
        bbox_size_voxel = cast(tuple[int, int, int], bbox_size)
        require_box_in_lmnet_crop(bbox_size_voxel, lmnet_crop=lmnet_crop)
        center = resolve_bbox_center(
            organ_mask=organ_mask,
            bbox_size=bbox_size_voxel,
            placement=options.placement,
            requested_center=options.bbox_center_voxel,
            seed=options.seed,
            organ=options.organ,
        )
        bbox_array = bbox_mask(reference.shape, center, bbox_size_voxel)
        require_network_crops(reference.shape, (("LMNet", lmnet_crop), ("LINet", linet_crop)))
    else:
        require_network_crops(reference.shape, (("LINet", linet_crop),))
        lesion_mask, lesion_source = prepare_lesion_mask(
            reference=reference,
            supplied_mask=supplied_lesion,
            organ_mask=organ_mask,
            resampling=resampling,
            linet_crop=linet_crop,
        )
        center, bbox_size_voxel = lesion_box(lesion_mask)
        organ_source["lesion_mask"] = {
            **lesion_source,
            "box": "lesion_bounding_box_widened_to_even_voxel_indices",
        }
        bbox_array = bbox_mask(reference.shape, center, bbox_size_voxel)
    return Geometry(
        reference,
        output_reference,
        source_data,
        organ_mask,
        organ_label,
        organ_source,
        bbox_array,
        bbox_size_voxel,
        center,
        anatomy_mask,
        lesion_mask,
    )
