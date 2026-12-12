"""Array preprocessing for the pinned upstream LesionDiffusion pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array, HostArray, TokenizerContract

import numpy as np
from medmlx_core.errors import InvalidInputError, ModelExecutionError

from lesiondiffusion_mlx.mlx_model import BiomedTextEncoder, VqAutoencoder

# Crop extents in source axis order (Z, Y, X), in voxels of the 1 mm grid: LMNet
# generates the mask on LMNET_CROP; LINet inpaints on LINET_CROP.
LMNET_CROP = (64, 152, 152)
LINET_CROP = (128, 128, 128)


def ras_to_source(array: HostArray) -> HostArray:
    """Convert a RAS-ordered ``(X, Y, Z)`` array to the source layout ``(Z, Y, X)``.

    The pinned upstream loader reorients to LAS before transposing, so the first
    (X) axis is also reversed. Expects a 3-D array and returns a C-contiguous copy.
    """
    return np.ascontiguousarray(array[::-1].transpose(2, 1, 0))


def source_to_ras(array: HostArray) -> HostArray:
    """Invert ``ras_to_source``: ``(Z, Y, X)`` LAS-ordered data back to RAS ``(X, Y, Z)``."""
    return np.ascontiguousarray(array.transpose(2, 1, 0)[::-1])


def foreground_box(mask: HostArray) -> tuple[slice, slice, slice] | None:
    """Find a 3-D mask's tight bounds without allocating coordinates per voxel."""
    box = [slice(None)] * 3
    # Start with contiguous planes, then scan only the remaining foreground box.
    for axis in sorted(range(3), key=lambda i: abs(mask.strides[i]), reverse=True):
        others = tuple(i for i in range(3) if i != axis)
        occupied = np.flatnonzero(np.any(mask[tuple(box)], axis=others))
        if not occupied.size:
            return None
        box[axis] = slice(int(occupied[0]), int(occupied[-1]) + 1)
    return box[0], box[1], box[2]


def source_crop(mask: HostArray, shape: tuple[int, int, int]) -> tuple[slice, slice, slice]:
    """Return the fixed-size crop centered on a mask's bounding box, in source axes.

    Args:
        mask: Boolean or label volume in source ``(Z, Y, X)`` order; non-zero voxels
            define the extent (the box for LMNet, the lesion for LINet).
        shape: Positive crop size ``(Z, Y, X)`` in voxels, supplied by the caller.
            The helper assumes three positive sizes and does not validate them.

    Returns:
        Slices of length ``shape`` per axis, centered on the midpoint of the mask's
        extent (integer floor) and shifted to stay inside the volume.

    Raises:
        ModelExecutionError: If ``mask`` is empty.
        InvalidInputError: If any volume axis is shorter than the crop.
    """
    box = foreground_box(mask)
    if box is None:
        raise ModelExecutionError("LesionDiffusion cannot crop an empty lesion mask")
    slices: list[slice] = []
    for axis, requested in enumerate(shape):
        center = (box[axis].start + box[axis].stop - 1) // 2
        length = mask.shape[axis]
        if length < requested:
            raise InvalidInputError(
                f"Pinned LesionDiffusion crop requires source axis {axis} >= {requested}; "
                f"got {length}"
            )
        start = min(max(center - requested // 2, 0), length - requested)
        slices.append(slice(start, start + requested))
    return slices[0], slices[1], slices[2]


@cache
def _compiled_piecewise_ct(mx: MlxRuntime, *, inverse: bool) -> Callable[[Array], Array]:
    """Compile the four-knot piecewise CT transform into a single shapeless Metal kernel."""
    inputs, outputs = (
        ((0.0, 0.2, 0.8, 1.0), (-1000.0, -200.0, 200.0, 1000.0))
        if inverse
        else ((-1000.0, -200.0, 200.0, 1000.0), (0.0, 0.2, 0.8, 1.0))
    )

    def _transform(array: Array) -> Array:
        result = mx.array(outputs[0], dtype=mx.float32)
        for index in range(3):
            slope = (outputs[index + 1] - outputs[index]) / (inputs[index + 1] - inputs[index])
            result = mx.where(
                (array >= inputs[index]) & (array < inputs[index + 1]),
                slope * (array - inputs[index]) + outputs[index],
                result,
            )
        return mx.where(array >= inputs[-1], outputs[-1], result)

    return cast("Callable[[Array], Array]", mx.compile(_transform, shapeless=True))


def piecewise_ct(array: Array, mx: MlxRuntime, *, inverse: bool = False) -> Array:
    """Apply the source's four-knot CT intensity transform on the Metal GPU.

    Map HU landmarks (-1000, -200, 200, 1000) to (0, 0.2, 0.8, 1) with
    piecewise-linear interpolation and endpoint clipping. ``inverse=True``
    swaps those landmarks to return HU, also clipping outside its input range.
    The input array may have any shape; the result is float32 with the same shape.
    Clipping means HU outside [-1000, 1000] cannot survive a round trip.
    NaN inputs fall through all comparisons to the lower output endpoint; the
    caller must reject non-finite inputs if preserving missingness is required.
    """
    return _compiled_piecewise_ct(mx, inverse=inverse)(array)


def encode_source(model: VqAutoencoder, array: Array, mx: MlxRuntime) -> Array:
    """Encode a normalized volume ``(B, C, D, H, W)`` to its VQ latent, evaluated eagerly.

    ``array`` holds ``piecewise_ct`` output in [0, 1]. The latent has half the
    spatial size, rounded down, so decoding an odd extent returns one voxel fewer;
    the runner pads to even extents first. The latent is not quantized here;
    ``VqAutoencoder.decode`` does that.
    """
    latent = model.encode(array)
    mx.eval(latent)
    return latent


def encode_attributes(
    attributes: Mapping[str, object],
    model: BiomedTextEncoder,
    tokenizer_path: Path,
    mx: MlxRuntime,
) -> Array:
    """Embed each attribute value as one BiomedCLIP text vector for cross-attention.

    Only the values of ``attributes`` are encoded, one sequence per entry in
    insertion order; keys are ignored. Tokenization runs on the host (truncated and
    padded to 256 tokens, pad id 0) and every learned text layer runs in MLX.

    Returns:
        Context of shape ``(1, len(attributes), D_ctx)``, in the text encoder's dtype.
    """
    from tokenizers import Tokenizer

    tokenizer = cast("TokenizerContract", Tokenizer.from_file(str(tokenizer_path)))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(length=256, pad_id=0, pad_token="[PAD]")
    tokens = tokenizer.encode_batch([str(value) for value in attributes.values()])
    token_ids = mx.array([token.ids for token in tokens], dtype=mx.int32)
    encoded = model(token_ids)
    mx.eval(encoded)
    return encoded[None]
