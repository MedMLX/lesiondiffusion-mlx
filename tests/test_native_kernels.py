"""Conditioned-mode fast paths: NAX and pointwise convolution, dense and attention.

Convolution bounds separate the error sources. Each FP16 rounding adds at most
half a unit of FP16 spacing; FP32 accumulation adds a small multiple of FP32
epsilon times the sum of absolute products, which an FP16 accumulator would
exceed by about four orders of magnitude. An FP16 rounding of every operand of
one factor (folded upsampling weights, a separately rounded normalized input)
adds at most ``2**-11`` times that sum. FP32 exact mode splits each FP32
operand into two FP16 parts and drops only their product of low parts, adding
a small multiple of ``2**-22`` times the same sum.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from medmlx_core.flash_attention import flash_attention, flash_eligible
from medmlx_core.nax_conv import (
    DISABLE_ENV as _CORE_DISABLE_ENV,
)
from medmlx_core.nax_conv import (
    nax_conv3d,
    pack_upsample_weight,
    pack_weight,
)
from medmlx_core.ops import conv3d_ncdhw

from lesiondiffusion_mlx._arrays import NumericArray
from lesiondiffusion_mlx.mlx_model import SourceLayers, nax_available

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array

_ACCUMULATION_EPS = 8 * 2.0**-23
_OPERAND_ROUNDING = 2.0**-11


def _host(mx: MlxRuntime, array: Array) -> NumericArray:
    """Convert a native array to a float64 host comparison array."""
    return cast(NumericArray, np.array(array.astype(mx.float32))).astype(np.float64)


def _half_spacing(values: NumericArray) -> NumericArray:
    """Compute float16 spacing around host values."""
    return np.spacing(np.abs(values).astype(np.float16)).astype(np.float64) / 2


def _case(
    mx: MlxRuntime, shape: tuple[int, ...], out_channels: int, kernel: int, seed: int
) -> tuple[Array, Array, Array]:
    """Create seeded native convolution inputs and weights."""
    rng = np.random.default_rng(seed)
    create = mx.array
    channels = shape[1]
    x = create(rng.normal(size=shape).astype(np.float16))
    scale = (channels * kernel**3) ** -0.5
    weight = create(
        (rng.normal(size=(out_channels, channels, kernel, kernel, kernel)) * scale).astype(
            np.float16
        )
    )
    bias = create((rng.normal(size=(out_channels,)) * 0.1).astype(np.float16))
    return x, weight, bias


def _reference(
    mx: MlxRuntime, x: Array, weight: Array, bias: Array | None, padding: int, stride: int = 1
) -> tuple[NumericArray, NumericArray, NumericArray]:
    """FP32 sum without bias, FP32 result and sum of absolute terms (TF32 is disabled)."""

    def convolve(values: Array, kernel: Array, offset: Array | None) -> NumericArray:
        """Run the reference convolution for a numerical case."""
        result = conv3d_ncdhw(
            values.astype(mx.float32),
            kernel.astype(mx.float32),
            None if offset is None else offset.astype(mx.float32),
            padding=padding,
            stride=stride,
            mx=mx,
        )
        return _host(mx, result)

    products = convolve(x, weight, None)
    result = products if bias is None else convolve(x, weight, bias)

    def absolute(value: Array) -> Array:
        """Return absolute host values as a native array."""
        return mx.array(np.abs(_host(mx, value)).astype(np.float32))

    magnitude = convolve(absolute(x), absolute(weight), None if bias is None else absolute(bias))
    return products, result, magnitude


def _skip_without_nax(mx: MlxRuntime) -> None:
    """Skip neural-accelerator cases when the required device is unavailable."""
    if not nax_available(mx):
        pytest.skip("NAX convolution needs an M5-class GPU and macOS 26.2")


@pytest.mark.parametrize("upsample", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_nax_scales_overflowing_branch_before_store_and_residual(
    mx: MlxRuntime, upsample: bool, with_residual: bool
) -> None:
    """A 75000-valued branch stays finite without scaling its existing residual."""
    _skip_without_nax(mx)
    create = mx.array
    x = mx.zeros((1, 16, 2, 2, 2), dtype=mx.float16)
    weight = mx.zeros((1, 16, 3, 3, 3), dtype=mx.float16)
    # An FP32 convolution accumulator can exceed half range before the store.
    bias = create([75000.0], dtype=mx.float32)
    spatial = 4 if upsample else 2
    shape = (1, 1, spatial, spatial, spatial)
    residual = mx.full(shape, 8192.0, dtype=mx.float16) if with_residual else None
    def _pack(w: Array, rt: MlxRuntime) -> Array:
        return (
            pack_upsample_weight(w, rt, layout="ncdhw")
            if upsample
            else pack_weight(w, rt, layout="ncdhw")
        )

    actual = nax_conv3d(
        x,
        _pack(weight, mx),
        bias,
        layout="ncdhw",
        upsample=upsample,
        residual=residual,
        output_scale=0.25,
        mx=mx,
    )
    mx.eval(actual)
    expected = np.full(shape, 75000.0 * 0.25 + (8192.0 if with_residual else 0), np.float16)
    np.testing.assert_array_equal(_host(mx, actual), expected.astype(np.float64))


def test_native_norm_silu_conv_fuses_normalization_shift_and_residual(mx: MlxRuntime) -> None:
    """Compare fused normalization, activation, shift, and residual with the reference."""
    rng = np.random.default_rng(13)
    create = mx.array
    x, weight, bias = _case(mx, (2, 32, 4, 5, 6), 64, 3, seed=13)
    weights = {
        "norm.weight": create(rng.normal(size=(32,)).astype(np.float16)),
        "norm.bias": create(rng.normal(size=(32,)).astype(np.float16)),
        "conv.weight": weight,
        "conv.bias": bias,
    }
    shift = create(rng.normal(size=(2, 64)).astype(np.float16))
    residual = create(rng.normal(size=(2, 64, 4, 5, 6)).astype(np.float16))
    native = SourceLayers(weights, mx, source_arithmetic=False)
    actual = native.norm_silu_conv(
        x, "norm", "conv", groups=8, eps=1e-5, shift=shift, residual=residual
    )
    normalized = native.norm_silu(x, "norm", groups=8, eps=1e-5)
    mx.eval(actual, normalized)
    _, expected, magnitude = _reference(mx, normalized, weight, bias, padding=1)
    expected = expected + _host(mx, shift)[:, :, None, None, None] + _host(mx, residual)
    error = np.abs(_host(mx, actual) - expected)
    if native.nax_weights:
        # One rounding of the sum; the fused input may round differently by
        # an FP16 ulp from the separately normalized tensor.
        bound = _half_spacing(expected) + (_ACCUMULATION_EPS + _OPERAND_ROUNDING) * magnitude
    else:
        # Rounded after the convolution, the shift and the residual.
        bound = 3 * _half_spacing(expected) + _ACCUMULATION_EPS * magnitude
    assert np.all(error <= bound)


def test_native_fp16_dense_rounds_once(mx: MlxRuntime) -> None:
    """Verify native FP16 dense layers round after accumulation."""
    rng = np.random.default_rng(17)
    create = mx.array
    x = rng.normal(size=(2, 33, 48)).astype(np.float16)
    weight = (rng.normal(size=(40, 48)) / 7).astype(np.float16)
    bias = rng.normal(size=(40,)).astype(np.float16)
    weights = {"fc.weight": create(weight), "fc.bias": create(bias)}
    actual = SourceLayers(weights, mx, source_arithmetic=False).dense(create(x), "fc")
    mx.eval(actual)
    assert actual.dtype == mx.float16
    terms = x.astype(np.float64) @ weight.astype(np.float64).T
    expected = terms + bias.astype(np.float64)
    magnitude = np.abs(x.astype(np.float64)) @ np.abs(weight.astype(np.float64)).T + np.abs(
        bias.astype(np.float64)
    )
    error = np.abs(_host(mx, actual) - expected)
    assert np.all(error <= _half_spacing(expected) + _ACCUMULATION_EPS * magnitude)


@pytest.mark.parametrize("with_bias", [True, False])
def test_pointwise_fp16_convolution_rounds_product_then_bias(
    mx: MlxRuntime, with_bias: bool
) -> None:
    """Verify pointwise half convolution rounding around bias addition."""
    x, weight, bias = _case(mx, (2, 48, 3, 5, 7), 40, 1, seed=11)
    weights = {"proj.weight": weight} | ({"proj.bias": bias} if with_bias else {})
    actual = SourceLayers(weights, mx, source_arithmetic=False).conv(x, "proj", padding=0)
    mx.eval(actual)
    assert tuple(actual.shape) == (2, 40, 3, 5, 7)
    assert actual.dtype == mx.float16
    products, expected, magnitude = _reference(
        mx, x, weight, bias if with_bias else None, padding=0
    )
    # The FP16 product is rounded, then the bias sum is rounded again.
    bound = _half_spacing(products) + _ACCUMULATION_EPS * magnitude
    if with_bias:
        bound = bound + _half_spacing(expected)
    assert np.all(np.abs(_host(mx, actual) - expected) <= bound)


def _attention_reference(
    q: NumericArray, k: NumericArray, v: NumericArray, heads: int
) -> NumericArray:
    """Compute a float64 attention reference."""
    result = np.zeros_like(q)
    for b in range(q.shape[0]):
        for h in range(heads):
            columns = slice(32 * h, 32 * h + 32)
            scores = q[b, :, columns] @ k[b, :, columns].T / np.sqrt(32)
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            result[b, :, columns] = weights @ v[b, :, columns]
    return result


@pytest.mark.parametrize(
    ("kernel", "batch", "length", "keys", "heads"),
    [
        (kernel, *shape)
        for kernel in ("nax", "simd")
        for shape in ((1, 96, 64, 2), (2, 32, 160, 1), (1, 1056, 96, 2))
    ]
    + [
        ("nax-half", 2, 32, 32, 1),
        ("nax-half", 1, 96, 96, 2),
        ("nax-half-ties", 1, 96, 96, 2),
        ("nax-half", 1, 1056, 1056, 2),  # Partial final 64-query threadgroup.
        *(("nax-half", 1, 512, 512, heads) for heads in (4, 8, 16)),
    ],
)
def test_flash_attention_matches_float64_softmax(
    mx: MlxRuntime,
    monkeypatch: pytest.MonkeyPatch,
    kernel: str,
    batch: int,
    length: int,
    keys: int,
    heads: int,
) -> None:
    """Compare flash attention with float64 softmax reference values."""
    if kernel.startswith("nax"):
        _skip_without_nax(mx)
    else:
        monkeypatch.setenv(_CORE_DISABLE_ENV, "0")
    rng = np.random.default_rng(length + keys)
    create = mx.array
    # Scaled inputs give peaked softmax rows, exercising the running maximum.
    q, k, v = (
        rng.normal(size=(batch, size, heads * 32)) * scale
        for size, scale in ((length, 2.0), (keys, 2.0), (keys, 1.0))
    )
    is_half = kernel.startswith("nax-half")
    if kernel == "nax-half-ties":
        # Equal logits across key tiles must retain the complete softmax sum.
        q = np.zeros_like(q)
    if is_half:
        # The oracle uses the exact half inputs, isolating kernel arithmetic
        # from the input conversion. The FP32 contract below stays unchanged.
        q, k, v = (value.astype(np.float16).astype(np.float64) for value in (q, k, v))
    arrays = [create(value.astype(np.float16 if is_half else np.float32)) for value in (q, k, v)]
    assert flash_eligible(arrays[0], arrays[1], heads, mx)
    actual = flash_attention(*arrays, heads=heads, scale=32**-0.5, mx=mx)
    mx.eval(actual)
    expected = _attention_reference(q, k, v, heads)
    assert actual.dtype == arrays[0].dtype
    assert np.all(np.isfinite(_host(mx, actual)))
    # The existing FP16 model-equivalence bound includes probability and
    # output rounding. FP32 retains its tighter independent-reference bound.
    np.testing.assert_allclose(
        _host(mx, actual), expected, rtol=2e-3 if is_half else 0, atol=2e-3 if is_half else 2e-5
    )
