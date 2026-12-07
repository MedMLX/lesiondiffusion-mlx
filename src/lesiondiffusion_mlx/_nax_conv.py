"""Thin delegation to ``medmlx_core.nax_conv`` for M5 neural-accelerator 3x3x3 convolutions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from medmlx_core.nax_conv import (
    NAX_MMA_HEADER as NAX_MMA_HEADER,
)
from medmlx_core.nax_conv import (
    nax_available as _nax_available,
)
from medmlx_core.nax_conv import (
    nax_conv3d as _nax_conv3d,
)
from medmlx_core.nax_conv import (
    nax_eligible as _nax_eligible,
)
from medmlx_core.nax_conv import (
    pack_upsample_weight as _pack_upsample_weight,
)
from medmlx_core.nax_conv import (
    pack_weight as _pack_weight,
)

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array

# Set to "0" to force MLX's own conv3d and the SIMD FP32 attention kernel, e.g.
# to compare against the NAX kernels.
DISABLE_ENV: Final = "LESIONDIFFUSION_NAX_CONV"


def nax_available(mx: MlxRuntime) -> bool:
    """Return whether this process should use the NAX convolution."""
    return _nax_available(mx, disable_env=DISABLE_ENV)


def nax_eligible(weight: Array) -> bool:
    """Whether a Torch-layout ``(O, C, KD, KH, KW)`` FP16 or FP32 weight fits the kernel."""
    return _nax_eligible(weight, layout="ncdhw")


def pack_weight(weight: Array, mx: MlxRuntime) -> Array:
    """Reorder a Torch ``(O, C, 3, 3, 3)`` weight to contiguous ``(27 * C', O')`` taps."""
    return _pack_weight(weight, mx, layout="ncdhw")


def pack_upsample_weight(weight: Array, mx: MlxRuntime) -> Array:
    """Fold a Torch ``(O, C, 3, 3, 3)`` weight into eight 2x2x2 parity filters."""
    return _pack_upsample_weight(weight, mx, layout="ncdhw")


def nax_conv3d(
    x: Array,
    packed: Array,
    bias: Array,
    *,
    affine: Array | None = None,
    silu: bool = False,
    stride: int = 1,
    upsample: bool = False,
    output_scale: float = 1.0,
    residual: Array | None = None,
    mx: MlxRuntime,
) -> Array:
    """Padding-1 3x3x3 convolution of NCDHW ``x``, delegating to ``medmlx_core.nax_conv``."""
    return _nax_conv3d(
        x,
        packed,
        bias,
        layout="ncdhw",
        affine=affine,
        silu=silu,
        stride=stride,
        upsample=upsample,
        output_scale=output_scale,
        residual=residual,
        mx=mx,
    )
