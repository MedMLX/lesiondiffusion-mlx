"""Native Metal networks for LesionDiffusion source 880736e2.

Weights retain their source names/layouts. Shared MedMLX array primitives own
the NCDHW to MLX convolution boundary; the architecture here is the upstream
3-D LDM architecture, including its distinct normalization and attention rules.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, Final, Protocol, Self, TypeGuard, cast
from weakref import proxy

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array

from medmlx_core.flash_attention import flash_attention, flash_eligible
from medmlx_core.group_norm import (
    native_group_norm,
    native_group_norm_eligible,
)
from medmlx_core.nax_conv import (
    nax_available as _core_nax_available,
)
from medmlx_core.nax_conv import (
    nax_conv3d,
    nax_eligible,
    nax_group_norm_conv3d,
    nax_single_slab,
    pack_upsample_weight,
    pack_weight,
)
from medmlx_core.ops import (
    conv3d_ncdhw,
    group_norm_ncdhw,
    linear,
    silu,
)
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible

from lesiondiffusion_mlx._source_half import conv3d_half, group_norm_half
from lesiondiffusion_mlx._spatial import resize_nearest

NAX_DISABLE_ENV: Final = "LESIONDIFFUSION_NAX_CONV"


def nax_available(mx: MlxRuntime) -> bool:
    """Return whether this process should use the NAX Metal kernels."""
    return _core_nax_available(mx, disable_env=NAX_DISABLE_ENV)


@dataclass(frozen=True)
class UnetConfig:
    """Architecture of one upstream 3-D UNet (LMNet or LINet).

    Attributes:
        model_channels: Base channel width; also sets the sinusoidal time-embedding size.
        num_res_blocks: Residual blocks per resolution level.
        attention_resolutions: Downsampling factors (1, 2, 4, ...) at which residual
            blocks are followed by a spatial transformer. The middle block always has one.
        channel_mult: Per-level multipliers of ``model_channels``; each level after
            the first halves the spatial size.
        num_head_channels: Channels per attention head.
        skip_context: Drop the text context, so cross-attention layers attend to
            their own input (upstream's ``skip_context``).
    """

    model_channels: int
    num_res_blocks: int
    attention_resolutions: tuple[int, ...]
    channel_mult: tuple[int, ...] = (1, 2, 4)
    num_head_channels: int = 32
    skip_context: bool = False


LMNET_CONFIG = UnetConfig(16, 1, (4,))
# skip_context=True follows the pinned inference YAML; the runner overrides it per
# inference mode (context is enabled only in "conditioned" mode).
LINET_CONFIG = UnetConfig(128, 2, (4, 8), skip_context=True)

# Largest explicit-attention similarity tensor built at once. Source-mode LMNet's
# 23,104-token FP32 self-attention would otherwise hold several 4.3 GB tensors,
# which set the source-mode peak; LINet's 512 MiB FP16 similarity stays whole.
_SIMILARITY_CHUNK_BYTES = 1 << 30
# MLX 0.33 multiplies up to 15 rows as matrix-vector passes and up to 32 with other
# tiles; both can round differently from the whole product.
_MIN_CHUNK_ROWS = 33

# Convolutions applied only to a nearest 2x upsampling: the UNet decoder's
# ``Upsample.conv`` and the VQ decoder's ``upsample.conv``.
_UPSAMPLE_CONV = re.compile(r"(?:^output_blocks\.\d+\.\d+|\.upsample)\.conv$")


class SourceLayers:
    """Source-keyed native MLX layers without a host execution path.

    ``weights`` maps upstream state-dict names (such as ``input_blocks.1.0.in_layers.2.weight``)
    to MLX arrays in upstream's NCDHW layout. With ``source_arithmetic=True``, float16
    convolutions use the Torch-CPU-ordered Metal kernel (``conv3d_half``); otherwise
    they use the shared MedMLX convolution.

    ``native_kernels`` (default: ``not source_arithmetic``) selects conditioned
    mode's faster kernels, which keep FP32 accumulation but not source operation
    order: NAX 3x3x3 convolution on M5-class GPUs (FP16, or near-FP32 exact mode
    for FP32 weights), pointwise convolution as a matmul, and single-pass group
    normalization with fused SiLU. Without it, float16 group normalization uses
    the source-ordered kernel.

    ``prepack=False`` defers native convolution packing to the first call. VQ uses
    this for its separate encoder/decoder bundles; compiled denoisers keep eager
    packing so their traces do not contain weight reorders or evaluation.
    """

    def __init__(
        self,
        weights: Mapping[str, Array],
        mx: MlxRuntime,
        *,
        source_arithmetic: bool = True,
        native_kernels: bool | None = None,
        prepack: bool = True,
    ):
        """Initialize source-keyed weights and the selected native arithmetic."""
        self.weights = weights
        self.mx = mx
        self.source_arithmetic = source_arithmetic
        self.native_kernels = not source_arithmetic if native_kernels is None else native_kernels
        # Native 3x3x3 weights, prepacked for the NAX kernel. Packing here
        # keeps the reorder out of compiled denoisers, which would otherwise
        # repeat it on every call. Costs one copy of those weights (two FP16
        # planes for FP32). Convolutions that only ever follow a nearest 2x
        # upsampling get the folded ``(8, 8 * C, O)`` parity form instead; see
        # ``upsample_conv``. Source arithmetic governs only FP16 operations, so
        # FP32 weights are packed whenever native kernels are on.
        self.nax_weights: dict[str, Array] = {}
        if prepack and self.native_kernels and nax_available(mx):
            packed_dtypes = (mx.float32,) if source_arithmetic else (mx.float16, mx.float32)
            for name, weight in weights.items():
                if (
                    name.endswith(".weight")
                    and weight.dtype in packed_dtypes
                    and nax_eligible(weight, layout="ncdhw")
                ):
                    key = name.removesuffix(".weight")
                    pack = pack_upsample_weight if _UPSAMPLE_CONV.search(key) else pack_weight
                    self.nax_weights[key] = pack(weight, mx, layout="ncdhw")
            mx.eval(*self.nax_weights.values())

    def _packed_weight(self, key: str) -> Array | None:
        """Pack a called layer once; VQ stages defer packing until their first use."""
        packed = self.nax_weights.get(key)
        if packed is not None:
            return packed
        weight = self.weights[key + ".weight"]
        dtypes = (self.mx.float32,) if self.source_arithmetic else (
            self.mx.float16, self.mx.float32
        )
        if not (
            self.native_kernels and weight.dtype in dtypes
            and nax_eligible(weight, layout="ncdhw") and nax_available(self.mx)
        ):
            return None
        pack = pack_upsample_weight if _UPSAMPLE_CONV.search(key) else pack_weight
        packed = pack(weight, self.mx, layout="ncdhw")
        self.mx.eval(packed)
        self.nax_weights[key] = packed
        return packed

    def _conv_op(
        self, x: Array, key: str, *, padding: int = 1, stride: int = 1, packed: Array | None = None
    ) -> Array:
        """Graph-pure convolution step (no eager evaluation or weight packing)."""
        mx = self.mx
        weight, bias = self.weights[key + ".weight"], self.weights.get(key + ".bias")
        if x.dtype == mx.float16 and self.source_arithmetic:
            return conv3d_half(x, weight, bias, padding=padding, stride=stride, mx=mx)
        if (
            packed is not None
            and packed.ndim == 2
            and x.dtype == weight.dtype
            and padding == 1
            and stride in (1, 2)
        ):
            if bias is None:
                bias = mx.zeros((int(weight.shape[0]),), dtype=x.dtype)
            return nax_conv3d(x, packed, bias, layout="ncdhw", stride=stride, mx=mx)
        if self.native_kernels and weight.shape[2:] == (1, 1, 1) and padding == 0 and stride == 1:
            batch, channels = int(x.shape[0]), int(x.shape[1])
            output = mx.reshape(weight, tuple(weight.shape[:2])) @ mx.reshape(
                x, (batch, channels, -1)
            )
            if bias is not None:
                output = output + bias[:, None]
            return mx.reshape(output, (batch, int(weight.shape[0]), *x.shape[2:]))
        if (
            not self.source_arithmetic
            and small_channel_conv3d_eligible(
                x, weight, layout="ncdhw", padding=padding, stride=stride
            )
        ):
            return small_channel_conv3d(x, weight, bias, layout="ncdhw", mx=mx)
        return conv3d_ncdhw(
            x,
            weight,
            bias,
            padding=padding,
            stride=stride,
            mx=mx,
        )

    def conv(self, x: Array, key: str, *, padding: int = 1, stride: int = 1) -> Array:
        """Apply a source-keyed 3-D convolution to channels-first ``(B, C, D, H, W)``.

        ``padding`` and ``stride`` apply equally to each spatial axis; bias is
        optional. The class-level arithmetic selection controls the FP16 path.
        Native padding-1 3x3x3 convolutions (stride 1 or 2) with a prepacked
        weight of the input's dtype use the NAX kernel, which adds bias before
        its single FP16 rounding, or in exact FP32 mode before its FP32 store.
        """
        return self._conv_op(
            x, key, padding=padding, stride=stride, packed=self._packed_weight(key)
        )

    def dense(self, x: Array, key: str) -> Array:
        """Apply the source-keyed linear layer on the last axis, returning ``x``'s dtype.

        FP16 inputs and weights are promoted to FP32 for the affine and rounded
        once back to FP16, including the optional bias. Native kernels instead
        run an FP16 GEMM, which accumulates and adds the bias in FP32 before the
        same single rounding, without the FP32 matmul.
        """
        mx = self.mx
        weight, bias = self.weights[key + ".weight"], self.weights.get(key + ".bias")
        if self.native_kernels and x.dtype == mx.float16 and weight.dtype == mx.float16:
            if bias is None:
                return x @ mx.transpose(weight)
            return mx.addmm(bias, x, mx.transpose(weight))
        dtype = x.dtype
        x, weight, bias = self._affine_inputs(x, key)
        return linear(x, weight, bias, self.mx).astype(dtype)

    def _affine_inputs(self, x: Array, key: str) -> tuple[Array, Array, Array | None]:
        """Promote half inputs and weights for source-compatible affine accumulation."""
        weight = self.weights[key + ".weight"]
        bias = self.weights.get(key + ".bias")
        if x.dtype == self.mx.float16:
            # Torch's CPU half kernels add bias to the FP32 accumulator before
            # rounding once. A half convolution/matmul followed by bias rounds twice.
            x, weight = x.astype(self.mx.float32), weight.astype(self.mx.float32)
            if bias is not None:
                bias = bias.astype(self.mx.float32)
        return x, weight, bias

    def _norm_op(self, x: Array, key: str, *, groups: int, eps: float) -> Array:
        """Graph-pure group normalization (no eager evaluation)."""
        if self.native_kernels and native_group_norm_eligible(x, groups):
            return self._native_norm(x, key, groups=groups, eps=eps, silu=False)
        if x.dtype == self.mx.float16:
            return group_norm_half(
                x,
                self.weights[key + ".weight"],
                self.weights[key + ".bias"],
                groups=groups,
                eps=eps,
                mx=self.mx,
            )
        # Torch GroupNorm accumulates statistics and applies its affine in
        # float32 before rounding the result back to the input precision.
        return group_norm_ncdhw(
            x.astype(self.mx.float32),
            self.weights[key + ".weight"].astype(self.mx.float32),
            self.weights[key + ".bias"].astype(self.mx.float32),
            num_groups=groups,
            eps=eps,
            mx=self.mx,
        ).astype(x.dtype)

    def norm(self, x: Array, key: str, *, groups: int, eps: float) -> Array:
        """Apply affine group normalization to NCDHW input, returning its dtype.

        ``groups`` must divide the channel count; ``eps`` is the variance epsilon.
        Both scale and bias must be present under ``key``.
        """
        return self._norm_op(x, key, groups=groups, eps=eps)

    def _norm_silu_op(self, x: Array, key: str, *, groups: int, eps: float) -> Array:
        """Graph-pure normalized activation using ``_silu_op``."""
        if self.native_kernels and native_group_norm_eligible(x, groups):
            return self._native_norm(x, key, groups=groups, eps=eps, silu=True)
        return self._silu_op(self._norm_op(x, key, groups=groups, eps=eps))

    def norm_silu(self, x: Array, key: str, *, groups: int, eps: float) -> Array:
        """Group-normalize, then apply this class's SiLU; native kernels fuse both.

        The fused form applies SiLU to the FP32 normalized value and rounds once,
        instead of rounding the normalized value and then the activation.
        """
        if self.native_kernels and native_group_norm_eligible(x, groups):
            return self._native_norm(x, key, groups=groups, eps=eps, silu=True)
        return self.silu(self.norm(x, key, groups=groups, eps=eps))

    def _upsample_conv_op(self, x: Array, key: str, *, packed: Array | None) -> Array:
        """Graph-pure nearest 2x upsampling plus padding-1 conv."""
        mx = self.mx
        weight = self.weights[key + ".weight"]
        if packed is None or packed.ndim != 3 or x.dtype != weight.dtype:
            return self._conv_op(
                self.resize_nearest(x, tuple(2 * int(s) for s in x.shape[2:])),
                key,
                packed=packed,
            )
        bias = self.weights.get(key + ".bias")
        if bias is None:
            bias = mx.zeros((int(weight.shape[0]),), dtype=x.dtype)
        return nax_conv3d(x, packed, bias, layout="ncdhw", upsample=True, mx=mx)

    def upsample_conv(self, x: Array, key: str) -> Array:
        """Nearest 2x upsampling of NCDHW ``x``, then the padding-1 conv ``key``.

        With a folded NAX weight the upsampled tensor is never formed: each
        output parity is a 2x2x2 convolution of ``x`` (8/27 of the products).
        Folded FP16 weights round each merged tap sum once; FP32 weights keep
        the FP32 sums.
        """
        return self._upsample_conv_op(x, key, packed=self._packed_weight(key))

    def _fuses_norm_conv(
        self, packed: Array | None, x: Array, conv_key: str, *, groups: int
    ) -> TypeGuard[Array]:
        """Whether ``_norm_silu_conv_op`` runs as one NAX GroupNorm-convolution kernel."""
        return (
            packed is not None
            and packed.ndim == 2
            and x.dtype == self.weights[conv_key + ".weight"].dtype
            and self.native_kernels
            and native_group_norm_eligible(x, groups)
        )

    def _norm_silu_conv_op(
        self,
        x: Array,
        norm_key: str,
        conv_key: str,
        *,
        groups: int,
        eps: float,
        packed: Array | None,
        shift: Array | None = None,
        residual: Array | None = None,
    ) -> Array:
        """Graph-pure ``residual + (conv(norm_silu(x)) + shift)`` without eager eval."""
        mx = self.mx
        if not self._fuses_norm_conv(packed, x, conv_key, groups=groups):
            y = self._conv_op(
                self._norm_silu_op(x, norm_key, groups=groups, eps=eps), conv_key, packed=packed
            )
            if shift is not None:
                y = y + shift[:, :, None, None, None]
            return y if residual is None else residual + y
        out_channels = int(self.weights[conv_key + ".weight"].shape[0])
        bias = self.weights.get(conv_key + ".bias")
        if bias is None:
            bias = mx.zeros((out_channels,), dtype=x.dtype)
        if shift is not None:
            bias = bias.astype(mx.float32) + shift.astype(mx.float32)
        return nax_group_norm_conv3d(
            x,
            self.weights[norm_key + ".weight"],
            self.weights[norm_key + ".bias"],
            packed,
            bias,
            groups=groups,
            eps=eps,
            layout="ncdhw",
            activation="silu",
            residual=residual,
            mx=mx,
        )

    def norm_silu_conv(
        self,
        x: Array,
        norm_key: str,
        conv_key: str,
        *,
        groups: int,
        eps: float,
        shift: Array | None = None,
        residual: Array | None = None,
    ) -> Array:
        """``residual + (conv(norm_silu(x)) + shift)`` with a padding-1 convolution."""
        return self._norm_silu_conv_op(
            x,
            norm_key,
            conv_key,
            groups=groups,
            eps=eps,
            packed=self._packed_weight(conv_key),
            shift=shift,
            residual=residual,
        )

    def _silu_op(self, x: Array) -> Array:
        """Graph-pure SiLU in the input dtype."""
        return silu(x, self.mx)

    def silu(self, x: Array) -> Array:
        """SiLU in the input dtype; the UNet overrides this with one FP32 rounding."""
        return self._silu_op(x)

    def _native_norm(self, x: Array, key: str, *, groups: int, eps: float, silu: bool) -> Array:
        """Apply the native group-normalization kernel with optional SiLU."""
        return native_group_norm(
            x,
            self.weights[key + ".weight"],
            self.weights[key + ".bias"],
            groups=groups,
            eps=eps,
            silu=silu,
            mx=self.mx,
        )

    def layer_norm(self, x: Array, key: str, *, eps: float = 1e-5) -> Array:
        """Apply source-keyed affine layer normalization over the final axis."""
        return self.mx.fast.layer_norm(
            x,
            self.weights[key + ".weight"],
            self.weights[key + ".bias"],
            eps,
        )

    def gelu(self, x: Array) -> Array:
        """Evaluate the erf GELU in FP32 and return the input dtype."""
        # Source nn.GELU uses the exact erf formula, not tanh approximation.
        dtype = x.dtype
        x = x.astype(self.mx.float32)
        return (x * (1 + self.mx.erf(x / math.sqrt(2))) * 0.5).astype(dtype)

    def resize_nearest(self, x: Array, shape: tuple[int, ...]) -> Array:
        """Nearest-neighbor resize of ``(B, C, D, H, W)`` to spatial ``shape`` (D, H, W).

        Output index ``i`` reads input index ``floor(i * in_size / out_size)``.
        """
        return resize_nearest(x, shape, mx=self.mx)


class LdmUnet(SourceLayers):
    """LMNet/LINet: upstream's 3-D OpenAI-style UNet with spatial transformers.

    ``fused_attention=True`` replaces explicit softmax attention with Metal's fused
    kernel (used for both denoisers in "conditioned" mode); source mode keeps the
    explicit form to stay on upstream's arithmetic.
    """

    def __init__(
        self,
        weights: Mapping[str, Array],
        mx: MlxRuntime,
        config: UnetConfig,
        *,
        source_arithmetic: bool = True,
        fused_attention: bool = False,
        native_kernels: bool | None = None,
    ):
        """Initialize the source UNet and its attention and arithmetic policies."""
        super().__init__(
            weights, mx, source_arithmetic=source_arithmetic, native_kernels=native_kernels
        )
        self.config = config
        self.fused_attention = fused_attention

    def _silu_op(self, x: Array) -> Array:
        # Source nn.SiLU rounds once after the activation. VQ's separate
        # sigmoid/product deliberately retains its two half rounding steps.
        """Apply SiLU with FP32 intermediate rounding and restore the input dtype."""
        return silu(x.astype(self.mx.float32), self.mx).astype(x.dtype)

    def softmax(self, x: Array) -> Array:
        # Torch softmax accumulates in float32, then returns the input dtype.
        """Apply source-compatible precise softmax on the final axis."""
        return self.mx.softmax(x, axis=-1, precise=True)

    def residual(self, x: Array, emb: Array, key: str) -> Array:
        """Apply a time-conditioned NCDHW residual block.

        The projected embedding is broadcast over the spatial axes; an optional
        learned skip projection handles channel changes.
        """
        channels = x.shape[1]
        groups = 32 if channels % 32 == 0 else channels
        h = self.norm_silu_conv(
            x,
            key + ".in_layers.0",
            key + ".in_layers.2",
            groups=groups,
            eps=1e-5,
            shift=self.dense(self.silu(emb), key + ".emb_layers.1"),
        )
        groups = 32 if h.shape[1] % 32 == 0 else h.shape[1]
        if key + ".skip_connection.weight" in self.weights:
            x = self.conv(x, key + ".skip_connection", padding=0)
        return self.norm_silu_conv(
            h, key + ".out_layers.0", key + ".out_layers.3", groups=groups, eps=1e-5, residual=x
        )

    def attention(
        self,
        x: Array,
        context: Array | None,
        key: str,
        heads: int,
        *,
        projected_kv: tuple[Array, Array] | None = None,
    ) -> Array:
        """Attend from ``x`` to ``context`` sequences, or to ``x`` when context is absent.

        Both inputs use ``(B, sequence, features)``; the projected feature size
        must divide evenly across ``heads``. The result has the shape of ``x``.
        """
        mx = self.mx
        context = x if context is None else context
        q = self.dense(x, key + ".to_q")
        k, v = (
            (self.dense(context, key + ".to_k"), self.dense(context, key + ".to_v"))
            if projected_kv is None
            else projected_kv
        )
        depth = q.shape[-1] // heads
        if (
            self.fused_attention
            and depth == 32
            and flash_eligible(q, k, heads, mx, disable_env=NAX_DISABLE_ENV)
        ):
            # Unpadded 32-wide heads in the projection layout; FP16 uses native NAX.
            result = flash_attention(
                q, k, v, heads=heads, scale=depth**-0.5, disable_env=NAX_DISABLE_ENV, mx=mx
            )
            return self.dense(result, key + ".to_out.0")

        def split(tensor: Array) -> Array:
            """Split projected tokens into attention heads."""
            return mx.transpose(
                mx.reshape(tensor, (tensor.shape[0], tensor.shape[1], heads, depth)), (0, 2, 1, 3)
            )

        if self.fused_attention:
            q, k, v = split(q), split(k), split(v)
            # Metal's fused full-attention kernel starts at 64-wide heads.
            # Zero padding retains the 32-wide model's original dot products
            # and scale; discard the padded value channels after attention.
            if depth < 64:
                padding = [(0, 0), (0, 0), (0, 0), (0, 64 - depth)]
                q, k, v = (mx.pad(tensor, padding) for tensor in (q, k, v))
            result = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=depth**-0.5, force_fused=True
            )[..., :depth]
        else:
            # Source half attention rounds similarity and probability tensors;
            # LINet retains those boundaries rather than using fused SDPA.
            result = self._explicit_attention(split(q), split(k), split(v), depth**-0.5)
        result = mx.reshape(mx.transpose(result, (0, 2, 1, 3)), x.shape)
        return self.dense(result, key + ".to_out.0")

    def _explicit_attention(self, q: Array, k: Array, v: Array, scale: float) -> Array:
        """Return ``softmax(q @ k^T * scale) @ v`` for ``(B, heads, tokens, depth)`` inputs.

        A similarity tensor above ``_SIMILARITY_CHUNK_BYTES`` is built in balanced
        query-row chunks, each evaluated before the next, so this path must not be
        traced by ``mx.compile`` at that size (the runner compiles only fused-attention
        denoisers). Rows are independent in both products and the row softmax. For a
        batched product (batch x heads > 1), MLX's GEMM never chooses split-K. Chunks of
        at least ``_MIN_CHUNK_ROWS`` rows also avoid its GEMV paths and short-product
        tiles, so each element keeps its reduction order: the chunked output is bitwise
        identical to the whole product.
        """
        mx = self.mx
        k = mx.swapaxes(k, -1, -2)
        batch, heads, queries = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        row_bytes = batch * heads * int(k.shape[-1]) * q.dtype.size
        chunks = min(-(-queries * row_bytes // _SIMILARITY_CHUNK_BYTES), queries // _MIN_CHUNK_ROWS)
        if chunks <= 1 or batch * heads == 1:
            return self.softmax((q @ k) * scale) @ v
        # Balanced bounds give every chunk at least _MIN_CHUNK_ROWS rows.
        bounds = [index * queries // chunks for index in range(chunks + 1)]
        pieces: list[Array] = []
        for start, stop in pairwise(bounds):
            piece = self.softmax((q[:, :, start:stop] @ k) * scale) @ v
            mx.eval(piece)
            pieces.append(piece)
        return mx.concatenate(pieces, axis=2)

    def transformer(
        self,
        x: Array,
        context: Array | None,
        key: str,
        *,
        projected_kv: Mapping[str, tuple[Array, Array]] | None = None,
    ) -> Array:
        """Apply self-attention, optional context attention and a feed-forward block.

        ``x`` is NCDHW; spatial voxels are flattened into the attention sequence
        and restored to the original shape before the residual addition.
        """
        residual = x
        x = self.conv(self.norm(x, key + ".norm", groups=32, eps=1e-6), key + ".proj_in", padding=0)
        shape = x.shape
        x = self.mx.reshape(self.mx.transpose(x, (0, 2, 3, 4, 1)), (shape[0], -1, shape[1]))
        heads = shape[1] // self.config.num_head_channels
        block = key + ".transformer_blocks.0"
        x = x + self.attention(self.layer_norm(x, block + ".norm1"), None, block + ".attn1", heads)
        x = x + self.attention(
            self.layer_norm(x, block + ".norm2"),
            context,
            block + ".attn2",
            heads,
            projected_kv=None if projected_kv is None else projected_kv.get(block + ".attn2"),
        )
        ff = self.gelu(self.dense(self.layer_norm(x, block + ".norm3"), block + ".ff.net.0.0"))
        x = x + self.dense(ff, block + ".ff.net.2")
        x = self.mx.transpose(self.mx.reshape(x, (shape[0], *shape[2:], shape[1])), (0, 4, 1, 2, 3))
        return residual + self.conv(x, key + ".proj_out", padding=0)

    def __call__(self, x: Array, timesteps: Array, context: Array | None) -> Array:
        """Predict noise for one denoising step.

        Args:
            x: Network input ``(B, C_in, D, H, W)``, channels first. Spatial sizes
                must be divisible by ``2 ** (levels - 1)`` (4 for the shipped configs).
            timesteps: Integer diffusion timesteps, shape ``(B,)``.
            context: Text embeddings ``(B, N, D_ctx)``, or ``None``. Ignored when the
                config sets ``skip_context``.

        Returns:
            Prediction ``(B, C_out, D, H, W)``, computed in the weights' dtype
            (float32 for LMNet, float16 for LINet in the runner).
        """
        return self._forward(x, timesteps, context)

    def prepare_denoiser(self, context: Array | None) -> Callable[[Array, Array], Array]:
        """Bind a fixed context and materialize its cross-attention projections once.

        The returned callable accepts the evolving image and timestep. Its cache
        belongs to this binding, so a subsequent request or different context
        cannot reuse it accidentally. Weights and their dtype must remain fixed
        for the binding's lifetime. Self-attention is always recomputed.
        """
        mx = self.mx
        projected: Array | None = None
        cache: dict[str, tuple[Array, Array]] = {}
        if context is not None and not self.config.skip_context:
            dtype = self.weights["time_embed.0.weight"].dtype
            projected = self.dense(context.astype(dtype), "context_linear_projection")
            for name in self.weights:
                if name.endswith(".attn2.to_k.weight"):
                    key = name.removesuffix(".to_k.weight")
                    cache[key] = (
                        self.dense(projected, key + ".to_k"),
                        self.dense(projected, key + ".to_v"),
                    )
            mx.eval(projected, *(value for pair in cache.values() for value in pair))

        def denoise(x: Array, timesteps: Array) -> Array:
            """Predict noise with this binding's evaluated conditioning tensors."""
            return self._forward(x, timesteps, projected, projected_kv=cache)

        return denoise

    def _forward(
        self,
        x: Array,
        timesteps: Array,
        context: Array | None,
        *,
        projected_kv: Mapping[str, tuple[Array, Array]] | None = None,
    ) -> Array:
        """Run the UNet with raw context, or already projected context and K/V."""
        mx, cfg = self.mx, self.config
        half = cfg.model_channels // 2
        frequency = mx.exp(-math.log(10000) * mx.arange(half, dtype=mx.float32) / half)
        phase = timesteps[:, None].astype(mx.float32) * frequency[None]
        emb = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=1)
        dtype = self.weights["time_embed.0.weight"].dtype
        emb = self.dense(self.silu(self.dense(emb.astype(dtype), "time_embed.0")), "time_embed.2")
        if context is not None and projected_kv is None:
            context = (
                None
                if cfg.skip_context
                else self.dense(context.astype(dtype), "context_linear_projection")
            )
        x = self.conv(x.astype(dtype), "input_blocks.0.0")
        skips = [x]
        block_index, resolution = 1, 1
        for level in range(len(cfg.channel_mult)):
            for _ in range(cfg.num_res_blocks):
                key = f"input_blocks.{block_index}"
                x = self.residual(x, emb, key + ".0")
                if resolution in cfg.attention_resolutions:
                    x = self.transformer(x, context, key + ".1", projected_kv=projected_kv)
                skips.append(x)
                block_index += 1
            if level < len(cfg.channel_mult) - 1:
                x = self.conv(x, f"input_blocks.{block_index}.0.op", stride=2)
                skips.append(x)
                block_index += 1
                resolution *= 2
        x = self.residual(x, emb, "middle_block.0")
        x = self.transformer(x, context, "middle_block.1", projected_kv=projected_kv)
        x = self.residual(x, emb, "middle_block.2")
        block_index = 0
        for level in reversed(range(len(cfg.channel_mult))):
            for block in range(cfg.num_res_blocks + 1):
                key = f"output_blocks.{block_index}"
                x = self.residual(mx.concatenate([x, skips.pop()], axis=1), emb, key + ".0")
                has_attention = resolution in cfg.attention_resolutions
                if has_attention:
                    x = self.transformer(x, context, key + ".1", projected_kv=projected_kv)
                if level and block == cfg.num_res_blocks:
                    x = self.upsample_conv(x, key + f".{2 if has_attention else 1}.conv")
                    resolution //= 2
                block_index += 1
        return self.norm_silu_conv(
            x, "out.0", "out.2", groups=32 if x.shape[1] % 32 == 0 else x.shape[1], eps=1e-5
        )


class _VqLayers[T](Protocol):
    """VQ stages over native tensors or file-backed activations."""

    def conv(self, x: T, key: str, *, padding: int = 1) -> T: ...
    def residual(self, x: T, key: str) -> T: ...
    def downsample(self, x: T, key: str) -> T: ...
    def upsample_conv(self, x: T, key: str) -> T: ...
    def norm_silu_conv(
        self, x: T, norm_key: str, conv_key: str, *, groups: int, eps: float
    ) -> T: ...


def vq_encode_layers[T](layers: _VqLayers[T], x: T) -> T:
    """Apply the pinned encoder topology to a normalized CT activation."""
    x = layers.conv(x, "encoder.conv_in")
    for level in range(3):
        x = layers.residual(x, f"encoder.down.{level}.block.0")
        if level == 0:
            x = layers.downsample(x, "encoder.down.0.downsample.conv")
    x = layers.residual(x, "encoder.mid.block_1")
    x = layers.residual(x, "encoder.mid.block_2")
    x = layers.norm_silu_conv(x, "encoder.norm_out", "encoder.conv_out", groups=16, eps=1e-6)
    return layers.conv(x, "quant_conv", padding=0)


def vq_decode_layers[T](layers: _VqLayers[T], x: T) -> T:
    """Apply the pinned decoder topology after optional codebook selection."""
    x = layers.conv(x, "post_quant_conv", padding=0)
    x = layers.conv(x, "decoder.conv_in")
    x = layers.residual(x, "decoder.mid.block_1")
    x = layers.residual(x, "decoder.mid.block_2")
    for level in reversed(range(3)):
        for block in range(2):
            x = layers.residual(x, f"decoder.up.{level}.block.{block}")
        if level == 1:
            x = layers.upsample_conv(x, "decoder.up.1.upsample.conv")
    return layers.norm_silu_conv(
        x, "decoder.norm_out", "decoder.conv_out", groups=16, eps=1e-6
    )


_VQ_DISTANCE_BYTES = 128 << 20


class VqAutoencoder(SourceLayers):
    """Upstream's 3-D VQ autoencoder, as used by LINet: factor-two spatial latent.

    Tensors are channels first. ``encode`` maps ``(B, C, D, H, W)`` to a latent of
    half the spatial size (rounded down); ``decode`` snaps latent vectors to their
    nearest codebook entry and returns twice the latent's spatial size.

    Each layer's output is evaluated before the next so full-resolution 96-channel
    activations stay bounded in memory; fused NAX blocks are compiled via
    ``mx.compile`` after eager weight packing. Where GroupNorm cannot fuse into the
    convolution, normalization and convolution are evaluated separately.
    """

    _codebook_norm_cache: tuple[Array, Array] | None = None

    def __init__(
        self,
        weights: Mapping[str, Array],
        mx: MlxRuntime,
        *,
        source_arithmetic: bool = True,
        native_kernels: bool | None = None,
    ):
        """Keep only the supplied stage bundle and pack convolutions when called."""
        super().__init__(
            weights, mx, source_arithmetic=source_arithmetic,
            native_kernels=native_kernels, prepack=False,
        )
        # Cached closures must borrow this stage through a proxy so dropping
        # the encoder or decoder also releases its weights between stages.
        self._compiled_blocks: dict[tuple[object, ...], Callable[..., Array]] = {}

    def _compile_block[**P](
        self, cache_key: tuple[object, ...], fn: Callable[P, Array]
    ) -> Callable[P, Array]:
        """Compile and cache an inner VQ block without tracing weight packing or eval."""
        compiled = self._compiled_blocks.get(cache_key)
        if compiled is None:
            compiled = self.mx.compile(fn)
            self._compiled_blocks[cache_key] = compiled
        return cast("Callable[P, Array]", compiled)

    def _nax_uses_single_slab(
        self,
        x: Array,
        key: str,
        packed: Array | None,
        *,
        padding: int = 1,
        stride: int = 1,
        upsample: bool = False,
    ) -> bool:
        """Whether calling NAX for ``key`` runs in one slab without ``mx.eval``."""
        weight = self.weights[key + ".weight"]
        if packed is None or x.dtype != weight.dtype:
            return True
        batch, in_channels, depth, height, width = (int(size) for size in x.shape)
        if upsample:
            if packed.ndim == 3:
                return True
            depth, height, width = 2 * depth, 2 * height, 2 * width
        elif packed.ndim != 2 or padding != 1 or stride not in (1, 2):
            return True
        return nax_single_slab(
            batch,
            depth,
            height,
            width,
            in_channels,
            exact=(x.dtype == self.mx.float32),
            stride=stride,
            upsample=False,
            out_channels=int(weight.shape[0]),
        )

    def conv(self, x: Array, key: str, *, padding: int = 1, stride: int = 1) -> Array:
        """Apply compiled ``SourceLayers._conv_op`` and evaluate the result."""
        packed = self._packed_weight(key)
        layers = proxy(self)

        def step(inp: Array, p: Array | None) -> Array:
            return layers._conv_op(inp, key, padding=padding, stride=stride, packed=p)

        if not self._nax_uses_single_slab(x, key, packed, padding=padding, stride=stride):
            return self._evaluated(step(x, packed))
        compiled = self._compile_block(
            ("conv", key, padding, stride, x.dtype, packed is not None),
            step,
        )
        return self._evaluated(compiled(x, packed))

    def norm(self, x: Array, key: str, *, groups: int, eps: float) -> Array:
        """Apply ``SourceLayers._norm_op`` and evaluate the result."""
        return self._evaluated(self._norm_op(x, key, groups=groups, eps=eps))

    def silu(self, x: Array) -> Array:
        """Apply ``SourceLayers._silu_op`` and evaluate the result."""
        return self._evaluated(self._silu_op(x))

    def upsample_conv(self, x: Array, key: str) -> Array:
        """Apply compiled ``SourceLayers._upsample_conv_op`` and evaluate the result."""
        packed = self._packed_weight(key)

        layers = proxy(self)

        def step(inp: Array, p: Array | None) -> Array:
            return layers._upsample_conv_op(inp, key, packed=p)

        if not self._nax_uses_single_slab(x, key, packed, upsample=True):
            return self._evaluated(step(x, packed))
        compiled = self._compile_block(
            ("upsample_conv", key, x.dtype, packed is not None),
            step,
        )
        return self._evaluated(compiled(x, packed))

    def norm_silu_conv(
        self,
        x: Array,
        norm_key: str,
        conv_key: str,
        *,
        groups: int,
        eps: float,
        shift: Array | None = None,
        residual: Array | None = None,
    ) -> Array:
        """Apply compiled ``SourceLayers._norm_silu_conv_op`` and evaluate once."""
        packed = self._packed_weight(conv_key)
        if not self._fuses_norm_conv(packed, x, conv_key, groups=groups):
            # Off the fused kernel, evaluate the normalization and the convolution
            # separately. As one graph, the normalized activation stays allocated
            # alongside the convolution output and the residual sum: one more
            # full-resolution activation at the decoder's peak.
            y = self.conv(self.norm_silu(x, norm_key, groups=groups, eps=eps), conv_key)
            if shift is not None:
                y = y + shift[:, :, None, None, None]
            return self._evaluated(y if residual is None else residual + y)
        layers = proxy(self)

        def step(
            inp: Array, p: Array | None, sh: Array | None, res: Array | None
        ) -> Array:
            return layers._norm_silu_conv_op(
                inp,
                norm_key,
                conv_key,
                groups=groups,
                eps=eps,
                packed=p,
                shift=sh,
                residual=res,
            )

        if not self._nax_uses_single_slab(x, conv_key, packed):
            return self._evaluated(step(x, packed, shift, residual))
        compiled = self._compile_block(
            (
                "norm_silu_conv",
                norm_key,
                conv_key,
                groups,
                eps,
                x.dtype,
                shift is not None,
                residual is not None,
            ),
            step,
        )
        return self._evaluated(compiled(x, packed, shift, residual))

    def _evaluated(self, x: Array) -> Array:
        """Evaluate ``x`` so the queued GPU work releases its inputs."""
        self.mx.eval(x)
        return x

    def residual(self, x: Array, key: str) -> Array:
        """Apply one VQ autoencoder residual block."""
        h = self.norm_silu_conv(x, key + ".norm1", key + ".conv1", groups=16, eps=1e-6)
        shortcut_key = key + ".nin_shortcut"
        has_shortcut = shortcut_key + ".weight" in self.weights
        packed = self._packed_weight(key + ".conv2")
        if (
            has_shortcut
            and type(self).norm_silu_conv is VqAutoencoder.norm_silu_conv
            and self._fuses_norm_conv(packed, h, key + ".conv2", groups=16)
        ):
            shortcut_packed = self._packed_weight(shortcut_key)

            layers = proxy(self)

            def tail(
                hidden: Array, skip: Array, p: Array | None, sp: Array | None
            ) -> Array:
                return layers._norm_silu_conv_op(
                    hidden,
                    key + ".norm2",
                    key + ".conv2",
                    groups=16,
                    eps=1e-6,
                    packed=p,
                    residual=layers._conv_op(skip, shortcut_key, padding=0, packed=sp),
                )

            if not self._nax_uses_single_slab(h, key + ".conv2", packed):
                return self._evaluated(tail(h, x, packed, shortcut_packed))
            compiled = self._compile_block(
                (
                    "residual_tail",
                    key,
                    x.dtype,
                    h.dtype,
                    shortcut_packed is not None,
                ),
                tail,
            )
            return self._evaluated(compiled(h, x, packed, shortcut_packed))
        if has_shortcut:
            x = self.conv(x, shortcut_key, padding=0)
        return self.norm_silu_conv(
            h, key + ".norm2", key + ".conv2", groups=16, eps=1e-6, residual=x
        )

    def encode(self, x: Array) -> Array:
        """Return the unquantized NCDHW latent with each spatial axis halved, rounded down."""
        return vq_encode_layers(self, x)

    def downsample(self, x: Array, key: str) -> Array:
        """Pad the upper edge of each axis before the valid stride-two convolution."""
        packed = self._packed_weight(key)
        layers = proxy(self)

        def step(inp: Array, p: Array | None) -> Array:
            return layers._conv_op(
                layers.mx.pad(inp, [(0, 0), (0, 0), (0, 1), (0, 1), (0, 1)]),
                key,
                padding=0,
                stride=2,
                packed=p,
            )

        compiled = self._compile_block(
            ("downsample", key, x.dtype, packed is not None),
            step,
        )
        return self._evaluated(compiled(x, packed))

    def quantize(self, z: Array, *, chunk_size: int = 4096) -> Array:
        """Select a nearest codebook entry for each latent vector of NCDHW ``z``.

        Nearest means smallest computed squared Euclidean distance. Native
        inference searches the codebook in one Metal dispatch without a distance
        matrix; other paths use bounded chunks with asynchronous evaluation to
        avoid synchronous stalls while keeping peak memory bounded. Codebook norms
        are reused until the codebook array is replaced. The source's
        straight-through expression ``z + (selected - z)`` is retained, so rounding
        can make the result differ from the selected entry. Selection is
        discontinuous, so tiny rounding differences can change a chosen code.
        """
        from lesiondiffusion_mlx._vq import nearest_codebook

        if chunk_size <= 0:
            raise ValueError("VQ chunk_size must be positive")
        mx = self.mx
        shape = z.shape
        flat = mx.reshape(mx.transpose(z, (0, 2, 3, 4, 1)), (-1, shape[1]))
        codebook = self.weights["quantize.embedding.weight"]
        # Source half multiplication rounds each square, then torch.sum
        # accumulates in float32 and rounds once back to half.
        cached = self._codebook_norm_cache
        if cached is None or cached[0] is not codebook:
            codebook_norm = mx.sum((codebook * codebook).astype(mx.float32), axis=1).astype(
                codebook.dtype
            )
            self._codebook_norm_cache = (codebook, codebook_norm)
        else:
            codebook_norm = cached[1]
        if (
            self.native_kernels
            and not self.source_arithmetic
            and flat.shape[0] > 0
            and codebook.shape[0] > 0
            and flat.dtype == codebook.dtype
            and flat.dtype in (mx.float16, mx.float32)
        ):
            selected = codebook[nearest_codebook(flat, codebook, codebook_norm, mx)]
            quantized = flat + (selected - flat)
            return mx.transpose(
                mx.reshape(quantized, (shape[0], *shape[2:], shape[1])), (0, 4, 1, 2, 3)
            )
        positions = int(flat.shape[0])
        if positions == 0:
            return mx.zeros(shape, dtype=flat.dtype)
        batch_size = (
            max(
                chunk_size,
                min(
                    positions,
                    _VQ_DISTANCE_BYTES // max(1, int(codebook.shape[0]) * flat.dtype.size),
                ),
            )
            if chunk_size == 4096
            else chunk_size
        )

        def quantize_slice(part: Array) -> Array:
            distance = (
                mx.sum((part * part).astype(mx.float32), axis=1, keepdims=True).astype(part.dtype)
                + codebook_norm[None]
                - 2 * (part @ codebook.T)
            )
            selected = codebook[mx.argmin(distance, axis=1)]
            # Upstream VectorQuantizer retains its straight-through arithmetic
            # during inference too; fp16 cancellation changes the returned values.
            return part + (selected - part)

        if positions <= batch_size:
            combined = quantize_slice(flat)
        else:
            pieces: list[Array] = []
            for start in range(0, positions, batch_size):
                quantized = quantize_slice(flat[start : start + batch_size])
                mx.async_eval(quantized)
                pieces.append(quantized)
                if len(pieces) >= 2:
                    mx.eval(pieces[-2])
            mx.eval(pieces[-1])
            combined = mx.concatenate(pieces)
        return mx.transpose(
            mx.reshape(combined, (shape[0], *shape[2:], shape[1])),
            (0, 4, 1, 2, 3),
        )

    def decode(self, z: Array, *, quantize: bool = True) -> Array:
        """Decode a latent ``(B, C, d, h, w)`` to a volume ``(B, C_out, 2d, 2h, 2w)``.

        Set ``quantize=False`` to skip the codebook lookup and decode ``z`` as given.
        """
        return vq_decode_layers(self, self.quantize(z) if quantize else z)


class BiomedTextEncoder(SourceLayers):
    """PubMedBERT CLS pooling and OpenCLIP MLP projection on Metal."""

    def __init__(
        self,
        weights: Mapping[str, Array],
        mx: MlxRuntime,
        *,
        source_arithmetic: bool = True,
        native_kernels: bool | None = None,
        prepack: bool = True,
    ):
        """Initialize weights and compile the forward pass once."""
        super().__init__(
            weights,
            mx,
            source_arithmetic=source_arithmetic,
            native_kernels=native_kernels,
            prepack=prepack,
        )
        owner = cast("Self", proxy(self))
        self._compiled_forward = mx.compile(partial(type(self)._forward, owner))

    def _forward(self, token_ids: Array) -> Array:
        """Graph-pure BiomedCLIP forward pass over token ids."""
        mx = self.mx
        prefix = "transformer.embeddings"
        x = self.weights[prefix + ".word_embeddings.weight"][token_ids]
        x = (
            x
            + self.weights[prefix + ".position_embeddings.weight"][mx.arange(token_ids.shape[1])][
                None
            ]
        )
        x = x + self.weights[prefix + ".token_type_embeddings.weight"][0]
        x = self.layer_norm(x, prefix + ".LayerNorm", eps=1e-12)
        mask = mx.where(
            token_ids[:, None, None, :] != 0,
            mx.array(0, dtype=x.dtype),
            mx.array(-float("inf"), dtype=x.dtype),
        )
        for index in range(12):
            key = f"transformer.encoder.layer.{index}"
            q, k, v = (
                self.dense(x, key + ".attention.self." + name) for name in ("query", "key", "value")
            )

            def split(tensor: Array) -> Array:
                """Split text-attention projections into heads."""
                return mx.transpose(
                    mx.reshape(tensor, (tensor.shape[0], tensor.shape[1], 12, 64)), (0, 2, 1, 3)
                )

            h = mx.fast.scaled_dot_product_attention(
                split(q), split(k), split(v), scale=0.125, mask=mask
            )
            h = mx.reshape(mx.transpose(h, (0, 2, 1, 3)), x.shape)
            x = self.layer_norm(
                x + self.dense(h, key + ".attention.output.dense"),
                key + ".attention.output.LayerNorm",
                eps=1e-12,
            )
            h = self.gelu(self.dense(x, key + ".intermediate.dense"))
            x = self.layer_norm(
                x + self.dense(h, key + ".output.dense"), key + ".output.LayerNorm", eps=1e-12
            )
        return self.dense(self.gelu(self.dense(x[:, 0], "proj.0")), "proj.2")

    def __call__(self, token_ids: Array) -> Array:
        """Embed token id sequences ``(N, L)`` as vectors ``(N, D_ctx)``.

        Padding positions (id 0) are masked out of attention; the vector is the
        projected first-token (CLS) state. ``L`` must not exceed the position-embedding
        table (256 for BiomedCLIP).
        """
        return self._compiled_forward(token_ids)
