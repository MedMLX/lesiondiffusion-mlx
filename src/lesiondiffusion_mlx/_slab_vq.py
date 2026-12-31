"""Run the conditioned VQ by depth slab without materializing full-resolution features.

The VQ's only full-resolution layers are the encoder's input convolution, first
residual block and downsampling convolution, and the decoder's upsampling
convolution, last two residual blocks and output convolution. Every 96-channel
activation at that resolution stays lazy here: a slab of output planes is computed
from the half-resolution latent or the one-channel CT, through each intermediate
layer over the depth halo its 3x3x3 kernels need, and only the slab's output planes
are kept. Half-resolution layers run unchanged on whole arrays.

GroupNorm still uses every spatial position of its group. Before a normalized
layer runs, one pass over the slabs recomputes its input and reduces it into the
same per-chunk FP32 means and squared deviations as
``medmlx_core.group_norm.group_norm_affine``, in the same order, so the folded affine
is bit-identical to the whole-volume one.
A decoder with five full-resolution GroupNorms makes six slab passes. When
memory permits, the next pass starts with one saved slab from the last
completed residual block or upsampling layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.group_norm import (
    GROUP_NORM_CHUNK,
    GROUP_NORM_THREADS,
    group_norm_affine_from_moments,
)
from medmlx_core.nax_conv import nax_conv3d

from lesiondiffusion_mlx.mlx_model import VqAutoencoder, vq_decode_layers, vq_encode_layers

if TYPE_CHECKING:
    from collections.abc import Callable

    from medmlx_core.typing import MetalKernel, MlxRuntime

    from lesiondiffusion_mlx._arrays import HostArray
    from lesiondiffusion_mlx._typing import Array

# Output voxels per slab. Each intermediate layer adds its depth halo to this.
_SLAB_VOXELS = 1 << 21
_CHECKPOINT_BYTES = 1 << 30
_GROUPS = 16


def require_slab_capacity(shape: tuple[int, ...]) -> None:
    """Check that one padded RAS grid's normalization groups fit 32-bit indexing."""
    if math.prod(shape) * (96 // _GROUPS) >= 1 << 32:
        raise InvalidInputError(
            "LesionDiffusion slab VQ requires fewer than 715,827,883 voxels in the 1 mm grid"
        )


# Each threadgroup reduces one chunk of one (group, chunk) job exactly as
# medmlx_core's group_norm_moments does: one pass for the chunk mean, then one for the
# mean and squared deviations about it. It reads the group's values from a depth tile
# of the layer input or, for the first values of a channel, from its saved head.
_MOMENTS = r"""
const uint SIZE = dims[0], S = dims[1], TILE_OFF = dims[2], TILE_N = dims[3];
const uint HEAD = dims[4], GW = dims[5];
const uint job = threadgroup_position_in_grid.x;
const uint g = jobs[job * 2], chunk = jobs[job * 2 + 1];
const uint tid = thread_position_in_threadgroup.x;
const uint start = chunk * CHUNK, stop = min(start + CHUNK, SIZE);
const float n = float(stop - start);
auto load = [&](uint i) -> float4 {
  const uint c = g * GW + i / S, v = i % S;
  const device T* p = (v >= TILE_OFF && v - TILE_OFF + 4 <= TILE_N)
      ? tile + ulong(c) * TILE_N + (v - TILE_OFF)
      : head + ulong(c) * HEAD + v;
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
};
threadgroup float reduced[2][TG / 32];
threadgroup float center;
float s = 0.0f, ss = 0.0f;
for (uint i = start + tid * 4; i < stop; i += TG * 4) {
  const float4 v = load(i);
  s += v.x + v.y + v.z + v.w;
}
s = simd_sum(s);
if (thread_index_in_simdgroup == 0) reduced[0][simdgroup_index_in_threadgroup] = s;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f;
  for (uint i = 0; i < TG / 32; i++) a += reduced[0][i];
  center = a / n;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float middle = center;
s = 0.0f;
for (uint i = start + tid * 4; i < stop; i += TG * 4) {
  const float4 v = load(i) - middle;
  s += v.x + v.y + v.z + v.w;
  ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
}
s = simd_sum(s);
ss = simd_sum(ss);
if (thread_index_in_simdgroup == 0) {
  reduced[0][simdgroup_index_in_threadgroup] = s;
  reduced[1][simdgroup_index_in_threadgroup] = ss;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f, b = 0.0f;
  for (uint i = 0; i < TG / 32; i++) { a += reduced[0][i]; b += reduced[1][i]; }
  moments[job * 2] = middle + a / n;
  moments[job * 2 + 1] = max(b - a * (a / n), 0.0f);
}
"""

@lru_cache(maxsize=1)
def _moments_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="lesion_vq_slab_group_moments",
        input_names=["tile", "head", "jobs", "dims"],
        output_names=["moments"],
        source=_MOMENTS,
    )


def large_moments_affine(
    moments: Array,
    weight: Array,
    bias: Array,
    *,
    channels: int,
    size: int,
    eps: float,
    mx: MlxRuntime,
) -> Array:
    """Merge chunk moments with float64 count weights when ``size > 2**24`` and unaligned.

    ``moments`` holds each chunk's FP32 mean and sum of squared deviations.
    """
    chunks = -(-size // GROUP_NORM_CHUNK)
    width = channels // _GROUPS
    n_chunk = GROUP_NORM_CHUNK
    n_prefix = (chunks - 1) * n_chunk
    n_last = size - n_prefix
    grouped = mx.reshape(moments, (_GROUPS, chunks, 2))
    # Means about the first chunk's keep FP32 precision when the group mean is large.
    reference = grouped[:, 0, 0]
    means, squares = grouped[:, :, 0] - reference[:, None], grouped[:, :, 1]
    mean_pre = mx.mean(means[:, :-1], axis=1)
    m2_pre = mx.sum(squares[:, :-1], axis=1) + float(n_chunk) * mx.sum(
        mx.square(means[:, :-1] - mean_pre[:, None]), axis=1
    )
    delta = means[:, -1] - mean_pre
    mean = mean_pre + float(n_last / size) * delta + reference
    m2 = m2_pre + squares[:, -1] + float((n_prefix * n_last) / size) * (delta * delta)
    rstd = mx.rsqrt(m2 * float(1.0 / size) + float(eps))
    rstd_c = mx.reshape(mx.broadcast_to(rstd[:, None], (_GROUPS, width)), (channels,))
    mean_c = mx.reshape(mx.broadcast_to(mean[:, None], (_GROUPS, width)), (channels,))
    scale = rstd_c * weight.astype(mx.float32)
    offset = bias.astype(mx.float32) - mean_c * scale
    return mx.reshape(mx.stack([scale, offset], axis=1), (channels * 2,))


# Keep the same FP32 affine and precise SiLU as medmlx-core's native GroupNorm.
# A depth halo can have an unaligned spatial size even when the full group is aligned.
_APPLY_SILU = r"""
const uint SPATIAL = dims[0];
const uint i = thread_position_in_grid.x, c = thread_position_in_grid.y;
const float scale = affine[c * 2], offset = affine[c * 2 + 1];
if constexpr (ALIGNED4) {
    if (i * 4 >= SPATIAL) return;
    const ulong index = ulong(c) * SPATIAL + i * 4;
    float4 y = float4(*reinterpret_cast<const device vec<T, 4>*>(x + index)) * scale + offset;
    y = y / (1.0f + metal::precise::exp(-y));
    *reinterpret_cast<device vec<T, 4>*>(out + index) = vec<T, 4>(y);
} else {
    if (i >= SPATIAL) return;
    const ulong index = ulong(c) * SPATIAL + i;
    const float y = float(x[index]) * scale + offset;
    out[index] = T(y / (1.0f + metal::precise::exp(-y)));
}
"""


@lru_cache(maxsize=1)
def _apply_kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="lesion_vq_slab_group_silu",
        input_names=["x", "affine", "dims"],
        output_names=["out"],
        source=_APPLY_SILU,
    )


@dataclass(eq=False, frozen=True, slots=True)
class _Source:
    """A materialized full-resolution array, here the one-channel normalized CT."""

    array: Array


@dataclass(eq=False, frozen=True, slots=True)
class _Upsample:
    """Nearest 2x upsampling of a materialized latent, then a padding-1 convolution."""

    latent: Array
    key: str


@dataclass(eq=False, frozen=True, slots=True)
class _Conv:
    """``residual + conv(silu(norm(x)))``; ``norm`` and ``residual`` are optional."""

    x: _Node
    key: str
    padding: int
    norm: str | None = None
    eps: float = 1e-6
    residual: _Node | None = None


type _Node = _Source | _Upsample | _Conv
type _Value = Array | _Node


def _inputs(node: _Node) -> tuple[_Node, ...]:
    if isinstance(node, _Conv):
        return (node.x,) if node.residual is None else (node.x, node.residual)
    return ()


def _topological(final: _Node) -> list[_Node]:
    """Return ``final`` and its inputs, each after the nodes it reads.

    Iterative, because a recursive closure would form a reference cycle that keeps
    the nodes' arrays alive until garbage collection.
    """
    order: list[_Node] = []
    seen: set[int] = set()
    stack: list[tuple[_Node, bool]] = [(final, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(_inputs(node)))
    return order


class SlabVqAutoencoder(VqAutoencoder):
    """Conditioned VQ with whole-grid GroupNorm and full-resolution depth slabs."""

    def encode(self, x: Array) -> Array:
        """Encode all voxels; only the half-resolution activations are materialized."""
        layers = _SlabLayers(self, tuple(int(size) for size in x.shape[2:]))
        return layers.array(vq_encode_layers(layers, x))

    def decode(self, z: Array, *, quantize: bool = True) -> Array:
        """Use the reference codebook search and reconstruct the entire CT in slabs."""
        z = self.quantize(z) if quantize else z
        layers = _SlabLayers(self, tuple(2 * int(size) for size in z.shape[2:]))
        return layers.array(vq_decode_layers(layers, z))

    def convolve_slab(
        self, x: Array, key: str, *, padding: int, affine: Array | None, residual: Array | None
    ) -> Array:
        """Run the reference convolution with optional global normalization and skip."""
        packed = self._packed_weight(key)
        if affine is not None and packed is not None:
            # These VQ convolutions have padding one and a learned bias.
            return self._evaluated(nax_conv3d(
                x, packed, self.weights[key + ".bias"], layout="ncdhw", affine=affine,
                silu=True, residual=residual, mx=self.mx,
            ))
        spatial = math.prod(x.shape[2:])
        channels = int(x.shape[1])
        aligned4 = spatial % 4 == 0

        def slab_step(
            inp: Array, aff: Array | None, p: Array | None, res: Array | None
        ) -> Array:
            if aff is not None:
                dims = self.mx.array([spatial], dtype=self.mx.uint32)
                inp = _apply_kernel(self.mx)(
                    inputs=[inp, aff, dims],
                    template=[("T", inp.dtype), ("ALIGNED4", aligned4)],
                    grid=(spatial // 4 if aligned4 else spatial, channels, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[tuple(inp.shape)],
                    output_dtypes=[inp.dtype],
                )[0]
            y = self._conv_op(inp, key, padding=padding, packed=p)
            return y if res is None else res + y

        if not self._nax_uses_single_slab(x, key, packed, padding=padding):
            return self._evaluated(slab_step(x, affine, packed, residual))
        compiled = self._compile_block(
            (
                "slab_conv",
                key,
                padding,
                tuple(x.shape),
                x.dtype,
                affine is not None,
                packed is not None,
                residual is not None,
            ),
            slab_step,
        )
        return self._evaluated(compiled(x, affine, packed, residual))


class _SlabLayers:
    """Build VQ layers lazily and evaluate them one depth slab at a time.

    Arrays on the full-resolution grid become lazy nodes. A residual block on a
    half-resolution array is streamed too, then materialized, so it holds its input
    and output but never their whole-grid intermediates. Other half-resolution
    layers, and grids whose voxel count is not a multiple of four (which the
    whole-volume path also normalizes without the native kernels), run eagerly.
    """

    def __init__(self, model: SlabVqAutoencoder, full: tuple[int, ...]) -> None:
        self.model = model
        self.mx = model.mx
        self.full = full
        self.affines: dict[_Node, Array] = {}
        self.grids: dict[_Node, tuple[int, int]] = {}
        self.checkpoint: tuple[_Node, Array] | None = None

    # The _VqLayers protocol.

    def _lazy(self, x: _Value) -> _Node | None:
        if isinstance(x, _Source | _Upsample | _Conv):
            return x
        return _Source(x) if tuple(int(size) for size in x.shape[2:]) == self.full else None

    def conv(self, x: _Value, key: str, *, padding: int = 1) -> _Value:
        node = self._lazy(x)
        if node is None:
            return self.model.conv(cast("Array", x), key, padding=padding)
        return _Conv(node, key, padding)

    def norm_silu_conv(
        self, x: _Value, norm_key: str, conv_key: str, *, groups: int, eps: float
    ) -> _Value:
        node = self._lazy(x)
        if node is None:
            return self.model.norm_silu_conv(
                cast("Array", x), norm_key, conv_key, groups=groups, eps=eps
            )
        if groups != _GROUPS:
            raise InvalidInputError("LesionDiffusion slab VQ expects 16 normalization groups")
        return _Conv(node, conv_key, 1, norm_key, eps)

    def residual(self, x: _Value, key: str) -> _Value:
        node = self._lazy(x)
        if node is None:
            array = cast("Array", x)
            if math.prod(array.shape[2:]) % 4:
                return self.model.residual(array, key)
            # An identity skip keeps the shape, so the output overwrites its input.
            shortcut = key + ".nin_shortcut.weight" in self.model.weights
            return self.array(
                self._residual(_Source(array), key), into=None if shortcut else array
            )
        return self._residual(node, key)

    def _residual(self, node: _Node, key: str) -> _Conv:
        hidden = _Conv(node, key + ".conv1", 1, key + ".norm1")
        skip = (
            _Conv(node, key + ".nin_shortcut", 0)
            if key + ".nin_shortcut.weight" in self.model.weights
            else node
        )
        return _Conv(hidden, key + ".conv2", 1, key + ".norm2", residual=skip)

    def downsample(self, x: _Value, key: str) -> _Value:
        node = self._lazy(x)
        if node is None:
            return self.model.downsample(cast("Array", x), key)
        return self._downsample(node, key)

    def upsample_conv(self, x: _Value, key: str) -> _Value:
        if isinstance(x, _Source | _Upsample | _Conv):
            raise InvalidInputError("LesionDiffusion slab VQ upsamples only the latent")
        return _Upsample(x, key)

    def array(self, x: _Value, *, into: Array | None = None) -> Array:
        """Return an eager result, or stream a lazy one into a whole array.

        With ``into``, the lazy result overwrites that source array plane by plane,
        once no later step reads a plane, and the source no longer exists.
        """
        if not isinstance(x, _Source | _Upsample | _Conv):
            return x
        self._statistics(x)
        depth, plane = self.grid(x)
        stream = _Stream(self, x)
        self.checkpoint = None  # Only the final stream still needs the saved planes.
        source = next(
            (node for node in stream.ends if isinstance(node, _Source) and node.array is into),
            None,
        )

        def part(start: int, stop: int) -> Array:
            stream.advance(x, stop)
            values = stream.read(x, start, stop)
            stream.release(stop)
            return values

        def limit() -> int:
            return depth if source is None else stream.first_needed(source)

        return self._assemble(depth, self._spans(depth, plane), part, into=into, limit=limit)

    # Slab evaluation.

    def grid(self, node: _Node) -> tuple[int, int]:
        """Return the node's depth and voxels per depth plane."""
        grid = self.grids.get(node)
        if grid is None:
            if isinstance(node, _Conv):
                grid = self.grid(node.x)
            else:
                shape = [int(size) for size in node.latent.shape[2:]] if isinstance(
                    node, _Upsample
                ) else [int(size) for size in node.array.shape[2:]]
                scale = 2 if isinstance(node, _Upsample) else 1
                grid = (scale * shape[0], scale * shape[1] * scale * shape[2])
            self.grids[node] = grid
        return grid

    @staticmethod
    def _spans(depth: int, plane: int) -> list[tuple[int, int]]:
        step = max(1, _SLAB_VOXELS // plane)
        return [(start, min(start + step, depth)) for start in range(0, depth, step)]

    def _assemble(
        self,
        depth: int,
        spans: list[tuple[int, int]],
        part: Callable[[int, int], Array],
        *,
        into: Array | None = None,
        limit: Callable[[], int] | None = None,
    ) -> Array:
        """Write each slab into one output array; its lazy inputs are then released.

        Planes at or after ``limit()`` wait until later steps no longer read them in
        ``into``. Each update reuses the output buffer, which nothing else references.
        """
        mx = self.mx
        out = into
        pending: list[tuple[int, Array]] = []
        for start, stop in spans:
            pending.append((start, part(start, stop)))
            bound = depth if limit is None or stop == depth else limit()
            waiting: list[tuple[int, Array]] = []
            for first, values in pending:
                count = min(int(values.shape[2]), bound - first)
                if count > 0:
                    if out is None:
                        out = mx.zeros(
                            (*values.shape[:2], depth, *values.shape[3:]), dtype=values.dtype
                        )
                    out[:, :, first : first + count] = values[:, :, :count]
                if count < int(values.shape[2]):
                    waiting.append((first + max(count, 0), values[:, :, max(count, 0) :]))
            pending = waiting
            del waiting
            if out is not None:
                mx.eval(out)
        self.affines.clear()
        self.grids.clear()
        if out is None or pending:
            raise InvalidInputError("LesionDiffusion slab VQ needs a nonempty depth axis")
        return out

    def _downsample(self, node: _Node, key: str) -> Array:
        """Pair output plane i with input planes 2i through 2i+2, including the end pad."""
        mx = self.mx
        self._statistics(node)
        depth, plane = self.grid(node)

        stream = _Stream(self, node)

        def part(start: int, stop: int) -> Array:
            end = min(depth, 2 * stop + 1)
            stream.advance(node, end)
            tile = stream.read(node, 2 * start, end)
            stream.release(2 * stop)
            tile = mx.pad(tile, [(0, 0), (0, 0), (0, 2 * stop + 1 - end), (0, 1), (0, 1)])
            return self.model.conv(tile, key, padding=0, stride=2)

        return self._assemble(depth // 2, self._spans(depth // 2, 2 * plane), part)

    # Exact streamed GroupNorm statistics.

    def _statistics(self, final: _Node) -> None:
        """Fold the whole-grid affine of every pending GroupNorm, inputs first."""
        nodes = _topological(final)
        decoder = isinstance(nodes[0], _Upsample)
        for node in nodes:
            if isinstance(node, _Conv) and node.norm is not None and node not in self.affines:
                # At a block boundary the skip has been added. A later layer
                # can resume here without retaining the other residual branch.
                x = node.x
                boundary = isinstance(x, _Upsample) or (
                    isinstance(x, _Conv) and x.residual is not None
                )
                self.affines[node] = self._affine(
                    x, node.norm, node.eps, checkpoint=decoder and boundary,
                )

    def _affine(self, x: _Node, key: str, eps: float, *, checkpoint: bool) -> Array:
        """Reduce ``x`` slab by slab into the native kernel's per-chunk moments."""
        mx = self.mx
        moments_kernel = _moments_kernel(mx)
        depth, plane = self.grid(x)
        spatial = depth * plane
        channels = int(self.model.weights[key + ".weight"].shape[0])
        width = channels // _GROUPS
        size = width * spatial
        chunks = -(-size // GROUP_NORM_CHUNK)
        head_size = min(spatial, GROUP_NORM_CHUNK)
        # A chunk starting in a slab can end in the next planes of its channel, or
        # wrap into the first values of the next channel, kept as that channel's head.
        extra = -(-GROUP_NORM_CHUNK // plane)
        head: Array | None = None
        jobs: list[HostArray] = []
        parts: list[Array] = []
        stream = _Stream(self, x)
        for start, stop in self._spans(depth, plane):
            end = min(depth, stop + extra)
            stream.advance(x, end)
            first, tile = stream.window(x, start, end)
            if head is None:
                if checkpoint:
                    # Share the evaluated tile itself. Leave room for later
                    # convolutions and the halo buffers of the remaining layers.
                    budget = min(
                        mx.get_memory_limit(),
                        int(mx.device_info()["max_recommended_working_set_size"]),
                    )
                    available = max(0, budget - mx.get_active_memory())
                    if tile.nbytes <= min(_CHECKPOINT_BYTES, available // 16):
                        self.checkpoint = x, tile
                # The first window starts at plane zero and covers the first chunk.
                head = mx.contiguous(mx.reshape(tile, (channels, -1))[:, :head_size])
                mx.eval(head)
            # Each chunk belongs to the slab holding its first value.
            owned = np.concatenate([
                np.arange(
                    -(-(index * spatial + start * plane) // GROUP_NORM_CHUNK),
                    -(-(index * spatial + stop * plane) // GROUP_NORM_CHUNK),
                    dtype=np.int64,
                )
                for index in range(width)
            ])
            ids = (np.arange(_GROUPS, dtype=np.int64)[:, None] * chunks + owned[None]).ravel()
            if ids.size:
                pairs = np.stack((ids // chunks, ids % chunks), axis=1).astype(np.uint32)
                dims = [
                    size, spatial, first * plane, int(tile.shape[2]) * plane, head_size, width,
                ]
                part = moments_kernel(
                    inputs=[tile, head, mx.array(pairs), mx.array(dims, dtype=mx.uint32)],
                    template=[
                        ("T", tile.dtype),
                        ("CHUNK", GROUP_NORM_CHUNK),
                        ("TG", GROUP_NORM_THREADS),
                    ],
                    grid=(GROUP_NORM_THREADS * ids.size, 1, 1),
                    threadgroup=(GROUP_NORM_THREADS, 1, 1),
                    output_shapes=[(ids.size * 2,)],
                    output_dtypes=[mx.float32],
                )[0]
                mx.eval(part)
                parts.append(part)
                jobs.append(ids)
            del tile
            stream.release(stop)
        ids = np.concatenate(jobs) if jobs else np.empty(0, dtype=np.int64)
        if head is None or not np.array_equal(np.sort(ids), np.arange(_GROUPS * chunks)):
            raise InvalidInputError("LesionDiffusion slab VQ statistics missed a chunk")
        order = mx.array(np.argsort(ids, kind="stable").astype(np.uint32))
        moments = mx.reshape(mx.reshape(mx.concatenate(parts), (-1, 2))[order], (-1,))
        weight = self.model.weights[key + ".weight"]
        bias = self.model.weights[key + ".bias"]
        if size <= 2**24 or size % GROUP_NORM_CHUNK == 0:
            affine = group_norm_affine_from_moments(
                moments,
                weight,
                bias,
                batch=1,
                groups=_GROUPS,
                channels=channels,
                size=size,
                eps=eps,
                mx=mx,
            )
        else:
            affine = large_moments_affine(
                moments, weight, bias, channels=channels, size=size, eps=eps, mx=mx
            )
        mx.eval(affine)
        return affine


class _Stream:
    """Advance lazy layers through the depth axis, keeping only planes still to be read.

    A convolution computes its new output planes from its inputs' planes widened by
    its padding, clipped at the volume edge, then drops the widened outputs, so the
    retained planes see the same neighbors and boundary padding as in the whole
    volume. Its residual is read over the same widened planes. Each layer computes
    each plane once and keeps, between steps, only the planes its readers revisit.
    """

    def __init__(self, layers: _SlabLayers, target: _Node) -> None:
        self.layers = layers
        self.mx = layers.mx
        self.target = target
        self.readers: dict[_Node, list[_Conv]] = {}
        self.ends: dict[_Node, int] = {}
        for node in _topological(target):
            self.ends[node] = 0
            self.readers.setdefault(node, [])
            if isinstance(node, _Conv):
                for child in _inputs(node):
                    self.readers.setdefault(child, []).append(node)
        self.planes: dict[_Node, tuple[int, Array]] = {}
        self.hold = 0
        if layers.checkpoint is not None:
            saved, prefix = layers.checkpoint
            self.planes[saved] = (0, prefix)
            self.ends[saved] = int(prefix.shape[2])
            # Walk from readers to inputs. Each earlier layer can skip only
            # planes before the earliest halo any of its readers still needs.
            for node in reversed(self.ends):
                if node is not saved and node is not target:
                    self.ends[node] = self.first_needed(node)

    def window(self, node: _Node, lo: int, hi: int) -> tuple[int, Array]:
        """Return the first plane and the computed planes covering ``[lo, hi)``."""
        if isinstance(node, _Source):
            return lo, self.mx.contiguous(node.array[:, :, lo:hi])
        return self.planes[node]

    def read(self, node: _Node, lo: int, hi: int) -> Array:
        """Return computed planes ``[lo, hi)`` of ``node`` as a contiguous array."""
        start, value = self.window(node, lo, hi)
        if lo == start and hi - lo == int(value.shape[2]):
            return value
        return self.mx.contiguous(value[:, :, lo - start : hi - start])

    def advance(self, node: _Node, stop: int) -> None:
        """Compute ``node`` through plane ``stop`` (exclusive), clipped to its depth."""
        mx = self.mx
        model = self.layers.model
        depth = self.layers.grid(node)[0]
        stop = min(stop, depth)
        lo = self.ends.get(node, 0)
        if isinstance(node, _Source) or lo >= stop:
            return
        if isinstance(node, _Upsample):
            first = max(0, (lo - 1) // 2)
            last = min(int(node.latent.shape[2]), stop // 2 + 1)
            y = model.upsample_conv(mx.contiguous(node.latent[:, :, first:last]), node.key)
            new = y[:, :, lo - 2 * first : stop - 2 * first]
        else:
            tile = (max(0, lo - node.padding), min(depth, stop + node.padding))
            for child in _inputs(node):
                self.advance(child, tile[1])
            x = self.read(node.x, *tile)
            skip = self.read(node.residual, *tile) if node.residual is not None else None
            y = model.convolve_slab(
                x, node.key, padding=node.padding,
                affine=self.layers.affines.get(node) if node.norm is not None else None,
                residual=skip,
            )
            del x, skip
            new = y if tile == (lo, stop) else y[:, :, lo - tile[0] : stop - tile[0]]
        del y
        self.ends[node] = stop
        kept = self.planes.get(node)
        if kept is None or int(kept[1].shape[2]) == 0:
            self.planes[node] = (lo, mx.contiguous(new))
        else:
            self.planes[node] = (kept[0], mx.concatenate([kept[1], new], axis=2))
        del new, kept
        mx.eval(self.planes[node][1])
        for child in _inputs(node):
            self._trim(child)

    def first_needed(self, node: _Node) -> int:
        """First plane of ``node`` that a later step reads."""
        return min(
            [max(0, self.ends[reader] - reader.padding) for reader in self.readers[node]]
            + ([self.hold] if node is self.target else [])
        )

    def release(self, start: int) -> None:
        """Let the target drop planes before ``start``, which the caller has read."""
        self.hold = start
        self._trim(self.target)

    def _trim(self, node: _Node) -> None:
        kept = self.planes.get(node)
        if kept is None:
            return
        keep = self.first_needed(node)
        start, value = kept
        if keep > start:
            value = self.mx.contiguous(value[:, :, keep - start :])
            self.mx.eval(value)
            self.planes[node] = (keep, value)
