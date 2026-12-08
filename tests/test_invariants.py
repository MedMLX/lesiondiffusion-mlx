"""Property-based Hypothesis tests covering core numerical, geometric, and I/O invariants."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.files import publish
from medmlx_core.runtime import import_mlx

from lesiondiffusion_mlx._dpm import Dpmpp2mSampler
from lesiondiffusion_mlx._outputs import apply_lesion_change, localize_output
from lesiondiffusion_mlx.mlx_model import SourceLayers, VqAutoencoder
from lesiondiffusion_mlx.mlx_pipeline import piecewise_ct
from lesiondiffusion_mlx.mlx_sampling import DdimSampler

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array


def _mx() -> MlxRuntime:
    return cast("MlxRuntime", import_mlx())


def _zero_denoiser(mx: MlxRuntime) -> Callable[[Array, Array, Array | None], Array]:
    def call(latent: Array, _timestep: Array, _context: Array | None) -> Array:
        return mx.zeros_like(latent[:, :1])

    return call


def _zero_uncond_denoiser(mx: MlxRuntime) -> Callable[[Array, Array], Array]:
    def call(latent: Array, _timestep: Array) -> Array:
        return mx.zeros_like(latent[:, :1])

    return call


@given(
    scale=st.floats(min_value=1.1, max_value=20.0, allow_nan=False, allow_infinity=False),
    values=st.lists(
        st.floats(min_value=-1500.0, max_value=1500.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=16,
    ),
)
@settings(deadline=None, max_examples=25)
def test_conditioned_fp32_decode_and_ct_window_invariants(
    scale: float, values: list[float]
) -> None:
    """FP32 norm_silu_conv stays finite past FP16 overflow and piecewise_ct bounds HU."""
    mx = _mx()
    # Varying input + amplified norm scale ensures nonzero normalized values whose
    # convolution output exceeds 65504 (float16 max), verifying FP32 remains finite.
    pattern = np.arange(4 * 2 * 2 * 2, dtype=np.float32).reshape(1, 4, 2, 2, 2)
    large_input = mx.array(pattern - 16.0)
    weights: dict[str, Array] = {
        "n.weight": mx.full((4,), 10000.0 * scale, dtype=mx.float32),
        "n.bias": mx.zeros((4,), dtype=mx.float32),
        "c.weight": mx.ones((4, 4, 3, 3, 3), dtype=mx.float32),
        "c.bias": mx.zeros((4,), dtype=mx.float32),
    }
    layers = SourceLayers(weights, mx, source_arithmetic=True)
    out = layers.norm_silu_conv(large_input, "n", "c", groups=2, eps=1e-6)
    mx.eval(out)
    assert out.dtype == mx.float32
    assert bool(mx.all(mx.isfinite(out)).item())
    assert float(cast(float, mx.max(mx.abs(out)).item())) > 65504.0

    raw_hu = mx.array(np.asarray(values, dtype=np.float32))
    clamped = piecewise_ct(raw_hu * 5.0, mx, inverse=True)
    roundtrip = piecewise_ct(piecewise_ct(raw_hu, mx, inverse=False), mx, inverse=True)
    mx.eval(clamped, roundtrip)
    clamped_np = np.asarray(clamped, dtype=np.float32)
    assert np.all(np.isfinite(clamped_np))
    assert np.all(clamped_np >= -1000.0)
    assert np.all(clamped_np <= 1000.0)
    expected_hu = np.clip(np.asarray(values, dtype=np.float32), -1000.0, 1000.0)
    np.testing.assert_allclose(np.asarray(roundtrip, dtype=np.float32), expected_hu, atol=2e-3)


@given(
    channels=st.sampled_from((1, 2, 4, 8)),
    positions=st.integers(min_value=1, max_value=13),
    entries=st.integers(min_value=2, max_value=9),
    chunk_size=st.sampled_from((1, 2, 5, 4096)),
    source_arithmetic=st.booleans(),
    native_kernels=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(deadline=None, max_examples=32)
def test_vq_quantize_chunk_and_distance_invariance(
    channels: int,
    positions: int,
    entries: int,
    chunk_size: int,
    source_arithmetic: bool,
    native_kernels: bool,
    seed: int,
) -> None:
    """VqAutoencoder.quantize matches chunk_size=1 bitwise across C and kernel modes."""
    mx = _mx()
    rng = np.random.default_rng(seed)
    z_np = rng.integers(-6, 7, size=(1, channels, 1, 1, positions)).astype(np.float32)
    codebook_np = rng.integers(-6, 7, size=(entries, channels)).astype(np.float32)
    # Break exact integer distance ties deterministically for exact NumPy comparison.
    codebook_np += np.arange(entries, dtype=np.float32)[:, None] * 0.01

    vq = VqAutoencoder(
        {"quantize.embedding.weight": mx.array(codebook_np)},
        mx,
        source_arithmetic=source_arithmetic,
        native_kernels=native_kernels,
    )
    z = mx.array(z_np)
    ref_q = vq.quantize(z, chunk_size=1)
    chunked_q = vq.quantize(z, chunk_size=chunk_size)
    mx.eval(ref_q, chunked_q)
    np.testing.assert_array_equal(
        np.asarray(chunked_q, dtype=np.float32),
        np.asarray(ref_q, dtype=np.float32),
    )

    flat = z_np[0].reshape(channels, positions).T
    diff = flat[:, None, :] - codebook_np[None, :, :]
    dists = np.sum(diff * diff, axis=2, dtype=np.float32)
    argmin_idx = np.argmin(dists, axis=1)
    expected = codebook_np[argmin_idx].T.reshape(1, channels, 1, 1, positions)
    np.testing.assert_allclose(np.asarray(chunked_q, dtype=np.float32), expected, atol=1e-5)


@given(
    states=st.lists(st.sampled_from(("absent", "regular", "symlink")), min_size=2, max_size=3),
    fail_step=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(deadline=None, max_examples=24)
def test_atomic_publish_rollback_invariant(
    tmp_path_factory: pytest.TempPathFactory,
    states: list[str],
    fail_step: int,
    seed: int,
) -> None:
    """Failed multi-file publish leaves original files, symlinks, and missing paths intact."""
    root = tmp_path_factory.mktemp(f"pub_{seed}")
    victims: dict[Path, bytes] = {}
    targets: list[Path] = []
    initial_bytes: dict[Path, bytes] = {}
    initial_links: dict[Path, Path] = {}

    for index, kind in enumerate(states):
        path = root / f"role_{index}.nii.gz"
        targets.append(path)
        if kind == "regular":
            payload = f"orig-{seed}-{index}".encode()
            path.write_bytes(payload)
            initial_bytes[path] = payload
        elif kind == "symlink":
            victim = root / f"victim_{index}.bin"
            victim_payload = f"victim-{seed}-{index}".encode()
            victim.write_bytes(victim_payload)
            path.symlink_to(victim)
            victims[victim] = victim_payload
            initial_links[path] = victim

    writes: dict[Path, Callable[[Path], object]] = {
        path: (lambda p, idx=i: p.write_bytes(f"new-{seed}-{idx}".encode()))
        for i, path in enumerate(targets)
    }

    target_fail = ((fail_step - 1) % len(targets)) + 1
    seen_staging_moves = 0
    real_replace = os.replace

    def flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal seen_staging_moves
        if Path(src).parent.name.startswith(".medmlx-staging-"):
            seen_staging_moves += 1
            if seen_staging_moves == target_fail:
                raise OSError("simulated replace failure")
        real_replace(src, dst)

    with patch("os.replace", side_effect=flaky_replace), pytest.raises(OSError):
        publish(writes)

    for index, kind in enumerate(states):
        path = targets[index]
        if kind == "absent":
            assert not path.exists() and not path.is_symlink()
        elif kind == "regular":
            assert not path.is_symlink()
            assert path.read_bytes() == initial_bytes[path]
        elif kind == "symlink":
            assert path.is_symlink()
            assert path.readlink() == initial_links[path]
            assert initial_links[path].read_bytes() == victims[initial_links[path]]

    leftovers = [
        item.name
        for item in root.iterdir()
        if ".medmlx-staging-" in item.name or ".medmlx-backup-" in item.name
    ]
    assert leftovers == []


@given(
    reach=st.integers(min_value=0, max_value=2),
    offset=st.floats(min_value=-150.0, max_value=150.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    margin_mm=st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(deadline=None, max_examples=25)
def test_localization_and_lesion_change_invariants(
    reach: int, offset: float, delta: float, margin_mm: float, seed: int
) -> None:
    """apply_lesion_change cancels constant offset; localize_output bounds blended voxels."""
    rng = np.random.default_rng(seed)
    shape = (8, 8, 8)
    original = rng.uniform(-500.0, 500.0, size=shape).astype(np.float32)
    lesion = np.zeros(shape, dtype=bool)
    lesion[3:5, 3:5, 3:5] = True

    reconstruction = original + np.float32(offset)
    generated = reconstruction + np.where(lesion, np.float32(delta), np.float32(0.0))

    changed, _ = apply_lesion_change(
        original=original,
        generated=generated,
        reconstruction=reconstruction,
        lesion=lesion,
        reach_voxels=reach,
    )
    expected = original + np.where(lesion, np.float32(delta), np.float32(0.0))
    np.testing.assert_allclose(changed, expected, atol=1e-4)

    bbox = (slice(3, 5), slice(3, 5), slice(3, 5))
    localized, meta = localize_output(
        original=original,
        generated=generated,
        bbox=bbox,
        spacing_mm=(1.0, 1.0, 1.0),
        margin_mm=margin_mm,
    )
    assert np.all(np.isfinite(localized))
    np.testing.assert_array_equal(localized[bbox], generated[bbox])

    lo = np.asarray(
        cast(dict[str, object], meta["affected_region"])["start_voxel"], dtype=int
    )
    hi = np.asarray(
        cast(dict[str, object], meta["affected_region"])["stop_voxel_exclusive"], dtype=int
    )
    inside = np.zeros(shape, dtype=bool)
    inside[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
    np.testing.assert_array_equal(localized[~inside], original[~inside])
    lower = np.minimum(original, generated) - np.float32(1e-4)
    upper = np.maximum(original, generated) + np.float32(1e-4)
    assert np.all(localized >= lower)
    assert np.all(localized <= upper)


@given(
    steps=st.sampled_from((2, 4, 5, 10)),
    eps=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
)
@settings(deadline=None, max_examples=20)
def test_ddim_sqrt_clamp_and_dpm_collision_guards(steps: int, eps: float) -> None:
    """DdimSampler clamps eta=1 overshoot and Dpmpp2mSampler avoids duplicate log_snr div-0."""
    mx = _mx()
    # Nearly flat / non-monotonic FP16 schedule triggers 1 - previous - sigma^2 < 0 at eta=1.0.
    total = 100
    base = np.linspace(0.995, 0.995 - eps, total, dtype=np.float16)
    base[total // 2 :] = base[total // 2]
    alphas_ddim = mx.array(base)

    ddim = DdimSampler(alphas_ddim, mx, steps=steps, eta=1.0)
    denoiser = _zero_denoiser(mx)
    uncond_denoiser = _zero_uncond_denoiser(mx)
    cond = mx.zeros((1, 4, 2, 2, 2), dtype=mx.float16)
    context = mx.zeros((1, 2, 4), dtype=mx.float16)
    noise = mx.ones((1, 1, 2, 2, 2), dtype=mx.float16)
    out = ddim(denoiser, context, cond, initial_noise=noise, step_noise=(noise,) * steps)
    mx.eval(out)
    assert bool(mx.all(mx.isfinite(out)).item())

    prepared = ddim.prepare(uncond_denoiser, cond)()
    mx.eval(prepared)
    assert bool(mx.all(mx.isfinite(prepared)).item())

    # Adjacent identical alpha values create duplicate log_snr entries inside DPM-Solver++.
    colliding = np.linspace(0.99, 0.1, total, dtype=np.float32)
    colliding[:] = colliding[0]
    dpm = Dpmpp2mSampler(mx.array(colliding), mx, steps=steps)
    for coeff in dpm.coefficients:
        assert float(cast(int | float, coeff[-1].item())) == 0.0

    cond_f32 = mx.zeros((1, 4, 2, 2, 2), dtype=mx.float32)
    context_f32 = mx.zeros((1, 2, 4), dtype=mx.float32)
    noise_f32 = mx.ones((1, 1, 2, 2, 2), dtype=mx.float32)
    dpm_out = dpm(denoiser, context_f32, cond_f32, initial_noise=noise_f32)
    dpm_prep = dpm.prepare(uncond_denoiser, cond_f32)()
    mx.eval(dpm_out, dpm_prep)
    assert bool(mx.all(mx.isfinite(dpm_out)).item())
    assert bool(mx.all(mx.isfinite(dpm_prep)).item())


def test_vq_autoencoder_multi_slab_nax_bypasses_compile() -> None:
    """Multi-slab NAX VQ convolutions run without triggering mx.eval inside mx.compile."""
    mx = _mx()
    # (1, 16, 40, 256, 256) in FP32 exceeds the 256 MiB NAX slab budget (exact=True)
    # and forces nax_conv3d to split across multiple depth slabs.
    x = mx.zeros((1, 16, 40, 256, 256), dtype=mx.float32)
    weights: dict[str, Array] = {
        "decoder.conv_in.weight": mx.zeros((16, 16, 3, 3, 3), dtype=mx.float32),
        "decoder.conv_in.bias": mx.ones((16,), dtype=mx.float32),
    }
    vq = VqAutoencoder(weights, mx, source_arithmetic=False)
    out = vq.conv(x, "decoder.conv_in")
    mx.eval(out)
    assert tuple(out.shape) == (1, 16, 40, 256, 256)
    assert bool(mx.all(mx.isfinite(out)).item())


def test_nax_disable_env_disables_flash_attention_in_unet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting LESIONDIFFUSION_NAX_CONV=0 disables NAX flash_attention in LdmUnet."""
    from medmlx_core.flash_attention import flash_eligible

    from lesiondiffusion_mlx.mlx_model import NAX_DISABLE_ENV, LdmUnet, UnetConfig

    mx = _mx()
    monkeypatch.setenv(NAX_DISABLE_ENV, "0")
    q = mx.zeros((1, 16, 32), dtype=mx.float16)
    assert not flash_eligible(q, q, 1, mx, disable_env=NAX_DISABLE_ENV)

    weights: dict[str, Array] = {
        "a.to_q.weight": mx.zeros((32, 32), dtype=mx.float16),
        "a.to_k.weight": mx.zeros((32, 32), dtype=mx.float16),
        "a.to_v.weight": mx.zeros((32, 32), dtype=mx.float16),
        "a.to_out.0.weight": mx.zeros((32, 32), dtype=mx.float16),
    }
    unet = LdmUnet(
        weights, mx, UnetConfig(16, 1, (4,)), source_arithmetic=False, fused_attention=True
    )
    out = unet.attention(mx.zeros((1, 8, 32), dtype=mx.float16), None, "a", 1)
    mx.eval(out)
    assert tuple(out.shape) == (1, 8, 32)
    assert bool(mx.all(mx.isfinite(out)).item())
