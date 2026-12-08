# Proven and Property-Tested Invariants

`lesiondiffusion-mlx` pairs formal Z3 SMT-LIB 2 checks in [`tests/proofs/`](../tests/proofs/) with Hypothesis property tests in [`tests/test_invariants.py`](../tests/test_invariants.py).

## Z3 SMT-LIB Proofs

Every `.smt2` proof asserts the negation of its safety property so `unsat` establishes the invariant across the full domain within fast decidable logics (`QF_LIA` and `QF_LRA`, run with `z3 -T:15 -smt2`). Multi-dimensional indexing invariants avoid unfactored `NIA` products via the 2-variable stride lemma.

### [`tests/proofs/vq_shapes.smt2`](../tests/proofs/vq_shapes.smt2) (`QF_LIA`)

1. **Even padding and VQ factor-2 roundtrip**: Padding any axis `raw_d >= 1` by `raw_d mod 2` gives an even extent `d_in >= raw_d` such that `d_lat = d_in // 2 >= 1` and `2 * d_lat == d_in`.
2. **`lesion_box` even widening and `bbox_slices` roundtrip**: Widening `[p_min, p_max]` inside an even volume `[0, d_in)` to `low = 2 * (p_min // 2)` and `high = 2 * ((p_max + 2) // 2)` yields non-empty even bounds `0 <= low <= p_min < p_max < high <= d_in` whose center and half-width reconstruct `[low, high)` exactly.
3. **`LINet` 128-voxel latent crop**: Clamping a 128-voxel crop window around any `mid` inside `[0, d_in)` (`d_in >= 128`, even) produces valid image bounds `[crop_start, crop_stop)` inside `[0, d_in]` whose half-resolution latent slice spans `[0, d_lat]` with exact length `64`.
4. **Two-variable stride injectivity and bounds**: Flattening `(i, j)` with `0 <= j < S` via `i * S + j` is injective on valid `(i, j)` pairs and remains within `[0, N * S)`.

### [`tests/proofs/sampling_schedule.smt2`](../tests/proofs/sampling_schedule.smt2) (`QF_LIA`, `QF_LRA`)

1. **Uniform DDIM schedule bounds (`lesion_diffusion_timesteps`)**: Positions advancing by `stride >= 1` up to `last_pos` with `last_pos + 1 < total` produce strictly increasing indices `ts = pos + 1` in `[1, total - 1]`.
2. **DDIM sqrt-clamp guard (`DdimSampler`)**: Clamping `1 - previous - sigma_sq` at `0.0` guarantees a non-negative radicand even under `eta = 1.0` floating-point overshoot, while equaling the un-clamped radicand whenever `sigma_sq <= 1 - previous`.
3. **DPM-Solver++ timestep collision guard (`Dpmpp2mSampler`)**: When adjacent schedule entries share `log_snr_curr == log_snr_prev`, replacing zero denominator `denom` with `safe_denom = 1.0` and zeroing the second-order `history` coefficient keeps `safe_denom != 0` and reduces the step to its linear first-order term.

### [`tests/proofs/slab_vq.smt2`](../tests/proofs/slab_vq.smt2) (`QF_LIA`)

1. **Slab halo and crop partition**: For `depth >= 1` and `step >= 1`, each slab `[start, stop)` padded to `[max(0, start - 1), min(depth, stop + 1))` contains a valid non-empty relative crop `[start - lo, stop - lo)` of exact length `stop - start`.
2. **Slab stride-2 downsample indexing**: Reading `[2 * start, min(2 * d_out, 2 * stop + 1))` and zero-padding by `pad_end` in `{0, 1}` yields length `2 * (stop - start) + 1`, so a valid 3-tap stride-2 convolution produces exact output count `stop - start`.
3. **Slab stride-2 upsample indexing**: Upsampling the halo `[lo, hi)` by `2` maps the crop `[2 * (start - lo), 2 * (stop - lo))` inside `[0, 2 * (hi - lo))` with exact length `2 * (stop - start)`.
4. **Even GroupNorm partition**: Splitting a channel count `channels` into `num_groups` evenly (`channels mod num_groups == 0`) assigns `channels // num_groups >= 1` channels to every group with zero remainder.

## Hypothesis Property Tests

[`tests/test_invariants.py`](../tests/test_invariants.py) exercises the executable MLX and NumPy contracts:

- **Conditioned FP32 decode & CT windowing**: `SourceLayers.norm_silu_conv` remains finite in FP32 above float16 max (`65504`), while `piecewise_ct(..., inverse=True)` bounds outputs to `[-1000, 1000]` and round-trips normalized CT intensities.
- **VQ quantization chunk invariance**: `VqAutoencoder.quantize` matches `chunk_size=1` bitwise across chunk sizes, channel widths (`1, 2, 4, 8`), `native_kernels`, and `source_arithmetic` modes, and matches exact squared-distance nearest neighbors.
- **Atomic multi-file publication**: `medmlx_core.files.publish` preserves regular files, symlinks, symlink targets, and initially absent destinations when any intermediate `os.replace` fails, leaving no staging/backup debris.
- **Localization and lesion delta invariants**: `apply_lesion_change` cancels constant encoder/decoder reconstruction offsets within the Chebyshev reach while keeping voxels outside reach bitwise identical; `localize_output` keeps generated values inside `bbox`, original float32 values outside the margin region, and monotonic bounded blends across `margin_mm`.
- **Sampler numerical safety**: `DdimSampler` (`__call__` and `prepare`) never emits `NaN` or `Inf` under `eta=1.0` overshoot schedules, and `Dpmpp2mSampler` handles colliding timesteps with `history == 0.0` and finite trajectories.
