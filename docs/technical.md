# Technical notes

These notes cover what the speed and memory options change, how much they
save and how the MLX pipeline compares with upstream LesionDiffusion. The
[README](https://github.com/MedMLX/lesiondiffusion-mlx/blob/main/README.md)
covers usage.

## Option summary

| Option | What it saves | What changes in the output |
| --- | --- | --- |
| `preset="fast"` or `sampler="dpmpp_2m"` | Median cold call 52.19 s (DDIM200) → 4.77 s (DPM10) | A different lesion than DDIM produces for the same seed |
| `decoder_mode="scaled_fp16"` (M5 or later) | Peak MLX 5.19 → 2.60 GB; DPM10 cold call 4.77 → 3.83 s | Lesion HU differs from the FP32 decoder by at most 0.48 HU; masks identical |
| `vq_mode="slab"` (`"auto"` selects it when needed) | Full abdominal CT peak 93.3 → 8.16 GB | 62.3 → 82.7 s; rounding-level CT differences on large grids |

The default call reproduces the upstream configuration: stochastic 200-step
DDIM with eta 1 and an FP32 decoder.

## Precision by stage

| Stage | Conditioned mode |
| --- | --- |
| LMNet (lesion mask) | FP32 |
| VQ encoder | FP16 |
| LINet (CT inpainting) | FP16 |
| VQ decoder | FP32, or scaled FP16 with `decoder_mode="scaled_fp16"` |

The reference decoder stays in FP32 because its upsampling activations can
exceed the FP16 range. Source mode keeps the upstream arithmetic.

## Measurement setup

| Measurements | Mac | macOS | MLX | medmlx-core |
| --- | --- | --- | --- | --- |
| Sampler, decoder and cache studies | M5 Max, 128 GiB | 27.2 | 0.32.4 | 0.2.6 |
| Stage peaks | M1 Max, 64 GB | 27.2.1 | 0.32.4 | 0.3.0 |
| Slab VQ | M5 Max, 128 GiB | 27.2 | 0.32.5 | 0.3.6 |

All runs used Python 3.13.17 and the released EMA weights.

- **Reference workload:** AMOS case 0008, RAS 160×160×128 at 1 mm, liver
  tumor, seed 23, conditioned inference. Generated-mask runs use a
  30×30×20 mm box centered at voxel (80, 80, 64).
- **Timing:** each time is a complete `run` call, including model loading,
  compilation, sampling, both decodes and NIfTI writing. Cold calls include
  graph compilation. Warm calls still recreate the models, as the public API
  does. Comparisons alternate baseline and candidate in fresh processes.
- **Memory:** peak MLX memory is the maximum active allocation from
  `mx.get_peak_memory()` in decimal GB. It excludes MLX's free-buffer cache,
  host preprocessing and other applications. Process footprint is a separate,
  interval-sampled physical-memory metric.
- **Tools:** `benchmarks/pipeline.py` runs the public pipeline on real NIfTI
  inputs. `--capture-components` saves the LMNet scores, reference box and
  selected component for every QC attempt (`lmnet-qc-attempt-N.safetensors`)
  and the padded mask passed to LINet (`linet-lesion-mask.safetensors`).
  Capture adds synchronization and I/O, so capture runs are kept apart from
  timing runs. `attention.py`, `vq.py`, `components.py` and `sampling.py`
  compare single components.

## Peak memory

On the reference workload with 200 diffusion steps, conditioned inference
peaks at 5.36 GB and source inference at 3.09 GB on an M5 Max. Without NAX
convolutions the conditioned run peaks at 7.58 GB (M1 Max, or M5 Max with
`LESIONDIFFUSION_NAX_CONV=0`).

The VQ decoder sets the peak. Stage peaks on the M1 Max (DDIM20,
`output_region="full"`, 1 GiB free-cache cap):

| RAS grid | LMNet | VQ encoder | LINet sampling | VQ decoder |
| --- | ---: | ---: | ---: | ---: |
| 160×160×128 | 2.78 GB | 3.79 GB | 2.00 GB | 7.58 GB |
| 240×240×160 | 2.78 GB | 10.64 GB | 2.01 GB | 21.29 GB |
| 288×288×192 | 2.78 GB | 18.38 GB | 2.02 GB | 36.77 GB |

The decoder peak grows by about 2.31 GB per million voxels. The two larger
crops come from one abdominal contrast CT, with box centers (121, 120, 87) and
(169, 144, 119). On a full 440×440×248 abdominal grid, a single 96-channel
FP32 activation occupies 18.4 GB, and whole-volume VQ peaked at 93.3 GB on an
M5 Max.

### VQ mode selection

`vq_mode="auto"` estimates the whole-volume VQ peak on the padded 1 mm grid as
five 96-channel activations with NAX and six without it, at four bytes per
value (two in source mode or with `scaled_fp16`). It runs whole-volume VQ when
the estimate fits `max_recommended_working_set_size` from `mx.device_info()`,
and slab VQ otherwise. `details["vq_selection"]` records the estimate and the
working set.

Slab VQ requires `inference_mode="conditioned"` and
`decoder_mode="reference"`. When the estimate does not fit and slab VQ is
unavailable, the run stops with an error that suggests conditioned reference
decoding, a smaller crop or `vq_mode="whole"`. Explicit `"whole"` and `"slab"`
are used as given.

### Slab VQ

Slab VQ runs the same layers and codebook search as whole-volume VQ, without
temporary files, and never builds a full-resolution 96-channel feature map.

- Half-resolution layers run on whole arrays.
- Each full-resolution layer produces axial planes on demand. A convolution
  reads the depth planes its kernel needs from its input's rolling window, and
  each window keeps only the planes a later reader will revisit.
- Slabs hold about 2,097,152 voxels. The decoder reuses the first slab after
  upsampling or a completed residual block when it fits within 1 GiB and one
  sixteenth of the remaining MLX memory budget.
- GroupNorm statistics accumulate over the streamed planes in the same
  16,384-value chunks, centering and merge order as the medmlx-core native
  GroupNorm kernel. Each statistic matches the whole-volume value exactly
  when whole-volume VQ uses that kernel.
- The padded grid must hold fewer than 715,827,883 voxels.
- The file runner caps the free MLX cache at 1 GiB and restores the caller's
  limit afterward.

### Slab VQ measurements

Slab VQ cuts the peak on a full abdominal CT from 93.3 GB to 8.16 GB and adds
about a third to the run time. On the reference crop it writes bit-identical
outputs. On the full CT, whole-volume VQ falls back from the native GroupNorm
kernel, so the two modes differ by floating-point rounding.

| RAS grid | VQ mode | Peak MLX | Wall time | Output vs whole |
| --- | --- | ---: | ---: | --- |
| 160×160×128 | whole | 5.36 GB | 6.7 s | reference |
| 160×160×128 | slab | 5.10 GB | 10.4 s | bit-identical |
| 440×440×248 | whole | 93.3 GB | 62.3 s | reference |
| 440×440×248 | slab | 8.16 GB | 82.7 s | rounding (below) |

Runs used DDIM20, `output_region="full"` and the 30×30×20 mm liver tumor box.
The full CT is the original 512×512×99 abdominal CT and liver annotation,
standardized by `run` to RAS 440×440×248 with the box at (321, 198, 175).

- **160×160×128:** CT arrays, lesion and organ masks and affines were
  bit-identical. VQ encode and decode alone were also bit-identical on the
  240×240×160 crop, where slab decoding peaked at 5.57 GB against 12.16 GB.
- **440×440×248, why outputs differ:** a 96-channel GroupNorm group here
  exceeds 2^24 values and is not a multiple of 16,384, so whole-volume VQ
  cannot use the native kernel.
- **Latents:** FP16 encoder latents differed by at most 0.0083 (mean magnitude
  0.49). Decoding the same latent in both modes differed by at most
  1.1×10⁻⁴ on the normalized scale.
- **Written CT:** where a latent lies near two codebook entries, the rounding
  selects a different entry. Outside the lesion, 13,756 of 48.0 million voxels
  differed by more than 10 HU (maximum 188 HU, mean 0.08 HU). Inside the
  7,614-voxel lesion the maximum difference was 5.6 HU. Lesion and organ
  masks were identical.

## Fast sampling

`sampler="dpmpp_2m"` selects deterministic DPM-Solver++ 2M with exactly the
requested number of denoiser calls per stage. `preset="fast"` sets it with 10
steps, or 5 with a supplied lesion mask. `lmnet_diffusion_steps` and
`linet_diffusion_steps` override the shared `diffusion_steps`.

```python
from lesiondiffusion_mlx import run

result = run(
    image_path="ct.nii.gz",
    organ_mask_path="liver.nii.gz",
    output_dir="generated",
    organ="liver",
    lesion_type="tumor",
    bbox_size_mm=(30, 30, 20),
    placement="inside_parenchyma",
    sampler="dpmpp_2m",
    diffusion_steps=10,
    decoder_mode="scaled_fp16",
    output_region="lesion",
)
```

### Sampler study

Two AMOS CT subjects, five matched seed, box-size and location conditions
each, every condition run with DDIM200, DPM25 and DPM10 (30 runs, FP32
decoder, no component capture). The ten conditions are repeated observations
within two subjects.

| Method | Median cold time (range) | Peak MLX |
| --- | ---: | ---: |
| DDIM200 | 52.19 s (49.43–56.19) | 5.19 GB |
| DPM25 | 8.38 s (7.67–8.71) | 5.19 GB |
| DPM10 | 4.77 s (4.51–5.10) | 5.19 GB |
| DPM10, scaled FP16 decoder, deferred loading | 3.83 s (3.67–4.04) | 2.60 GB |

The median matched DDIM200/DPM10 time ratio was 11.01 with the FP32 decoder
and 13.78 with the scaled decoder. The scaled-decoder row was measured
separately on the same ten conditions.

**DPM25 vs DPM10.** The two schedules agree closely: median mask Dice 0.9864
(range 0.9363–0.9938), median centroid separation 0.066 mm (maximum
0.831 mm), pooled bidirectional HD95 at most 2 mm and median CT RMSE 5.76 HU
within the union of their lesion masks. This is agreement between DPM
schedules. It says nothing about agreement with DDIM or about realism.

**DDIM vs DPM.** LMNet generates the lesion mask, then LINet synthesizes CT
conditioned on that mask. For thresholds 0.9 through 0.3, component selection
keeps the largest face-connected component and picks the threshold whose
volume is closest to the requested box. The sampler therefore changes the
mask LINet receives.

| Measure | DDIM200 | DPM25 | DPM10 |
| --- | ---: | ---: | ---: |
| Volume, one condition | 4.443 mL | 2.693 mL | 2.786 mL |
| Sphericity, one condition | 0.694 | 0.547 | 0.565 |
| Median raw components at the selected threshold | 1 | 81.5 | 115 |
| Median retained fraction of thresholded foreground | 100% | 96.20% | 94.37% |
| Median fixed-ROI mean-HU change | -11.00 HU | -9.06 HU | -10.06 HU |
| Median lesion-to-background CNR | 2.76 | 3.03 | 3.14 |
| Median boundary-shell (1–5 mm) mean absolute change | 3.04 HU | 3.93 HU | 3.90 HU |
| Maximum change outside the lesion mask | 56.08 HU | 65.07 HU | 59.65 HU |

- Every saved mask was one face-connected component, and every case had
  exactly one raw component of at least 50 mm³. The extra DPM components were
  small islands, totaling at most 1.481 mL (DPM25) and 1.730 mL (DPM10). In
  the seed-25 condition, DPM25 and DPM10 retained 71.69% and 70.19% of
  foreground.
- All DPM conditions selected threshold 0.3; DDIM selected 0.3–0.7. LMNet
  scores are not calibrated probabilities. At a fixed 0.5 cutoff, DPM25/DPM10
  median component counts fell to 3/4, raw DPM25/DPM10 Dice was 0.9859 and
  raw DDIM/DPM10 Dice was 0.5775. The geometric difference from DDIM is
  present before component selection.
- The fixed ROI is the requested box intersected with the input liver. CNR
  uses a common liver background 3–10 mm outside the union of the generated
  masks. Per-condition contrast changes varied in direction.
- All 30 volumes were finite and bitwise unchanged beyond the lesion's
  33-voxel per-axis neighborhood.
- A prompt-free nnU-Net liver model (Dataset003_Liver fold 0, eight-flip
  augmentation) was run on the first subject's original CT and seed-26
  outputs, with no mask or box prompt. Within the fixed ROI, its cancer-label Dice against the intended mask was
  0.827/0.707/0.757 (DDIM200/DPM25/DPM10), with predicted volumes
  5.343/1.780/2.904 mL. It labeled no cancer in the original CT. No manual
  lesion annotations were available.

### Solver reference

The solver follows Diffusers 0.42.1 at revision
`2a1433913c7044f34fa4767dd84b28bba0bb0ecf`: epsilon prediction, second-order
midpoint updates, rounded linspace timesteps, no thresholding and terminal
sigma zero. Solver state and history are FP32, including promoted LINet noise
predictions. The terminal update uses the finite first-order x0 limit.
`benchmarks/record_dpm_reference.py` records Torch CPU fixtures covering both
networks' alpha curves, masked and unmasked trajectories, and 4, 8 and 25
steps. Diffusers is not a runtime dependency.

## Scaled FP16 decoder

`decoder_mode="scaled_fp16"` needs NAX (M5 or later). It keeps FP32 codebook
selection and then runs the decoder in half precision. Upsampling and the
following residual branches are scaled before half storage, and normalization
of scaled inputs uses a matching scaled epsilon. This avoids the known
75,000-range overflow without clipping. LINet loads after VQ encoding
finishes, and decoder weights load after LINet is released.

### Speed and memory

Reference workload, five warm calls (three for the scaled rows):

| Mask | Sampler | Decoder | Cold | Warm median | Peak MLX |
| --- | --- | --- | ---: | ---: | ---: |
| Generated | DDIM200 | FP32 | 55.01 s | — | 5.19 GB |
| Generated | DPM25 | FP32 | 8.70 s | — | 5.19 GB |
| Generated | DPM10 | FP32 | 4.57 s | 4.70 s | 5.19 GB |
| Generated | DPM10 | scaled FP16 | 3.63 s | 3.52 s | 2.60 GB |
| Supplied | DDIM200 | FP32 | 41.66 s | — | 5.19 GB |
| Supplied | DPM5 | FP32 | 2.98 s | 2.97 s | 5.19 GB |
| Supplied | DPM5 | scaled FP16 | 2.18 s | 2.01 s | 2.60 GB |

The 55.01 s DDIM200 run included component capture; the capture-free sampler
study measured 52.19 s. Scaled warm ranges were 3.50–3.53 s (generated) and
2.00–2.03 s (supplied).

Half precision gives the speedup, and deferred loading lowers the peak
further. One process, one warmup and three timed calls per configuration, order
rotated between rounds:

| Decoder | Loading | Warm median | Peak MLX |
| --- | --- | ---: | ---: |
| FP32 | Eager | 4.896 s | 5.186 GB |
| FP32 | Deferred | 4.897 s | 5.186 GB |
| Scaled FP16 | Eager | 3.983 s | 3.301 GB |
| Scaled FP16 | Deferred | 4.035 s | 2.604 GB |

Releasing LINet and its sampler drops active allocation from 746.8 MB before
sampling to 36.2 MB.

### Free-buffer cache cap

Peak MLX memory counts live arrays only. Freed buffers stay in MLX's cache,
so process memory can be far higher: with the default cache limit, the scaled
decoder's process footprint peaked at 11.124 GB against a 2.604 GB active
peak. Scaled-decoder runs therefore cap the free cache at 4 GiB during
generation with
[`mlx.core.set_cache_limit`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_cache_limit.html).
The cap keeps a tighter caller limit and restores the previous limit on
return or failure.

| Cache limit | Process footprint peak | Warm median |
| --- | ---: | ---: |
| MLX default | 11.124 GB | 3.606 s |
| 4 GiB | 6.907 GB | 3.491 s |

Every saved array and affine was identical at the default limit and at 4, 2,
1 and 0 GiB across 23 calls. Lower caps saved more memory and were slower.
Through the public `run` with no external cache setting, generated DPM10
peaked at 6.907 GB process footprint and supplied-mask DPM5 at 6.896 GB.

### Accuracy

Masks, affines and codebook selections match the FP32 decoder exactly, every
output is finite, and voxels beyond the permitted region are unchanged.
Across the ten DPM10 conditions of the sampler study, lesion MAE was
0.1137–0.1163 HU.

| Absolute error, worst condition | Lesion | Permitted region |
| --- | ---: | ---: |
| P95 | 0.277 HU | 0.316 HU |
| P99 | 0.345 HU | 0.382 HU |
| P99.9 | 0.441 HU | 2.200 HU |
| Maximum | 0.479 HU | 3.852 HU |

The largest error was outside the lesion in a high-attenuation voxel (input
544.632 HU, FP32 544.686 HU, scaled 548.538 HU), 32.98 mm from the lesion.
Above 0.8 normalized units the HU transform has a slope of 4000 HU per unit,
six times its slope between -200 and 200 HU, so dense voxels amplify decoder
rounding.

Intermediate captures of the first condition and the worst condition found
all 88 stored tensors finite. The largest recorded activation was 11,808,
below the FP16 limit of 65,504. Casting the selected FP32 latents to half
turned no nonzero value into zero across 6,553,600 elements. Native tests
cover a 75,000-valued FP32 branch scaled before half storage and residual
addition.

## Implementation notes

- **Compiled DDIM step:** conditioned inference compiles input construction,
  the denoiser and the update into one step. Random draws stay outside the
  compiled graph: one initial draw and one per step, also when eta is zero.
  Each step evaluates before the next to bound activation memory.
- **Denoiser binding:** each binding evaluates the fixed text projection and
  cross-attention keys and values once and assumes fixed weights and dtype.
  Bindings are rebuilt for each request.
- **NAX attention:** on M5 and later, FP16 self-attention uses 32-wide NAX
  heads. Q/K products, online softmax state and output accumulation are FP32;
  probabilities and the output round to FP16. Short contexts use padded MLX
  SDPA. `LESIONDIFFUSION_NAX_CONV=0` disables NAX convolution and NAX
  attention.
- **VQ search:** four-channel native search keeps each position's best
  distance and first matching index in a SIMD group without building the
  position-by-codebook distance matrix. It preserves dtype rounding and the
  source's `z + (selected - z)` expression and caches codebook norms per
  codebook array. Other configurations use chunked lookup.
- **Weight loading:** MLX 0.32.4 reads the safetensors header and loads tensors
  lazily, so filtering stages before evaluation skips unrelated weights.

## Upstream comparison

Upstream inference passes the whole preprocessed CT to the FP16 VQ encoder.
LMNet processes a 64×152×152 window around each box. LINet samples 64×64×64
latent windows (128×128×128 CT) and inserts them into the full latent.
`split_quantize=True` searches the codebook in four pieces and decodes the
whole quantized volume on one CUDA device. Sources:
[LINet configuration](https://github.com/HengruiTianSJTU/LesionDiffusion/blob/880736e2b8a4d9becdb6594da7f8af6db19d04d1/pipeline/configs/diffusion/lesiondiffusion_test.yaml),
[sampling and latent replacement](https://github.com/HengruiTianSJTU/LesionDiffusion/blob/880736e2b8a4d9becdb6594da7f8af6db19d04d1/pipeline/ldm/models/diffusion/ddpm.py#L2662-L2896),
[VQ decode](https://github.com/HengruiTianSJTU/LesionDiffusion/blob/880736e2b8a4d9becdb6594da7f8af6db19d04d1/pipeline/ldm/models/autoencoder.py#L398-L453).

The upstream v2 writer maps the whole decoded CT back to HU and writes the VQ
reconstruction outside the lesion. The intensity transform covers -1000 to
1000 HU and its inverse clips to that range, so bone above 1000 HU and air
below -1000 HU are lost. In MLX, `output_region="full"` and
`raw_synthetic_ct.nii.gz` match that whole-volume behavior. `"lesion"` keeps
the input outside its changed region, and `"box"` keeps it outside the box
and its feather. Sources:
[output writer](https://github.com/HengruiTianSJTU/LesionDiffusion/blob/880736e2b8a4d9becdb6594da7f8af6db19d04d1/pipeline/inference/models.py#L310-L323),
[v2 inference wrapper](https://github.com/HengruiTianSJTU/LesionDiffusion/blob/880736e2b8a4d9becdb6594da7f8af6db19d04d1/pipeline/inference/models.py#L631-L678).

## Correctness

- **Original implementation:** the 200-step generated-mask workload wrote
  identical synthetic CT, raw reconstruction, lesion and organ masks, affines
  and final RNG state. This covers one case and seed. Compiled arithmetic and
  native FP16 attention can change intermediate values on other trajectories.
- **Previous release (0.4.1):** the default call on the reference workload
  writes the same CT and masks. On a 184×184×52 contrast abdominal crop with
  `output_region="lesion"`, masks are identical and the CT differs by at most
  4.3 HU in 32 voxels.
- **Attention:** tests compare against FP64 softmax, with a 2e-5 absolute
  bound for FP32 and 2e-3 absolute and relative for FP16.
- **VQ selection:** selection and straight-through values must agree exactly,
  including ties and strided batches.
- **Compositing:** the original CT is kept outside the lesion's 33-voxel
  neighborhood, and finite checks run on the sampled latent and the outputs.

## Rejected candidates

A LINet Metal System Trace showed 99.079% GPU activity with no idle gap of
1 ms or more. The CPU queued work ahead of the GPU. Shader timings and bandwidth counters
were unavailable, so compute and bandwidth limits remain unseparated.

| Candidate | Finding | Kept instead |
| --- | --- | --- |
| Batch-two FP32 decoding | 1.155 vs 1.154 s; peak 10.25 vs 5.18 GB | Sequential decoding |
| Smaller NAX row tiles | Exact outputs, about 4% slower on LINet | Existing tiles |
| Two-input skip packing and projection | Exact outputs, lower footprint, no throughput gain | Concatenation |
| Longer evaluation cadence, asynchronous sampling | No gain on the production path; some runs slower | Every-step evaluation |
| Selective safetensors loading | MLX already reads only evaluated tensors | Native loading |
| FP16 LMNet | 14 mask voxels changed (Dice 0.998612) | FP32 LMNet |
| BF16 LMNet | 92 mask voxels changed (Dice 0.990868) | FP32 LMNet |
| Fewer DDIM steps | Different lesions (table below) | 200 steps or DPM |

DDIM with fewer steps changes the generated lesion against the 200-step
result. The upstream schedule can run more steps than requested:

| Requested steps | Actual steps | Mask Dice | Volume change | Centroid displacement |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 25 | 0.5871 | +40.88% | 5.557 mm |
| 50 | 50 | 0.5435 | +8.88% | 5.068 mm |
| 75 | 77 | 0.5887 | +44.73% | 5.559 mm |
| 100 | 100 | 0.5696 | +15.36% | 5.030 mm |
| 150 | 167 | 0.8678 | +8.90% | 1.040 mm |
