# Release notes

## 0.6.0

Cohort runs now refresh the inputs for each case and report where the lesion was placed and whether its mask passed quality checks. The package now supports MLX 0.33.

### Highlights

- **Use a different CT for each case.** One loaded model accepts a new CT and lesion mask per case. Consecutive cases with the same inputs reuse the prepared CT.
- **See placement and mask quality.** `details` records whether the box fits inside the organ and whether the generated mask passed its size check.

### Fixes

- **Return memory after each run.** The memory used to decode the CT goes back to macOS when a run finishes.

## 0.5.1

Reuses CT preparation across matching MedMLX cohort cases and adds Python 3.14 support.

### Highlights
- **Cohorts.** Cases that share a CT, masks and settings reuse CT preparation.
- **Python 3.14 support.** Installs on Python 3.13 and 3.14.

### Fixes
- **Problems reported before loading.** Invalid lesion requests are caught before the models load.
- **Cache limit setting now applies.** Runs follow `MEDMLX_MLX_CACHE_LIMIT_MB` and keep any stricter limit you already set.

### Upgrade notes
- Requires [`medmlx-core` 0.3.10](https://github.com/MedMLX/medmlx/releases/tag/core-v0.3.10).

## 0.5.0

Runs large CT scans within the memory of a 16 GB Mac by default and adds a fast sampling preset.

### Highlights
- **Large scans fit by default.** The new default `vq_mode="auto"` decodes in axial slabs whenever the whole volume would not fit in GPU memory. A 440×440×248 abdominal CT now peaks at 8.2 GB instead of 93 GB, and slab decoding no longer writes temporary files to disk.
- **`preset="fast"`.** Samples with DPM-Solver++ in 10 steps per stage (5 with a supplied lesion mask). A generated lesion on a 160×160×128 crop takes about 5 s instead of 52 s with the default 200 steps on an M5 Max. See the [technical notes](https://github.com/MedMLX/lesiondiffusion-mlx/blob/v0.5.0/docs/technical.md).

### Fixes
- **Oversized boxes and lesions are reported.** A box larger than the mask crop, or a lesion larger than the inpainting crop, raises `InvalidInputError` with the limit and the size received.

### Upgrade notes
- **`vq_mode` defaults to `"auto"`.** Volumes that fit decode whole, as before. Pass `vq_mode="whole"` to keep whole-volume decoding on larger scans.
- **`lmnet_diffusion_steps` needs a generated mask.** Passing it with `lesion_mask_path` raises `InvalidInputError`, since LMNet does not run.
- **`schema_version` removed.** `generation_spec` and `output_validation` no longer include it.
- Requires [`medmlx-core` 0.3.8](https://github.com/MedMLX/medmlx/releases/tag/core-v0.3.8). Works with any MLX 0.32 release from 0.32.5 instead of only 0.32.5.

## 0.4.1

Updates the MLX dependency to [MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5).

## 0.4.0

Adds low-memory slab reconstruction for large CTs, multi-seed mask previewing without inpainting, and stricter NIfTI mask validation.

### Highlights
- **Low-memory reconstruction with `vq_mode="slab"`.** On an M1 Max, a 440×440×248 abdominal CT peaks at 2.81 GB of MLX memory with 20 diffusion steps, against 92.4 GB in default mode with 200 steps. Slab mode needs `inference_mode="conditioned"` and `decoder_mode="reference"` and stages activations in the system temp folder.
- **Preview multiple lesion masks without inpainting.** `draw_lesion_masks` generates LMNet masks across seeds matching `run`'s `mask` output for that seed and box center. Pass a chosen mask back via `lesion_mask_path`.

```python
from lesiondiffusion_mlx import draw_lesion_masks

masks = draw_lesion_masks(
    image_path="ct.nii.gz", organ_mask_path="liver.nii.gz", organ="liver",
    lesion_type="tumor", bbox_size_mm=[30, 30, 20],
    bbox_center_voxel=[80, 80, 64], seeds=[1, 2, 3],
)
```

### Upgrade notes
- **Stricter mask validation and unit conversion.** Organ, anatomy, and lesion masks must be 3D real-valued NIfTI-1 or NIfTI-2 files. Non-NIfTI formats, 2D volumes, complex or boolean data, and unknown spatial unit codes now raise `InvalidInputError`; meter and micron headers convert to millimeters.
- Requires `medmlx-core[nifti]>=0.3.2,<0.4`.

## 0.3.0

Adds reusable multi-draw sessions via `load_model()`, fast DPM-Solver++ 2M sampling with scaled FP16 decoding, and `medmlx-core` result alignment.

### Highlights
- **Reuse CT preparation.** `load_model()` reuses geometry and the encoded CT for repeated draws on the same inputs. Each draw reloads the inpainting and decoding weights.
- **Faster DPM-Solver++ 2M sampling.** Pass `sampler="dpmpp_2m"` and set per-stage counts with `lmnet_diffusion_steps` and `linet_diffusion_steps` (source mode continues to use DDIM).
- **Scaled FP16 decoding on M5-class GPUs.** Set `decoder_mode="scaled_fp16"` on M5-class GPUs with NAX enabled for roughly 0.12 HU average difference (below 0.5 HU max) from the default FP32 decoder.

### Performance

| 10-step `dpmpp_2m` generated-mask run, 160×160×128 crop, M5 Max | FP32 decoder (default) | `scaled_fp16` |
| --- | ---: | ---: |
| Warm time | 4.7 s | 3.5 s |
| Peak MLX memory | 5.19 GB | 2.60 GB |

### Fixes
- **Restore previous outputs if publishing fails.** Existing files are restored if publishing new run outputs fails partway.

### Upgrade notes
- **Updated `run` import, return type, and output keys.** `run` now returns the shared `medmlx-core` result with `artifacts` metadata. In `outputs`, `raw_synthetic_image` is also renamed to `raw_image`, along with the updates below:

```diff
-from lesiondiffusion_mlx.medmlx import run
+from lesiondiffusion_mlx import run
 result = run(image_path="ct.nii.gz", organ_mask_path="liver.nii.gz", output_dir="out", organ="liver", lesion_type="tumor")
-print(result["outputs"]["synthetic_image"], result["outputs"]["target_mask"])
+print(result["outputs"]["image"], result["outputs"]["mask"])
```

- Requires `medmlx-core>=0.3,<0.4`.

## 0.2.8

Adds lesion-only output blending to preserve the original CT outside the lesion neighborhood and fixes FP16 decoding overflow in conditioned mode.

### Highlights
- **Preserve the input CT outside the lesion.** Set `output_region="lesion"` to apply the generated-minus-source VQ difference only within 33 voxels of the lesion on each axis, avoiding the source reconstruction shift seen in box mode.

### Fixes
- **Prevent FP16 decoding overflow in conditioned mode.** Conditioned inference now decodes the VQ latent in FP32. Source mode stays in FP16 and reports a clear error if decoding produces non-finite values.
