# Release notes

## 0.4.1

Updates the MLX dependency to [MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5).

## 0.4.0

Adds low-memory slab reconstruction for large CTs, multi-seed mask previewing without inpainting, and stricter NIfTI mask validation.

### Highlights
- **Low-memory reconstruction with `vq_mode="slab"`.** Stages activations in `TMPDIR` or system temp space (requires `inference_mode="conditioned"` and `decoder_mode="reference"`). On M1 Max, a 440×440×248 abdominal CT peaks at 2.81 GB MLX memory (20 diffusion steps) versus 92.4 GB in default mode (200 steps), and `details` records `vq_mode`.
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
- **Reuse loaded weights across draws.** `load_model()` loads weights once and reuses validated geometry and the encoded CT latent across repeated `model.run(...)` calls for different seeds or phenotype prompts.
- **Faster DPM-Solver++ 2M sampling.** Pass `sampler="dpmpp_2m"` and set per-stage counts with `lmnet_diffusion_steps` and `linet_diffusion_steps` (source mode continues to use DDIM).
- **Scaled FP16 decoding on M5-class GPUs.** Set `decoder_mode="scaled_fp16"` on M5-class GPUs with NAX enabled for roughly 0.12 HU average difference (below 0.5 HU max) from the default FP32 decoder.
- **Faster, lower-memory 10-step runs.** On a 160x160x128 crop (M5 Max), a 10-step `dpmpp_2m` generated-mask run takes 3.5 s warm at 2.60 GB peak MLX memory with `scaled_fp16`, versus 4.7 s at 5.19 GB with the default FP32 decoder.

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
