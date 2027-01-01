<div align="center">

# LesionDiffusion

Add synthetic lesions to CT scans and control their location, size and appearance.

[![PyPI](https://img.shields.io/pypi/v/lesiondiffusion-mlx)](https://pypi.org/project/lesiondiffusion-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/lesiondiffusion-mlx)](https://pypi.org/project/lesiondiffusion-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/lesiondiffusion-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/lesiondiffusion-mlx/blob/v0.5.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/lesiondiffusion-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/lesiondiffusion-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/lesiondiffusion-mlx/main/docs/showcase.png" alt="Liver, kidney, lung and bladder CT with the target site boxed, and a close-up of each generated lesion" width="100%"></a>

<sub>Source CT from [KiTS23](https://kits-challenge.org/kits23/), CC BY-NC-SA 4.0, and [LUNA16](https://zenodo.org/records/3723295), CC BY 4.0.</sub>

[Model guide](https://medmlx.org/models/lesiondiffusion-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/lesiondiffusion-mlx) · [Original model](https://github.com/HengruiTianSJTU/LesionDiffusion)

</div>

| Input | Output |
| :--- | :--- |
| CT + aligned binary organ mask | Synthetic CT and lesion mask |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `lesiondiffusion`, conditioned mode (default) | 1.7 GB | 5.36 GB | M5 Max, 160×160×128, 1 mm RAS crop, 200 diffusion steps |
| `lesiondiffusion`, conditioned mode (default) | 1.7 GB | 7.58 GB | M1 Max (64 GB), 160×160×128, 1 mm RAS crop, 200 diffusion steps |
| `lesiondiffusion`, source mode | 1.7 GB | 3.09 GB | M5 Max, 160×160×128, 1 mm RAS crop, 200 diffusion steps |
| `lesiondiffusion`, conditioned with `vq_mode="whole"` | 1.7 GB | 93.3 GB | M5 Max, 440×440×248, 1 mm RAS from a 512×512×99 abdominal CT, 20 diffusion steps |
| `lesiondiffusion`, conditioned with `vq_mode="slab"` | 1.7 GB | 8.16 GB | M5 Max, 440×440×248, 1 mm RAS from a 512×512×99 abdominal CT, 20 diffusion steps |

The default `vq_mode="auto"` processes the whole volume when it fits the Mac's Metal working set and streams it in axial slabs otherwise, as in the 440×440×248 `"slab"` row.

The [technical notes](https://github.com/MedMLX/lesiondiffusion-mlx/blob/main/docs/technical.md)
give the precision of each network in these measurements.

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "lesiondiffusion-mlx>=0.5.1"
```

## Run

```python
from lesiondiffusion_mlx import run

result = run(
    image_path="ct_1mm_ras.nii.gz",
    organ_mask_path="liver_mask.nii.gz",
    output_dir="out",
    organ="liver",
    lesion_type="tumor",
    bbox_size_mm=[30, 30, 20],
    placement="inside_parenchyma",
    output_region="lesion",
)
print(result["outputs"]["image"])
```

The synthetic CT is written on the standardized RAS 1 mm grid. `output_region="lesion"`
limits changes to the neighborhood of the lesion; the default `"full"` reconstructs the
whole volume (see below).

Weights download from `MedMLX/lesiondiffusion-mlx` on first use; `medmlx setup lesiondiffusion`
downloads them ahead of time. To use your own copy, pass a folder containing
`model.safetensors` and `tokenizer.json` as `weights_path`.

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One 3D CT in NIfTI (`.nii` or `.nii.gz`), in Hounsfield units |
| `organ_mask_path` | Binary organ mask (background 0, organ 1) on the CT grid |
| `output_dir` | Directory for the outputs; created if missing |
| `organ` | A key of `lesiondiffusion_mlx.medmlx.SOURCE_ORGAN_LABELS`, such as `liver` |
| `lesion_type` | Output label such as `"tumor"`. Set appearance with the phenotype fields below |
| `bbox_size_mm` | Box extent (X, Y, Z) in mm, required unless you supply `lesion_mask_path`. Odd voxel counts round down to even on the 1 mm grid |
| `placement` | `inside_parenchyma`, `protruding_from_parenchyma`, `within_lumen` or `wall_thickening` |
| `lesion_mask_path` | Optional lesion shape (background 0, lesion 1) to inpaint instead of generating one |
| `anatomy_mask_path` | Optional 104-label surrounding-organ map that conditions mask generation |
| `bbox_center_voxel` | Optional `[I, J, K]` box center on the standardized grid; placement is automatic otherwise |
| `diffusion_steps`, `seed` | Sampling controls; the upstream defaults are 200 and 23 |
| `lmnet_diffusion_steps`, `linet_diffusion_steps` | Optional stage overrides; each defaults to `diffusion_steps` |
| `preset` | `"default"` or `"fast"`; `"fast"` selects `dpmpp_2m` with 10 steps per stage, or 5 LINet steps with `lesion_mask_path`, unless given explicitly. Needs conditioned mode |
| `sampler` | `"ddim"` (default) or `"dpmpp_2m"` in conditioned mode |
| `decoder_mode` | `"reference"` (default) or `"scaled_fp16"` with conditioned mode and enabled NAX |
| `vq_mode` | `"whole"` processes the full volume. `"slab"` processes axial slabs. `"auto"` selects slabs when the volume would exceed the Metal working set, or raises `InvalidInputError` if source mode or `decoder_mode="scaled_fp16"` prevents slab processing. |
| `inference_mode` | `"conditioned"` (default) or `"source"`; see below |
| `output_region` | `"full"` (default), `"box"` or `"lesion"`; see below |
| `weights_path` | Optional folder containing `model.safetensors` and `tokenizer.json` |
| `overwrite` | Defaults to `False`. Set `overwrite=True` to replace existing outputs in `output_dir`. |

For repeated seeds or phenotype controls on one supplied lesion outline, load the
model once. Its `run` takes the arguments of `run` except `weights_path`, `bbox_size_mm`,
`bbox_center_voxel`, `anatomy_mask_path` and `lmnet_diffusion_steps`, and requires
`lesion_mask_path`. It returns what the one-shot call would:

```python
from lesiondiffusion_mlx import load_model

with load_model() as model:
    for seed in (1, 2, 3):
        model.run(
            image_path="ct.nii.gz", organ_mask_path="liver.nii.gz",
            lesion_mask_path="lesion.nii.gz", output_dir=f"out/seed-{seed}",
            organ="liver", lesion_type="tumor", placement="inside_parenchyma",
            output_region="lesion", seed=seed,
        )
```

The model reuses geometry, the encoded CT and any reconstruction for consecutive
draws with the same CT, masks, weights, organ, execution modes and output region.
Each draw reloads LINet, its text encoder when used, and the decoder. To change any
of those inputs, 0.5.1 needs a new model and raises `InvalidInputError` otherwise;
the unreleased development version starts a fresh preparation instead.

To choose among lesion shapes before inpainting, `draw_lesion_masks` samples one
mask per seed in a fixed box and writes nothing. It takes the arguments of `run`
that LMNet uses, plus required `bbox_center_voxel` and `seeds`, and returns one
boolean array per seed on the standardized grid. Each equals the `mask` output of
`run` with that seed; pass a chosen mask to `run` as `lesion_mask_path`.

```python
from lesiondiffusion_mlx import draw_lesion_masks

masks = draw_lesion_masks(
    image_path="ct.nii.gz", organ_mask_path="liver.nii.gz", organ="liver",
    lesion_type="tumor", bbox_size_mm=[30, 30, 20],
    bbox_center_voxel=[80, 80, 64], seeds=[1, 2, 3],
)
```

- **Stage steps:** `lmnet_diffusion_steps=200, linet_diffusion_steps=50` keeps
  200-step mask generation and uses 50-step CT inpainting. For the same seed the
  mask is unchanged and the CT differs. Results record the requested and actual
  steps of each stage.
- **Sampler:** `"dpmpp_2m"` is deterministic DPM-Solver++ 2M with exactly the
  requested number of denoiser calls per attempt (1–999); mask QC can request a
  second attempt. It changes both sampling trajectories. Source mode uses DDIM.
- **Decoder:** `"scaled_fp16"` keeps FP32 codebook selection and runs the decoder
  in scaled half precision, which prevents the upsampling overflow and changes
  decoded HU by half rounding. It needs the neural accelerators of an M5 or later
  GPU and caps MLX's free-buffer cache at 4 GiB during generation. `"reference"`
  decodes in FP32. Measurements are in the
  [technical notes](https://github.com/MedMLX/lesiondiffusion-mlx/blob/main/docs/technical.md).

**Phenotype text.** `shape`, `density`, `density_variation`, `enhancement`, `surface`,
`adjacent_relationship` and `specific_features` default to the upstream wording
(irregular, hypodense, heterogeneous, non-contrast CT, ill-defined margin). They
condition the generator but do not guarantee a particular HU contrast or appearance.
In source mode, density and density variation have no effect. With a supplied
lesion mask, source mode ignores all phenotype text and placement.

LMNet chooses its cavity phrase from the organ and whether the label contains
`stone` (case insensitive). It uses the same size check for all other labels.
After two attempts, LMNet keeps a nonempty mask even if it misses the size
threshold (more than 50 voxels for stones or 400 otherwise). In the unreleased
development version, check `details["stages"]["lmnet"]["qc_passed"]` before using
the mask.

For `inside_parenchyma`, automatic placement falls back to an organ voxel
if no center fits the full box. In the unreleased development version,
`details["generation_spec"]["placement_fits"]` says whether the box lies entirely
inside the organ.

### Limits

- **Grid:** The CT and masks must be finite, axis-aligned grids that match after they are
  reoriented and resampled to RAS 1 mm; oblique or sheared grids are refused.
- **Crops:** They must fit the 64×152×152 mask crop and the 128×128×128 inpainting crop
  (Z, Y, X); with `lesion_mask_path` only the inpainting crop applies. A box larger than
  the mask crop, or a generated or supplied lesion larger than the inpainting crop, raises
  `InvalidInputError` with the limit and the size received.
- **Mask:** A supplied lesion mask must be a single connected component that overlaps the
  organ mask, so split multifocal segmentations first. Mask files must be 3D real-valued
  NIfTI-1 or NIfTI-2 files; a 2D, complex or boolean mask, a different unit code or
  another file format raises `InvalidInputError`.
- **Units:** Spatial units of meter or micron are converted to millimeters.
- **Box:** The box guides generation, but generated lesions can extend past the box or organ.
- **Outputs:** `synthetic_ct.nii.gz` (float32 HU), `lesion_mask.nii.gz` and
  `organ_mask.nii.gz` (uint8) on the standardized grid. The decoder reconstructs the
  whole CT at HU clipped to [-1000, 1000], so bone above 1000 HU and air below -1000 HU
  are not preserved, and values elsewhere shift from the input by an amount that depends
  on the volume. `output_region` controls how much of that reconstruction reaches
  `synthetic_ct.nii.gz`; `"box"` and `"lesion"` also write it as `raw_synthetic_ct.nii.gz`.
- **Return value:** `run` returns `{"outputs": {...}, "artifacts": {...}, "details": {...}}`.
  The output roles are `image`, `mask` and `organ_mask`, plus `raw_image` for `"box"` and
  `"lesion"`; `artifacts` describes each file and `details` holds run metadata.
- **Errors:** Invalid inputs raise `InvalidInputError`; missing or mismatched weights raise
  `AssetNotReadyError`.

| `output_region` | `synthetic_ct.nii.gz` holds |
| :--- | :--- |
| `"full"` (default) | The reconstruction, as upstream writes it, clipped to [-1000, 1000] HU, so every voxel can change |
| `"box"` | The reconstruction over the lesion box, feathered into the input over 6 mm. Tissue inside the box keeps the shift; voxels outside the feather are the input unchanged |
| `"lesion"` | Also decodes the unchanged input, and adds only the difference between the two decodes to the input CT, within 33 voxels of the lesion along each axis. The shift cancels, and voxels outside that region keep the input's values, including those outside [-1000, 1000] HU. Use it when the surrounding anatomy should keep its measured values |

### Inference modes

| `inference_mode` | Behavior |
| :--- | :--- |
| `"conditioned"` (default) | Enables the inpainting network's trained text context, which the pinned upstream configuration turns off, and runs FP16 convolution, fused attention and compiled denoisers natively. Decodes in FP32, because the decoder's activations can exceed the FP16 range on some volumes |
| `"source"` | Follows the upstream inference configuration and arithmetic for reproduction, including FP16 decoding; when that overflows, the run raises an error instead of writing a CT. Results can differ from conditioned output |

MLX and Torch random streams differ, so a seed repeats results only within MLX.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `lesiondiffusion` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `generate` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[generate,mcp]>=0.17.0"
medmlx doctor lesiondiffusion
medmlx describe lesiondiffusion
```

Review `outputs/cli-lesion/lesion_mask.nii.gz` alongside `outputs/cli-lesion/synthetic_ct.nii.gz`.

```sh
medmlx run lesiondiffusion image_path=ct_1mm_ras.nii.gz \
  organ_mask_path=liver_mask.nii.gz organ=liver lesion_type=tumor \
  'bbox_size_mm:=[30,30,20]' placement=inside_parenchyma output_region=lesion \
  output_dir=outputs/cli-lesion
```

## License

[Apache-2.0](https://github.com/MedMLX/lesiondiffusion-mlx/blob/v0.5.1/LICENSE). See [third-party notices](https://github.com/MedMLX/lesiondiffusion-mlx/blob/v0.5.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
