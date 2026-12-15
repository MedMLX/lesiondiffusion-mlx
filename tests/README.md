# Real CT input

The lesion-output localization tests use an external contrast abdominal CT path
set via `MEDMLX_TEST_CT` (and skip when unset). The selected crop includes a
bone voxel above the decoder's 1000 HU clipping limit.

Placement tests use a matching binary liver annotation set via
`MEDMLX_TEST_MASK` (and skip when unset). The CT and annotation grids are checked
before use. Hollow-organ placement branches use the liver mask as an input to
test the branch arithmetic; they do not represent a colon annotation.

The native runner tests use matched CT, liver and tumor crops, with the tumor
mask path set via `MEDMLX_TEST_TUMOR` (and skip when unset). The test grid uses
controlled 1 mm geometry, and the liver extent includes tumor voxels when the
source stores those labels separately.

The upstream comparisons in `test_source_model.py` import the pinned LesionDiffusion
files listed in `reference.json` from `~/.cache/medmlx/test-data/lesiondiffusion-source`,
or from `LESIONDIFFUSION_UPSTREAM_ROOT`, and skip when that directory is absent.

Regenerate the independent box-placement references from the pinned upstream checkout:

```sh
PYTHONPATH=. python scripts/record_placement_reference.py --source PATH_TO_LESIONDIFFUSION
PYTHONPATH=. python scripts/record_generation_reference.py --source PATH_TO_LESIONDIFFUSION \
  --reference-adapter PATH_TO_TORCH_REFERENCE_ADAPTER
PYTHONPATH=.:src python scripts/record_encoder_reference.py --source PATH_TO_LESIONDIFFUSION \
  --reference-adapter PATH_TO_TORCH_REFERENCE_ADAPTER
```

Outputs are stored outside Git in `work/real-reference`; `MEDMLX_TEST_REFERENCES`
selects a different local reference directory.
The generation recorder uses Torch CPU and the `_upstream.py` reference adapter;
its seeded reduced networks and recorded text condition are test inputs, not
released model weights.
VQ encoder and axis-order references use CT crops, including odd and long
extents. Their recorder requires the Torch version recorded in the numerical
fixtures. Explicit latent, noise, and scalar calibration arrays remain numerical
controls.
