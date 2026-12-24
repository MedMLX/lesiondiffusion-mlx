# Test inputs and references

Tests that need real data skip when it is missing. The images stay outside Git.

## Real CT inputs

| Variable | Used by | What it must hold |
| --- | --- | --- |
| `MEDMLX_TEST_CT` | Lesion-output localization tests | Contrast abdominal CT whose selected crop includes a bone voxel above the decoder's 1000 HU clipping limit |
| `MEDMLX_TEST_MASK` | Placement tests | Matching binary liver annotation; the CT and annotation grids are checked before use |
| `MEDMLX_TEST_TUMOR` | Native runner tests | Tumor mask matched to the CT and liver crops |

- The hollow-organ placement tests use the liver mask to test the branch arithmetic.
  It does not represent a colon annotation.
- The runner tests use a controlled 1 mm test grid. The liver extent includes tumor
  voxels when the source stores those labels separately.

## Upstream comparisons

`test_source_model.py` imports the pinned LesionDiffusion files listed in
`reference.json` from `~/.cache/medmlx/test-data/lesiondiffusion-source`, or from
`LESIONDIFFUSION_UPSTREAM_ROOT`. It skips when that directory is absent.

## Regenerating references

Regenerate the independent references from the pinned upstream checkout:

```sh
PYTHONPATH=. python scripts/record_placement_reference.py --source PATH_TO_LESIONDIFFUSION
PYTHONPATH=. python scripts/record_generation_reference.py --source PATH_TO_LESIONDIFFUSION \
  --reference-adapter PATH_TO_TORCH_REFERENCE_ADAPTER
PYTHONPATH=.:src python scripts/record_encoder_reference.py --source PATH_TO_LESIONDIFFUSION \
  --reference-adapter PATH_TO_TORCH_REFERENCE_ADAPTER
```

Outputs go to `work/real-reference`, outside Git. `MEDMLX_TEST_REFERENCES` selects a
different local reference directory.

- **Generation recorder:** uses Torch CPU and the `_upstream.py` reference adapter.
  Its seeded reduced networks and recorded text condition are test inputs, not
  released model weights.
- **VQ encoder and axis-order references:** use CT crops, including odd and long
  extents. Their recorder requires the Torch version recorded in the numerical
  fixtures. Explicit latent, noise and scalar calibration arrays remain numerical
  controls.
