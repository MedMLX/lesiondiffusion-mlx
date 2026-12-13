"""MedMLX runner: upstream host-side references, rejection and end-to-end runs."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TypedDict, cast

import numpy as np
import pytest
import safetensors.numpy as safe_numpy
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.outputs import validate_outputs
from medmlx_core.volumes import read_volume, write_volume

from lesiondiffusion_mlx import _geometry, medmlx
from lesiondiffusion_mlx._arrays import BoolArray, FloatArray, HostArray, NumericArray
from lesiondiffusion_mlx.medmlx import run
from lesiondiffusion_mlx.mlx_model import UnetConfig, VqAutoencoder, nax_available
from lesiondiffusion_mlx.mlx_sampling import DdimSampler
from tests import _runner_cases as cases
from tests._fixture_models import text_weights, unet_weights, vq_weights
from tests.test_equivalence import reference

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

    from lesiondiffusion_mlx._typing import Array


load_safe = cast("Callable[[str], dict[str, HostArray]]", vars(safe_numpy)["load_file"])
save_safe = cast("Callable[[dict[str, HostArray], str], None]", vars(safe_numpy)["save_file"])

TINY_LMNET = UnetConfig(32, 1, (1, 2), (1, 2), 16)
TINY_LINET = UnetConfig(32, 1, (1, 2), (1, 2), 16, skip_context=True)
BBOX_MM = (12.0, 12.0, 8.0)
RECORDED_CENTERS = [name for name, case in cases.CENTER_CASES.items() if case[3] is None]


def test_upstream_organ_vocabulary() -> None:
    """Compare the organ vocabulary with the source recording."""
    recorded = json.loads(reference("runner_host")["organ_labels"].item())
    for label, name in medmlx.SOURCE_ORGAN_LABELS.values():
        assert recorded[str(label)] == name


@pytest.mark.parametrize("name", RECORDED_CENTERS)
def test_upstream_box_placement(name: str) -> None:
    """Compare lesion-box placement with the source recording."""
    mode, shape, size, _requested, seed = cases.CENTER_CASES[name]
    organ = cases.organ_shape(shape) > 0
    result = medmlx.resolve_bbox_center(
        organ_mask=organ,
        bbox_size=size,
        placement=mode,
        requested_center=None,
        seed=seed,
        organ="colon" if mode in {"within_lumen", "wall_thickening"} else "liver",
    )
    recorded = reference("runner_host")
    assert list(result) == recorded[f"center.{name}"].tolist()
    if f"box.{name}" in recorded:
        assert np.array_equal(medmlx.bbox_mask(organ.shape, result, size), recorded[f"box.{name}"])


def test_inside_placement_finds_the_only_complete_box() -> None:
    """An even box includes both endpoints in the source's containment test."""
    organ = np.zeros((29, 31, 34), dtype=bool)
    organ[2:25, 3:26, 6:29] = True
    center = medmlx.resolve_bbox_center(
        organ_mask=organ,
        bbox_size=(22, 22, 22),
        placement="inside_parenchyma",
        requested_center=None,
        seed=23,
    )
    assert center == (13, 14, 17)


def test_upstream_threshold_selection() -> None:
    """Compare lesion-component threshold selection with the source."""
    fixture = reference("selection")
    samples, box = cast(NumericArray, fixture["samples"]), cast(BoolArray, fixture["box"])
    assert np.array_equal(medmlx.select_lesion_component(samples, box), fixture["selected"])
    assert np.array_equal(medmlx.select_lesion_component(samples * 0.1, box), fixture["empty"])


@pytest.mark.parametrize("reach", [3, 33])
def test_lesion_output_cancels_reconstruction_offset_and_keeps_distant_input(reach: int) -> None:
    """Lesion output adds only the inpainted change; voxels beyond reach keep the input."""
    shift = reach - 3
    shape = tuple(size + 2 * shift for size in (24, 20, 18))
    default = Path.home() / ".cache" / "medmlx" / "test-data" / "hcc_063_ct.nii.gz"
    source = os.environ.get("MEDMLX_TEST_CT", str(default))
    data = read_volume(source, dtype=np.float32).data
    start = (224 - shift, 330 - shift, 30 - shift)
    original = data[
        start[0] : start[0] + shape[0],
        start[1] : start[1] + shape[1],
        start[2] : start[2] + shape[2],
    ]
    assert original.shape == shape
    # This source voxel is bone above the decoder's 1000 HU clip.
    assert original[8 + shift, 6 + shift, 5 + shift] > 1000
    lesion = np.zeros(original.shape, dtype=bool)
    lesion[10 + shift : 13 + shift, 8 + shift : 11 + shift, 7 + shift : 10 + shift] = True
    # The autoencoder shifts every decoded voxel by -9 HU; inpainting darkens the
    # lesion by 30 HU and its first surrounding shell by 2 HU. A global 0.25 HU
    # decoder change models spatial GroupNorm effects and must be cut off at reach.
    reconstruction = np.clip(original, -1000, 1000) - 9.0
    generated = reconstruction + np.float32(0.25)
    shell = np.zeros(original.shape, dtype=bool)
    shell[9 + shift : 14 + shift, 7 + shift : 12 + shift, 6 + shift : 11 + shift] = True
    generated[shell] -= 2.25
    generated[lesion] -= 28.0

    # The larger case exercises the public default of 33 rather than overriding it.
    localize = (
        partial(medmlx.apply_lesion_change, reach_voxels=reach)
        if reach == 3
        else medmlx.apply_lesion_change
    )
    localized, facts = localize(
        original=original,
        generated=generated,
        reconstruction=reconstruction,
        lesion=lesion,
    )

    reached = np.zeros(original.shape, dtype=bool)
    reached[7 : 16 + 2 * shift, 5 : 14 + 2 * shift, 4 : 13 + 2 * shift] = True
    np.testing.assert_array_equal(localized[~reached], original[~reached])
    assert localized[8 + shift, 6 + shift, 5 + shift] == (
        original[8 + shift, 6 + shift, 5 + shift] + 0.25
    )
    np.testing.assert_array_equal(
        localized[reached & ~shell], original[reached & ~shell] + np.float32(0.25)
    )
    np.testing.assert_allclose(localized[lesion], original[lesion] - 30.0, atol=1e-4)
    np.testing.assert_allclose(
        localized[shell & ~lesion], original[shell & ~lesion] - 2.0, atol=1e-4
    )
    assert facts["input_reconstruction_offset_hu"] == pytest.approx(-9.0)


def _host(arrays: dict[str, HostArray]) -> dict[str, HostArray]:
    """Convert a mapping of native fixture arrays to host arrays."""
    return {key: cast(NumericArray, np.array(value)) for key, value in arrays.items()}


class _HostArrayFactory:
    float32 = np.float32

    @staticmethod
    def array(value: HostArray, /, *, dtype: type[np.float32]) -> FloatArray:
        """Construct a host array for fixture execution."""
        return np.asarray(value, dtype=dtype)


@pytest.fixture(scope="module")
def tiny_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seeded tiny networks in the converted-directory format ``run`` loads."""
    mx = _HostArrayFactory()
    directory = tmp_path_factory.mktemp("lesiondiffusion_weights")
    # The source LDM "scaled linear" schedule; LINet keeps it in float16.
    betas = np.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=np.float64) ** 2
    alphas_cumprod = np.cumprod(1.0 - betas).astype(np.float32)
    stages = {
        "lmnet": {
            **_host(unet_weights(11, mx, mx.float32, skip_context=False)),
            "alphas_cumprod": alphas_cumprod,
        },
        "linet": {
            **_host(unet_weights(12, mx, mx.float32, skip_context=True)),
            "alphas_cumprod": alphas_cumprod,
        },
        "vq": _host(vq_weights(13, mx, mx.float32)),
        "lmnet_text": _host(text_weights(14, mx)),
        "linet_text": _host(text_weights(15, mx)),
    }
    packed = {
        f"{stage}.{name}": value
        for stage, arrays in stages.items()
        for name, value in arrays.items()
    }
    save_safe(packed, str(directory / "model.safetensors"))
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    words = ["[PAD]", "[UNK]", "liver", "lesion", "irregular", ",", "hypodense", "hyperdense"]
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, "[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(directory / "tokenizer.json"))
    return directory


@pytest.fixture(scope="module")
def conditioned_weights(tiny_weights: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Tiny inpainting network with the checkpoint's cross-attention path."""
    directory = tmp_path_factory.mktemp("conditioned_weights")
    for path in tiny_weights.iterdir():
        shutil.copyfile(path, directory / path.name)
    weights = _host(unet_weights(12, _HostArrayFactory(), np.float32, skip_context=False))
    packed = load_safe(str(directory / "model.safetensors"))
    for key in (
        "input_blocks.0.0.weight",
        "input_blocks.0.0.bias",
        "out.2.weight",
        "out.2.bias",
        "alphas_cumprod",
    ):
        weights[key] = packed[f"linet.{key}"]
    packed = {key: value for key, value in packed.items() if not key.startswith("linet.")}
    packed.update({f"linet.{key}": value for key, value in weights.items()})
    save_safe(packed, str(directory / "model.safetensors"))
    return directory


@pytest.fixture
def tiny_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the package pipeline with tiny architectures and crops that fit them."""
    monkeypatch.setattr(medmlx, "LMNET_CONFIG", TINY_LMNET)
    monkeypatch.setattr(medmlx, "LINET_CONFIG", TINY_LINET)
    monkeypatch.setattr(medmlx, "LMNET_CROP", (8, 12, 12))
    monkeypatch.setattr(medmlx, "LINET_CROP", (16, 16, 16))


@pytest.fixture
def scan(tmp_path: Path) -> tuple[Path, Path]:
    """Write matched HCC-TACE CT and inclusive liver crops on a controlled grid."""
    affine = cases.ras_affine((30.5, -42.0, 117.0))
    ct = tmp_path / "ct.nii.gz"
    organ = tmp_path / "liver.nii.gz"
    image, mask, _ = cases.real_scan_data()
    write_volume(ct, image, np.asarray(affine, dtype=np.float64), dtype=np.float32)
    write_volume(organ, mask, np.asarray(affine, dtype=np.float64), dtype=np.uint8)
    return ct, organ


def _arguments(
    scan: tuple[Path, Path], output: Path, weights: Path, **overrides: object
) -> cases.RunArguments:
    """Construct a valid runner request for fixture inputs."""
    ct, organ = scan
    # Malformed overrides deliberately exercise the public runner validation.
    return cast(
        cases.RunArguments,
        {
            "image_path": ct,
            "organ_mask_path": organ,
            "output_dir": output,
            "weights_path": weights,
            "organ": "liver",
            "lesion_type": "tumor",
            "bbox_size_mm": list(BBOX_MM),
            "placement": "inside_parenchyma",
            "seed": 4,
            "diffusion_steps": 10,
            "inference_mode": "source",
            **overrides,
        },
    )


@pytest.mark.parametrize(
    ("overrides", "existing"),
    [
        ({"image_path": "absent.nii.gz"}, None),
        ({"seed": -3}, None),
        ({"inference_mode": "unknown"}, None),
        ({"overwrite": "yes"}, None),
        ({"lmnet_diffusion_steps": True}, None),
        ({"linet_diffusion_steps": 0}, None),
        ({"lmnet_diffusion_steps": 3}, None),
        ({"linet_diffusion_steps": 2.5}, None),
        ({"sampler": "unknown"}, None),
        ({"decoder_mode": "unknown"}, None),
        ({"decoder_mode": "scaled_fp16", "inference_mode": "source"}, None),
        ({"vq_mode": "unknown"}, None),
        ({"vq_mode": "slab", "inference_mode": "source"}, None),
        (
            {"vq_mode": "slab", "inference_mode": "conditioned", "decoder_mode": "scaled_fp16"},
            None,
        ),
        ({"sampler": "dpmpp_2m", "inference_mode": "source"}, None),
        ({"preset": "unknown"}, None),
        ({"preset": 123}, None),
        ({"preset": "fast", "inference_mode": "source"}, None),
        (
            {"sampler": "dpmpp_2m", "inference_mode": "conditioned", "diffusion_steps": 1000},
            None,
        ),
        ({}, "synthetic_ct.nii.gz"),
        ({}, "dangling:synthetic_ct.nii.gz"),
    ],
    ids=[
        "path",
        "range",
        "choice",
        "boolean",
        "lmnet-boolean-steps",
        "linet-zero-steps",
        "lmnet-invalid-schedule",
        "linet-noninteger-steps",
        "sampler-choice",
        "decoder-choice",
        "source-scaled-decoder",
        "vq-choice",
        "source-slab-vq",
        "scaled-decoder-slab-vq",
        "source-sampler",
        "preset-choice",
        "preset-type",
        "source-preset-fast",
        "dpm-training-schedule-limit",
        "output-conflict",
        "dangling-output",
    ],
)
def test_invalid_arguments_fail_before_downloading_weights(
    overrides: dict[str, object],
    existing: str | None,
    scan: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject every invalid argument and output conflict before any weight download."""

    def download(model_id: str) -> Path:
        """Fail the test: weights must not download for an invalid request."""
        raise AssertionError(f"downloaded {model_id} before checking the arguments")

    monkeypatch.setattr(medmlx, "weights_dir", download)
    output = tmp_path / "out"
    if existing is not None:
        output.mkdir()
        if existing.startswith("dangling:"):
            (output / existing.removeprefix("dangling:")).symlink_to(tmp_path / "absent.nii.gz")
        else:
            (output / existing).touch()
    paths = {key: tmp_path / str(path) for key, path in overrides.items() if key.endswith("_path")}
    arguments = _arguments(scan, output, tmp_path, **{**overrides, **paths})
    arguments.pop("weights_path")
    with pytest.raises(InvalidInputError):
        run(**arguments)
    if existing is not None and existing.startswith("dangling:"):
        assert (output / existing.removeprefix("dangling:")).is_symlink()


def test_missing_or_mismatched_weights_raise_asset_not_ready(
    scan: tuple[Path, Path], tiny_weights: Path, tmp_path: Path
) -> None:
    """Report a missing folder, file or stage, and an unreadable bundle, as asset errors."""
    output = tmp_path / "out"
    with pytest.raises(AssetNotReadyError):
        run(**_arguments(scan, output, tmp_path / "absent"))

    def copy(name: str) -> Path:
        """Copy fixture weights into a named temporary directory."""
        shutil.copytree(tiny_weights, tmp_path / name)
        return tmp_path / name

    weights = copy("missing_safetensors")
    (weights / "model.safetensors").unlink()
    with pytest.raises(AssetNotReadyError):
        run(**_arguments(scan, output, weights))
    weights = copy("no_linet_text")
    packed = load_safe(str(weights / "model.safetensors"))
    kept = {key: value for key, value in packed.items() if not key.startswith("linet_text.")}
    save_safe(kept, str(weights / "model.safetensors"))
    with pytest.raises(AssetNotReadyError):
        run(**_arguments(scan, output, weights, inference_mode="conditioned"))
    # Source mode does not condition LINet on text.
    assert medmlx.require_weights(weights, inference_mode="source") == weights
    weights = copy("corrupt_safetensors")
    (weights / "model.safetensors").write_bytes(b"not a safetensors header")
    with pytest.raises(AssetNotReadyError):
        run(**_arguments(scan, output, weights))


@pytest.fixture
def upstream_inpainting(mx: MlxRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix discontinuous learned stages while exercising the runner's wiring."""
    fixture = reference("generation")

    def recorded_encode(model: VqAutoencoder, array: Array, mx: MlxRuntime) -> Array:
        """Compare the fixture image passed into upstream encoding."""
        # Normalization is rounded to half at the upstream VQ input boundary.
        # A float32 affine rounding difference may straddle a half midpoint.
        np.testing.assert_allclose(
            cast(NumericArray, np.array(array)),
            cast(NumericArray, fixture["normalized"]),
            atol=2**-11,
            rtol=0,
        )
        return mx.array(fixture["encoded"])

    class RecordedQuantizer(VqAutoencoder):
        def quantize(self, z: Array, *, chunk_size: int = 4096) -> Array:
            """Compare the fixture latent passed to source quantization."""
            np.testing.assert_array_equal(cast(NumericArray, np.array(z)), fixture["final_latent"])
            return mx.array(fixture["quantized"])

    class FixedNoiseSampler(DdimSampler):
        attempts: ClassVar[int] = 0

        def __call__(
            self,
            denoiser: Callable[[Array, Array, Array | None], Array],
            condition: Array | None,
            conditioning_image: Array,
            *,
            initial_noise: Array | None = None,
            step_noise: tuple[Array, ...] | None = None,
            mask: Array | None = None,
        ) -> Array:
            """Return recorded sampling outputs while checking the supplied mask."""
            if mask is not None:
                assert condition is None  # Upstream LINet skips text conditioning.
                np.testing.assert_array_equal(
                    cast(NumericArray, np.array(conditioning_image)), fixture["latent_crop"]
                )
                np.testing.assert_array_equal(
                    cast(NumericArray, np.array(mask)), fixture["latent_mask"]
                )
                return mx.array(fixture["sampled_crop"])
            index = FixedNoiseSampler.attempts
            FixedNoiseSampler.attempts += 1
            initial, noise = fixture[f"lm_initial.{index}"], fixture[f"lm_noise.{index}"]
            return super().__call__(
                denoiser,
                condition,
                conditioning_image,
                initial_noise=mx.array(initial),
                step_noise=tuple(mx.array(item) for item in noise),
                mask=mask,
            )

    monkeypatch.setattr(medmlx, "DdimSampler", FixedNoiseSampler)
    monkeypatch.setattr(medmlx, "encode_source", recorded_encode)
    monkeypatch.setattr(medmlx, "VqAutoencoder", RecordedQuantizer)


def test_run_matches_upstream_end_to_end(
    scan: tuple[Path, Path],
    tiny_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
    mx: MlxRuntime,
    upstream_inpainting: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the native runner with the recorded upstream pipeline."""
    fixture = reference("generation")
    output = tmp_path / "out"
    output.mkdir()
    victim = tmp_path / "victim.nii.gz"
    victim.write_bytes(b"original")
    monkeypatch.setattr(medmlx.time, "monotonic_ns", lambda: 0)
    (output / f".lesiondiffusion-{os.getpid()}-0-mask.nii.gz").symlink_to(victim)

    # The recorded fixture used a 14x14x10 box that the tiny 12x12x8 crop truncates.

    def accept_box(bbox_size: tuple[int, int, int], *, lmnet_crop: tuple[int, int, int]) -> None:
        """Skip the crop check for the fixture's box."""

    monkeypatch.setattr(_geometry, "require_box_in_lmnet_crop", accept_box)
    result = run(**_arguments(scan, output, tiny_weights, bbox_size_mm=[14.0, 14.0, 10.0]))
    assert victim.read_bytes() == b"original"
    images = {role: read_volume(path, dtype=None) for role, path in result["outputs"].items()}
    assert set(images) == {"image", "mask", "organ_mask"}
    checked = validate_outputs(result)
    assert {role: entry["kind"] for role, entry in checked.artifacts.items()} == {
        "image": "synthetic_image",
        "mask": "label_map",
        "organ_mask": "label_map",
    }
    source = read_volume(scan[0], dtype=None)
    for image in images.values():
        assert image.data.shape == source.data.shape
        assert np.array_equal(image.affine, source.affine)
    actual = cast(NumericArray, images["image"].data)
    # Fixed upstream quantized input isolates native VQ decoding and HU writing.
    # The decoder's 0.002 normalized absolute bound maps to at most 8 HU.
    # Native generation is exercised separately below: nearest-code switches make
    # a uniform HU bound invalid for independently computed latents.
    np.testing.assert_allclose(actual, cast(NumericArray, fixture["output"]), atol=8, rtol=0)
    assert np.array_equal(images["mask"].data, fixture["lesion"])
    assert np.array_equal(images["organ_mask"].data, cases.real_scan_data()[1])


@pytest.mark.parametrize("preexisting", ["none", "files", "symlink"])
def test_output_publication_restores_all_roles_after_move_failure(
    scan: tuple[Path, Path],
    tiny_networks: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preexisting: str,
) -> None:
    """A failed final move leaves neither partial new files nor mixed old and new files."""
    options = medmlx.LesionDiffusionOptions(
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=BBOX_MM,
        placement="inside_parenchyma",
        diffusion_steps=10,
        seed=4,
        inference_mode="source",
    )
    geometry = medmlx.prepare_geometry(source=scan[0], supplied_mask=scan[1], options=options)
    image = np.zeros(geometry.reference.shape, dtype=np.float32)
    lesion = np.zeros(geometry.reference.shape, dtype=np.uint8)
    lesion[tuple(size // 2 for size in geometry.output_reference.shape)] = 2
    outputs = medmlx.output_paths(tmp_path / "out")
    old = {role: f"old {role}".encode() for role in outputs}
    if preexisting != "none":
        for role, path in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(old[role])
    victim = tmp_path / "victim.nii.gz"
    if preexisting == "symlink":
        victim.write_bytes(b"outside")
        outputs["image"].unlink()
        outputs["image"].symlink_to(victim)

    replace = os.replace

    def fail_second_move(
        source: str | os.PathLike[str], destination: str | os.PathLike[str]
    ) -> None:
        if (
            Path(destination) == outputs["mask"]
            and Path(source).parent.name.startswith(".medmlx-staging-")
        ):
            raise OSError("injected final move failure")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_second_move)
    with pytest.raises(OSError, match="injected final move failure"):
        medmlx.materialize_arrays(
            outputs=outputs, geometry=geometry, image_data=image, lesion_data=lesion
        )

    for role, path in outputs.items():
        if preexisting == "symlink" and role == "image":
            assert path.is_symlink() and path.resolve() == victim
            assert victim.read_bytes() == b"outside"
        elif preexisting != "none":
            assert path.read_bytes() == old[role]
        else:
            assert not path.exists()


def test_native_generation_is_finite_and_repeats_its_seed(
    scan: tuple[Path, Path],
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
    mx: MlxRuntime,
) -> None:
    """Stage overrides preserve fallback behavior and leave the mask fixed for LINet changes."""

    def draw(
        name: str, *, lmnet_steps: int | None = None, linet_steps: int | None = None
    ) -> tuple[dict[str, NumericArray], medmlx.RunDetails]:
        """Run conditioned generation and read every written role."""
        result = run(
            **_arguments(
                scan,
                tmp_path / name,
                conditioned_weights,
                inference_mode="conditioned",
                lmnet_diffusion_steps=lmnet_steps,
                linet_diffusion_steps=linet_steps,
            )
        )
        images = {
            role: cast(NumericArray, read_volume(path, dtype=None).data)
            for role, path in result["outputs"].items()
        }
        return images, result["details"]

    (first, details), (again, explicit_details) = (
        draw("first"),
        draw("again", lmnet_steps=10, linet_steps=10),
    )
    for role, actual in first.items():
        np.testing.assert_array_equal(actual, again[role])
    for record in (details, explicit_details):
        assert record.get("lmnet_diffusion_steps") == record["linet_diffusion_steps"] == 10
    shortened, short_details = draw("short-linet", linet_steps=2)
    np.testing.assert_array_equal(shortened["mask"], first["mask"])
    assert short_details.get("lmnet_diffusion_steps") == 10
    assert short_details["linet_diffusion_steps"] == 2
    runtime = short_details["generation_spec"]["native_runtime"]
    assert runtime["lmnet_stage"]["diffusion_steps_requested"] == 10
    assert runtime["lmnet_stage"]["diffusion_steps_actual"] == 10
    assert runtime["linet_stage"]["diffusion_steps_requested"] == 2
    assert runtime["linet_stage"]["diffusion_steps_actual"] == 2
    image = first["image"]
    assert image.dtype == np.float32 and np.isfinite(image).all()
    assert image.min() >= -1000 and image.max() <= 1000
    assert first["mask"].dtype == np.uint8
    assert set(np.unique(first["mask"])) <= {0, 1}
    assert np.any(first["mask"])


def test_slab_vq_preserves_full_reconstruction_and_lesion_output(
    scan: tuple[Path, Path],
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mx: MlxRuntime,
) -> None:
    """Exercise depth halos and global GroupNorm in both decoder passes on a real CT crop."""
    from lesiondiffusion_mlx import _slab_vq

    # Force multiple slabs and a short final slab on the small CT fixture.
    monkeypatch.setattr(_slab_vq, "_SLAB_VOXELS", 6 * 24 * 24)
    reference, slab = (
        run(**_arguments(
            scan, tmp_path / mode, conditioned_weights,
            inference_mode="conditioned", output_region="lesion", vq_mode=mode,
        ))
        for mode in ("whole", "slab")
    )
    assert reference["outputs"].keys() == slab["outputs"].keys()
    for role, baseline_path in reference["outputs"].items():
        baseline = read_volume(baseline_path, dtype=None)
        actual = read_volume(slab["outputs"][role], dtype=None)
        expected = cast(NumericArray, baseline.data)
        values = cast(NumericArray, actual.data)
        np.testing.assert_array_equal(actual.affine, baseline.affine)
        if role in {"image", "raw_image"}:
            np.testing.assert_allclose(values, expected, atol=0.01, rtol=0)
        else:
            np.testing.assert_array_equal(values, expected)


class _WorkingSet:
    """An MLX stand-in for a 16 GB Mac's Metal working set, with or without NAX."""

    class metal:
        @staticmethod
        def is_available() -> bool:
            return True

    def __init__(self, architecture: str = "applegpu_g14s") -> None:
        self.architecture = architecture

    def device_info(self) -> dict[str, int | str]:
        return {
            "max_recommended_working_set_size": 11_453_251_584,
            "architecture": self.architecture,
        }


def test_auto_vq_mode_streams_grids_beyond_the_working_set() -> None:
    """The default selects slab VQ for a full abdominal grid and never starts an oversized run."""
    runtime = cast("MlxRuntime", _WorkingSet())
    full, crop = (440, 440, 248), (160, 160, 128)

    default = medmlx.LesionDiffusionOptions(
        organ="liver", lesion_type="tumor", bbox_size_mm=BBOX_MM, placement="inside_parenchyma"
    )

    selected, selection = medmlx.select_vq_mode(default, full, runtime)
    assert selected.vq_mode == "slab"
    assert selection is not None and selection["estimated_whole_vq_gb"] > 11.5
    assert medmlx.select_vq_mode(default, crop, runtime)[0].vq_mode == "whole"
    explicit = replace(default, vq_mode="whole")
    assert medmlx.select_vq_mode(explicit, full, runtime) == (explicit, None)
    for unstreamable in (
        replace(default, inference_mode="source"),
        replace(default, decoder_mode="scaled_fp16"),
    ):
        with pytest.raises(InvalidInputError, match="vq_mode='whole'"):
            medmlx.select_vq_mode(unstreamable, full, runtime)


def test_lesion_box_preserves_even_bounds_on_flipped_grid() -> None:
    """Keep an odd extent touching the image boundary in reversed, strided input."""
    mask = np.zeros((20, 15, 26), dtype=bool)
    mask[0:5, 3:8, 17:26] = True
    assert _geometry.lesion_box(mask[::-1, :, ::-1]) == ((17, 5, 5), (6, 6, 10))


@pytest.mark.parametrize(
    ("value", "message"),
    [(0, "no lesion voxels"), (1, "2 components"), (2, "binary"), (-1, "non-negative")],
)
def test_supplied_lesion_validation(
    value: int, message: str, scan: tuple[Path, Path], tmp_path: Path
) -> None:
    """Preserve label range and six-connected component checks on a supplied scan."""
    reference, ct = _geometry.load_standardized_ct(scan[0])
    reference, _ = _geometry.pad_to_even(reference, ct, mode="edge")
    lesion = np.zeros(reference.shape, dtype=np.int16)
    lesion[1, 1, 1] = lesion[2, 2, 2] = value
    path = tmp_path / "lesion.nii.gz"
    write_volume(path, lesion, reference.affine, dtype=np.int16)
    with pytest.raises(InvalidInputError, match=message):
        _geometry.prepare_lesion_mask(
            reference=reference, supplied_mask=path, organ_mask=lesion > 0
        )


def test_auto_vq_mode_estimates_more_activations_without_nax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grid that fits with NAX (5 activations per voxel) streams without it (6)."""
    monkeypatch.delenv("MEDMLX_NAX_CONV", raising=False)
    monkeypatch.delenv("LESIONDIFFUSION_NAX_CONV", raising=False)
    grid = (180, 180, 170)
    options = medmlx.LesionDiffusionOptions(
        organ="liver", lesion_type="tumor", bbox_size_mm=BBOX_MM, placement="inside_parenchyma"
    )
    nax = cast("MlxRuntime", _WorkingSet("applegpu_g17s"))
    plain = cast("MlxRuntime", _WorkingSet("applegpu_g14s"))
    if not nax_available(nax):
        pytest.skip("NAX needs macOS 26.2 or newer")
    with_nax, nax_selection = medmlx.select_vq_mode(options, grid, nax)
    without, plain_selection = medmlx.select_vq_mode(options, grid, plain)
    assert with_nax.vq_mode == "whole" and without.vq_mode == "slab"
    assert nax_selection is not None and plain_selection is not None
    assert plain_selection["estimated_whole_vq_gb"] == round(
        nax_selection["estimated_whole_vq_gb"] * 6 / 5, 1
    )


def _lesion_block(length: int) -> BoolArray:
    """A source-order (Z, Y, X) lesion that is ``length`` voxels long along X."""
    lesion = np.zeros((40, 40, 40), dtype=bool)
    lesion[10:14, 10:14, 4 : 4 + length] = True
    return lesion


def test_generated_lesion_must_fit_linet_window() -> None:
    """A lesion wider than LINet's crop raises with its extent; one that fits passes."""
    _geometry.require_linet_coverage(_lesion_block(14), linet_crop=(16, 16, 16))
    with pytest.raises(InvalidInputError, match=r"Lesion of \(20, 4, 4\) voxels .*16, 16, 16"):
        _geometry.require_linet_coverage(_lesion_block(20), linet_crop=(16, 16, 16))


def test_box_larger_than_lmnet_crop_raises_before_any_model_runs(
    scan: tuple[Path, Path], tiny_networks: None
) -> None:
    """Geometry preparation refuses a box wider than LMNet's crop, naming both sizes."""
    options = medmlx.LesionDiffusionOptions(
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=(13.0, 12.0, 8.0),
        placement="inside_parenchyma",
        inference_mode="source",
    )
    with pytest.raises(InvalidInputError, match=r"box of \(13, 12, 8\) voxels.*\(12, 12, 8\)"):
        medmlx.prepare_geometry(source=scan[0], supplied_mask=scan[1], options=options)


def test_lmnet_steps_are_refused_with_a_supplied_lesion_mask(
    scan: tuple[Path, Path], tmp_path: Path
) -> None:
    """LMNet does not run for a supplied mask, so its step count is an error."""
    arguments = _arguments(
        scan, tmp_path / "out", tmp_path, bbox_size_mm=None, lmnet_diffusion_steps=5
    )
    arguments.pop("weights_path")
    with pytest.raises(InvalidInputError, match="omit lmnet_diffusion_steps"):
        run(**arguments, lesion_mask_path=tmp_path / "lesion.nii.gz")


class _Draw(TypedDict):
    """Arguments of one loaded-model draw on the fixture CT and lesion mask."""

    image_path: Path
    organ_mask_path: Path
    lesion_mask_path: Path
    output_dir: Path
    organ: str
    lesion_type: str
    placement: str
    density: str
    seed: int
    output_region: str
    inference_mode: str
    decoder_mode: str
    diffusion_steps: int
    sampler: str


@pytest.mark.parametrize(
    "inference_mode,decoder_mode",
    [("source", "reference"), ("conditioned", "reference"), ("conditioned", "scaled_fp16")],
)
def test_loaded_model_draws_match_one_shot_draws_and_rng(
    inference_mode: str,
    decoder_mode: str,
    scan: tuple[Path, Path],
    tiny_weights: Path,
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
    mx: MlxRuntime,
) -> None:
    """A loaded model's draws equal one-shot draws and keep RNG progression."""
    if decoder_mode == "scaled_fp16" and not nax_available(mx):
        pytest.skip("Scaled FP16 decoder requires NAX")
    _, _, lesion = cases.real_scan_data()
    lesion_path = tmp_path / "lesion.nii.gz"
    write_volume(lesion_path, lesion, read_volume(scan[0], dtype=None).affine, dtype=np.uint8)
    weights = tiny_weights if inference_mode == "source" else conditioned_weights

    def draw(output: str, seed: int = 11, density: str = "hypodense lesion") -> _Draw:
        return {
            "image_path": scan[0],
            "organ_mask_path": scan[1],
            "lesion_mask_path": lesion_path,
            "output_dir": tmp_path / output,
            "organ": "liver",
            "lesion_type": "tumor",
            "placement": "inside_parenchyma",
            "density": density,
            "seed": seed,
            "output_region": "lesion",
            "inference_mode": inference_mode,
            "decoder_mode": decoder_mode,
            "diffusion_steps": 2,
            "sampler": "ddim" if inference_mode == "source" else "dpmpp_2m",
        }

    with medmlx.load_model(weights_path=weights) as model:
        for index, (seed, density) in enumerate(
            ((11, "hypodense lesion"), (19, "hyperdense lesion"))
        ):
            results = [run(**draw(f"draw-{index}-once", seed, density), weights_path=weights)]
            random = [cast(NumericArray, np.array(mx.random.normal((17,))))]
            results.append(model.run(**draw(f"draw-{index}-loaded", seed, density)))
            random.append(cast(NumericArray, np.array(mx.random.normal((17,)))))
            np.testing.assert_array_equal(random[0], random[1])
            for role, path in results[0]["outputs"].items():
                np.testing.assert_array_equal(
                    read_volume(path, dtype=None).data,
                    read_volume(results[1]["outputs"][role], dtype=None).data,
                )
            stage = results[1]["details"]["stages"]["linet"]
            assert stage["prepared_encoder_reused"] is (index > 0)
            assert stage["prepared_reconstruction_reused"] is (index > 0)
        # A new valid file path cannot silently reuse another CT's preparation.
        replacement = tmp_path / "replacement.nii.gz"
        shutil.copyfile(scan[0], replacement)
        changed = draw("changed")
        changed["image_path"] = replacement
        with pytest.raises(InvalidInputError, match="inputs, weights or execution modes"):
            model.run(**changed)
    with pytest.raises(RuntimeError, match="closed"):
        model.run(**draw("closed"))


@pytest.mark.parametrize(
    "inference_mode,sampler", [("source", "ddim"), ("conditioned", "dpmpp_2m")]
)
def test_mask_draws_match_one_shot_masks(
    inference_mode: str,
    sampler: str,
    scan: tuple[Path, Path],
    tiny_weights: Path,
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
) -> None:
    """Masks drawn for several seeds equal the masks of one-shot runs with those seeds."""
    weights = tiny_weights if inference_mode == "source" else conditioned_weights

    def once(name: str, seed: int, **box: object) -> medmlx.RunResult:
        return run(
            **_arguments(
                scan,
                tmp_path / name,
                weights,
                seed=seed,
                inference_mode=inference_mode,
                sampler=sampler,
                **box,
            )
        )

    first = once("first", 11)
    center = first["details"]["generation_spec"]["bbox_center_voxel"]
    second = once("second", 19, bbox_center_voxel=center)
    masks = medmlx.draw_lesion_masks(
        image_path=scan[0],
        organ_mask_path=scan[1],
        weights_path=weights,
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=list(BBOX_MM),
        bbox_center_voxel=center,
        seeds=[11, 19, 11],
        diffusion_steps=10,
        sampler=sampler,
        inference_mode=inference_mode,
    )
    for mask, result in zip(masks, (first, second, first), strict=True):
        written = read_volume(result["outputs"]["mask"], dtype=None).data
        np.testing.assert_array_equal(mask, written == 1)


@pytest.mark.parametrize("decoder_mode", ["reference", "scaled_fp16"])
def test_dpm_solver_runs_both_conditioned_stages_with_exact_call_counts(
    scan: tuple[Path, Path],
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
    mx: MlxRuntime,
    decoder_mode: str,
) -> None:
    """The explicit alternative reaches both networks and reports its exact schedule."""
    if decoder_mode == "scaled_fp16" and not nax_available(mx):
        pytest.skip("Scaled FP16 decoding requires enabled NAX")
    previous = mx.set_cache_limit(8 << 30)
    try:
        result = run(
            **_arguments(
                scan,
                tmp_path / "dpm",
                conditioned_weights,
                inference_mode="conditioned",
                sampler="dpmpp_2m",
                diffusion_steps=3,  # Invalid for DDIM, valid for the separate DPM schedule.
                linet_diffusion_steps=2,
                decoder_mode=decoder_mode,
            )
        )
        assert mx.set_cache_limit(8 << 30) == 8 << 30
    finally:
        mx.set_cache_limit(previous)
    details = result["details"]
    assert details["sampler"] == "dpmpp_2m"
    assert details["decoder_mode"] == decoder_mode
    assert details.get("lmnet_diffusion_steps") == 3
    assert details["linet_diffusion_steps"] == 2
    runtime = details["generation_spec"]["native_runtime"]
    if decoder_mode == "scaled_fp16":
        assert runtime.get("cache_limit_bytes") == 4 << 30
    else:
        assert "cache_limit_bytes" not in runtime
    assert runtime["sampling"] == "dpmpp_2m_linspace_deterministic"
    assert runtime["lmnet_stage"]["diffusion_steps_actual"] == 3
    assert runtime["linet_stage"]["diffusion_steps_actual"] == 2
    assert runtime["linet_stage"]["quantization_dtype"] == "float32"
    assert runtime["linet_stage"]["decode_dtype"] == (
        "float16" if decoder_mode == "scaled_fp16" else "float32"
    )
    for path in result["outputs"].values():
        values = cast(NumericArray, read_volume(path, dtype=None).data)
        assert np.isfinite(values).all()


@pytest.mark.parametrize("preset_gib", [1, 8])
def test_scaled_decoder_restores_cache_limit_after_native_failure(
    scan: tuple[Path, Path],
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
    mx: MlxRuntime,
    monkeypatch: pytest.MonkeyPatch,
    preset_gib: int,
) -> None:
    """Failed native work respects a tighter cache limit and restores caller state."""
    if not nax_available(mx):
        pytest.skip("Scaled FP16 decoding requires enabled NAX")
    preset = preset_gib << 30
    observed: list[int] = []

    def fail_encode(model: VqAutoencoder, array: Array, runtime: MlxRuntime) -> Array:
        """Observe the active policy at a real model boundary, then inject a failure."""
        active_limit = runtime.set_cache_limit(preset)
        runtime.set_cache_limit(active_limit)
        observed.append(active_limit)
        raise RuntimeError("injected encoder failure")

    monkeypatch.setattr(medmlx, "encode_source", fail_encode)
    previous = mx.set_cache_limit(preset)
    try:
        with pytest.raises(ModelExecutionError, match="injected encoder failure"):
            run(
                **_arguments(
                    scan,
                    tmp_path / "failed",
                    conditioned_weights,
                    inference_mode="conditioned",
                    sampler="dpmpp_2m",
                    diffusion_steps=3,
                    decoder_mode="scaled_fp16",
                )
            )
        assert observed == [min(preset, 4 << 30)]
        assert mx.set_cache_limit(preset) == preset
    finally:
        mx.set_cache_limit(previous)


def test_preset_option_resolution_and_cli_exposure(
    scan: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default and fast presets select expected samplers/steps and expose --preset on CLI."""
    import argparse

    from medmlx_core import cli as core_cli

    default_opts = medmlx.LesionDiffusionOptions(
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=BBOX_MM,
        placement="inside_parenchyma",
        inference_mode="conditioned",
    )
    assert default_opts.preset == "default"
    assert default_opts.sampler == "ddim"
    assert default_opts.diffusion_steps == medmlx.DEFAULT_DIFFUSION_STEPS
    assert default_opts.lmnet_diffusion_steps is None
    assert default_opts.linet_diffusion_steps is None

    fast_opts = medmlx.LesionDiffusionOptions(
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=BBOX_MM,
        placement="inside_parenchyma",
        inference_mode="conditioned",
        preset="fast",
    )
    assert fast_opts.preset == "fast"
    assert fast_opts.sampler == "dpmpp_2m"
    assert fast_opts.diffusion_steps == 10
    assert fast_opts.lmnet_diffusion_steps == 10
    assert fast_opts.linet_diffusion_steps == 10

    override_opts = medmlx.LesionDiffusionOptions(
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=BBOX_MM,
        placement="inside_parenchyma",
        inference_mode="conditioned",
        preset="fast",
        sampler="ddim",
        lmnet_diffusion_steps=12,
        linet_diffusion_steps=6,
    )
    assert override_opts.sampler == "ddim"
    assert override_opts.lmnet_diffusion_steps == 12
    assert override_opts.linet_diffusion_steps == 6

    with pytest.raises(InvalidInputError, match="preset='fast'"):
        medmlx.LesionDiffusionOptions(
            organ="liver",
            lesion_type="tumor",
            bbox_size_mm=BBOX_MM,
            placement="inside_parenchyma",
            inference_mode="source",
            preset="fast",
        )

    captured: list[medmlx.LesionDiffusionOptions] = []

    def stop_after_parse(
        prepared: object,
        options: medmlx.LesionDiffusionOptions,
        **kwargs: object,
    ) -> medmlx.RunResult:
        captured.append(options)
        raise RuntimeError("stop-before-execution")

    monkeypatch.setattr(medmlx, "_generate", stop_after_parse)
    lesion_path = tmp_path / "lesion.nii.gz"
    lesion_path.write_bytes(b"placeholder")
    with pytest.raises(RuntimeError, match="stop-before-execution"):
        run(
            image_path=scan[0],
            organ_mask_path=scan[1],
            lesion_mask_path=lesion_path,
            output_dir=tmp_path / "out",
            organ="liver",
            lesion_type="tumor",
            placement="inside_parenchyma",
            preset="fast",
        )
    assert captured[-1].sampler == "dpmpp_2m"
    assert captured[-1].linet_diffusion_steps == 5

    with pytest.raises(RuntimeError, match="stop-before-execution"):
        run(
            image_path=scan[0],
            organ_mask_path=scan[1],
            lesion_mask_path=lesion_path,
            output_dir=tmp_path / "out",
            organ="liver",
            lesion_type="tumor",
            placement="inside_parenchyma",
            preset="fast",
            diffusion_steps=20,
        )
    assert captured[-1].sampler == "dpmpp_2m"
    assert captured[-1].diffusion_steps == 20
    assert captured[-1].linet_diffusion_steps is None

    parser = argparse.ArgumentParser(prog="lesiondiffusion")
    core_cli.add_options(parser, run)
    parsed = parser.parse_args(
        [
            "--image-path",
            "ct.nii.gz",
            "--organ-mask-path",
            "organ.nii.gz",
            "--output-dir",
            "out",
            "--organ",
            "liver",
            "--lesion-type",
            "tumor",
            "--placement",
            "inside_parenchyma",
            "--preset",
            "fast",
        ]
    )
    assert parsed.preset == "fast"
    assert not hasattr(parsed, "sampler")
    assert not hasattr(parsed, "diffusion_steps")
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--image-path",
                "ct.nii.gz",
                "--organ-mask-path",
                "organ.nii.gz",
                "--output-dir",
                "out",
                "--organ",
                "liver",
                "--lesion-type",
                "tumor",
                "--placement",
                "inside_parenchyma",
                "--preset",
                "invalid",
            ]
        )


@pytest.mark.parametrize("with_mask", [False, True])
def test_run_preset_fast_executes_dpmpp_with_stage_steps(
    with_mask: bool,
    scan: tuple[Path, Path],
    conditioned_weights: Path,
    tiny_networks: None,
    tmp_path: Path,
) -> None:
    """Running preset='fast' selects dpmpp_2m and 10 (or 5 with mask) steps in details."""
    arguments = _arguments(
        scan,
        tmp_path / f"fast-{with_mask}",
        conditioned_weights,
        inference_mode="conditioned",
        preset="fast",
    )
    arguments.pop("diffusion_steps")
    if with_mask:
        _, _, lesion = cases.real_scan_data()
        lesion_path = tmp_path / "lesion.nii.gz"
        write_volume(lesion_path, lesion, read_volume(scan[0], dtype=None).affine, dtype=np.uint8)
        arguments["bbox_size_mm"] = None
        result = run(**arguments, lesion_mask_path=lesion_path)
    else:
        result = run(**arguments)
    details = result["details"]
    assert details["preset"] == "fast"
    assert details["sampler"] == "dpmpp_2m"
    assert details["linet_diffusion_steps"] == (5 if with_mask else 10)
    runtime = details["generation_spec"]["native_runtime"]
    assert runtime["linet_stage"]["diffusion_steps_actual"] == (5 if with_mask else 10)
    if with_mask:
        assert runtime["lmnet_stage"]["status"] == "skipped"
        assert "lmnet_diffusion_steps" not in details
    else:
        assert details.get("lmnet_diffusion_steps") == 10
        assert runtime["lmnet_stage"]["diffusion_steps_actual"] == 10
