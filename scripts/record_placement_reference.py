"""Record pinned upstream box placement on HCC-TACE liver mask crops."""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import nibabel as nib
import numpy as np
from medmlx_core.volumes import read_volume
from scipy.ndimage import binary_erosion, generate_binary_structure

from lesiondiffusion_mlx._arrays import HostArray
from tests._runner_cases import CENTER_CASES, organ_shape

REVISION = "880736e2b8a4d9becdb6594da7f8af6db19d04d1"


class RecordingOptions(Protocol):
    source: Path
    output: Path


PlacementFn = Callable[[HostArray, int, HostArray, str, str], HostArray]
MakeBoxFn = Callable[[object, HostArray, HostArray, str], str]


def main() -> None:
    """Run the source placement and box functions without importing its services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path.home() / ".cache/medmlx/test-data/lesiondiffusion-source",
    )
    parser.add_argument("--output", type=Path, default=Path("work/real-reference"))
    args = cast(RecordingOptions, parser.parse_args())
    revision = subprocess.run(
        ["git", "-C", str(args.source), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"Expected upstream {REVISION}, got {revision}")
    subprocess.run(
        [
            "git",
            "-C",
            str(args.source),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "pipeline/preprocess.py",
        ],
        check=True,
        capture_output=True,
    )
    source = args.source / "pipeline/preprocess.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    names = {"generate_random_bbox_from_mask", "create_bbox_mask"}
    definitions: list[ast.stmt] = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {node.name for node in definitions if isinstance(node, ast.FunctionDef)} != names:
        raise ValueError("Pinned upstream placement definitions are missing")
    scope: dict[str, object] = {
        "np": np,
        "nib": nib,
        "os": os,
        "binary_erosion": binary_erosion,
        "generate_binary_structure": generate_binary_structure,
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), scope)
    placement = cast(PlacementFn, scope["generate_random_bbox_from_mask"])
    make_box = cast(MakeBoxFn, scope["create_bbox_mask"])
    phrases = {
        "inside_parenchyma": "within the parenchymal organ",
        "protruding_from_parenchyma": "protruding from the parenchymal organ",
        "within_lumen": "within the lumen of a hollow organ",
        "wall_thickening": "wall thickening",
    }
    output: dict[str, HostArray] = {
        "upstream_revision": np.asarray(revision),
        "source": np.asarray("HCC-TACE-Seg liver"),
    }
    image_type = cast("Callable[[HostArray, HostArray], object]", vars(nib)["Nifti1Image"])
    with tempfile.TemporaryDirectory(prefix="lesion-placement-") as tmp:
        for name, (mode, region, size, requested, seed) in CENTER_CASES.items():
            if requested is not None:
                continue
            mask = organ_shape(region)
            np.random.seed(seed)
            center = placement(
                mask,
                1,
                np.asarray(size),
                phrases[mode],
                "colon" if mode in {"within_lumen", "wall_thickening"} else "liver",
            )
            output[f"center.{name}"] = center
            if all(width <= dim for width, dim in zip(size, mask.shape, strict=True)):
                path = make_box(image_type(mask, np.eye(4)), center, np.asarray(size), tmp)
                output[f"box.{name}"] = np.asarray(
                    read_volume(path, dtype=None).data, dtype=np.uint8
                )
    args.output.mkdir(parents=True, exist_ok=True)
    savez = cast("Callable[..., None]", np.savez_compressed)
    savez(args.output / "runner_host.npz", allow_pickle=False, **output)
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/darwin-arm64/runner_host.npz"
    with np.load(fixture, allow_pickle=False) as archive:
        retained: dict[str, HostArray] = {
            key: cast(HostArray, archive[key])
            for key in archive.files
            if not key.startswith(("center.", "box."))
        }
    savez(fixture, allow_pickle=False, **retained)


if __name__ == "__main__":
    main()
