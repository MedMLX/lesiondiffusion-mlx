"""Mode-specific MLX cache caps, without a GPU."""

from __future__ import annotations

from typing import Literal, cast

import pytest
from medmlx_core.typing import MlxRuntime

from lesiondiffusion_mlx import medmlx
from lesiondiffusion_mlx._options import LesionDiffusionOptions


class _FakeCacheMx:
    def __init__(self, limit: int) -> None:
        self.limit = limit

    def set_cache_limit(self, value: int) -> int:
        previous, self.limit = self.limit, value
        return previous


@pytest.mark.parametrize(
    ("vq_mode", "decoder_mode", "expected_cap"),
    [
        ("slab", "reference", 1 << 30),
        ("whole", "scaled_fp16", 4 << 30),
        ("whole", "reference", None),
    ],
)
def test_generation_cache_limit_selects_mode_cap_and_restores(
    monkeypatch: pytest.MonkeyPatch,
    vq_mode: Literal["auto", "whole", "slab"],
    decoder_mode: Literal["reference", "scaled_fp16"],
    expected_cap: int | None,
) -> None:
    """Slab VQ caps at 1 GiB, scaled FP16 at 4 GiB, and reference leaves the caller cap alone."""
    monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    options = LesionDiffusionOptions(
        organ="liver",
        lesion_type="tumor",
        bbox_size_mm=(12.0, 12.0, 8.0),
        placement="inside_parenchyma",
        inference_mode="conditioned",
        vq_mode=vq_mode,
        decoder_mode=decoder_mode,
    )
    caller = 8 << 30
    fake = _FakeCacheMx(caller)
    with medmlx._generation_cache_limit(  # pyright: ignore[reportPrivateUsage]
        cast("MlxRuntime", fake), options
    ) as limit:
        assert limit == expected_cap
        assert fake.limit == (caller if expected_cap is None else expected_cap)
    assert fake.limit == caller
