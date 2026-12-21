"""Cache-limit override parsing and lower-only behaviour, without a GPU."""

from __future__ import annotations

from typing import cast

import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime

from lesiondiffusion_mlx import medmlx
from lesiondiffusion_mlx._options import LesionDiffusionOptions


class FakeCacheMx:
    """Records cache-limit calls without a GPU."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[int] = []

    def set_cache_limit(self, value: int) -> int:
        previous, self.limit = self.limit, value
        self.calls.append(value)
        return previous


@pytest.mark.parametrize(
    ("options", "setting", "caller", "reported", "inside"),
    [
        ({"decoder_mode": "scaled_fp16"}, None, 8 << 30, 4 << 30, 4 << 30),
        ({"decoder_mode": "scaled_fp16"}, None, 1 << 30, 1 << 30, 1 << 30),
        ({"vq_mode": "slab"}, None, 8 << 30, 1 << 30, 1 << 30),
        ({"vq_mode": "slab"}, "256", 8 << 30, 256 << 20, 256 << 20),
        ({"vq_mode": "slab"}, " 4096 ", 1 << 30, 1 << 30, 1 << 30),
        ({"decoder_mode": "scaled_fp16"}, "0", 8 << 30, 0, 0),
        ({"vq_mode": "slab"}, "OFF", 8 << 30, None, 8 << 30),
        ({"decoder_mode": "scaled_fp16"}, "unlimited", 1 << 30, None, 1 << 30),
    ],
)
def test_cache_limit_override_is_lower_only_and_restored(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, str],
    setting: str | None,
    caller: int,
    reported: int | None,
    inside: int,
) -> None:
    """MEDMLX_MLX_CACHE_LIMIT_MB replaces the mode's cap but never raises a caller limit."""
    if setting is None:
        monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    else:
        monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = FakeCacheMx(caller)
    with medmlx._generation_cache_limit(  # pyright: ignore[reportPrivateUsage]
        cast("MlxRuntime", fake), cast("LesionDiffusionOptions", _Options(**options))
    ) as limit:
        assert limit == reported
        assert fake.limit == inside
    assert fake.limit == caller


class _Options:
    """Stand-in carrying the two fields the cache cap reads."""

    def __init__(self, *, vq_mode: str = "whole", decoder_mode: str = "reference") -> None:
        self.vq_mode = vq_mode
        self.decoder_mode = decoder_mode


@pytest.mark.parametrize("setting", ["-1", "1.5", "abc", "١٢"])
def test_cache_limit_override_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = FakeCacheMx(1 << 30)
    with (
        pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"),
        medmlx._generation_cache_limit(  # pyright: ignore[reportPrivateUsage]
            cast("MlxRuntime", fake), cast("LesionDiffusionOptions", _Options(vq_mode="slab"))
        ),
    ):
        pass
    assert fake.calls == []
