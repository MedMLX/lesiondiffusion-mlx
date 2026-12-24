"""Build reduced networks and samplers from the pinned LesionDiffusion source on the CPU.

The source modules run unchanged. Only its CUDA buffers and random draws are replaced.
``root`` is the pinned checkout; callers put ``root / "pipeline"`` on ``sys.path`` first.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Callable, Iterator
from functools import partial
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_erosion, generate_binary_structure
from torch import nn

from lesiondiffusion_mlx._arrays import HostArray
from tests._torch import from_numpy

PLACEMENT = ("generate_random_bbox_from_mask", "create_bbox_mask")


def placement(root: Path) -> SimpleNamespace:
    """Load the placement functions without importing the services beside them."""
    source = root / "pipeline/preprocess.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in PLACEMENT]
    if len(tree.body) != len(PLACEMENT):
        raise ValueError("Pinned upstream placement definitions are missing")
    scope: dict[str, object] = {
        "np": np,
        "nib": nib,
        "os": os,
        "binary_erosion": binary_erosion,
        "generate_binary_structure": generate_binary_structure,
    }
    exec(compile(tree, str(source), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in PLACEMENT})


def data_functions(root: Path) -> ModuleType:
    """Import the source's image reading and intensity functions."""
    return import_module("ldm.data.data_process_func")


def vq(root: Path, weights: dict[str, torch.Tensor]) -> nn.Module:
    """Build the reduced autoencoder in the precision of ``weights``."""
    config: dict[str, object] = {
        "double_z": False, "z_channels": 4, "resolution": [8, 8, 8], "in_channels": 1,
        "out_ch": 1, "ch": 16, "ch_mult": [1, 2, 2], "sample_depth": [0], "num_res_blocks": 1,
        "attn_resolutions": [], "dropout": 0.0, "dims": 3, "attn_type": "none",
    }
    model = import_module("ldm.models.autoencoder").VQModelInterface(
        embed_dim=4, n_embed=8, ddconfig=config, lossconfig={"target": "torch.nn.Identity"},
    )
    model.to(next(iter(weights.values())).dtype).load_state_dict(weights, strict=True)
    return model.eval()


def unet(root: Path, weights: dict[str, torch.Tensor], *, inpainting: bool) -> nn.Module:
    """Build the reduced mask network, or the inpainting network that skips text."""
    attention = import_module("ldm.modules.attention")
    networks = import_module("ldm.modules.diffusionmodules.openaimodel")

    def transformer(*args: object, **options: object) -> nn.Module:
        """Size attention for the text, or for the layer itself when text is skipped.

        The released inpainting network needs no such choice: its layers and text are both 512 wide.
        """
        return attention.SpatialTransformer(
            *args, **{**options, "context_dim": None if inpainting else options["context_dim"]}
        )

    # The test weights also halve the feed-forward width, which the source has no option for.
    with (
        patch.object(attention, "FeedForward", partial(attention.FeedForward, mult=2)),
        patch.object(networks, "SpatialTransformer", transformer),
    ):
        model = networks.UNetModel(
            image_size=8, in_channels=5 if inpainting else 4, out_channels=5 if inpainting else 1,
            model_channels=32, num_res_blocks=1, attention_resolutions=[1, 2], channel_mult=[1, 2],
            num_head_channels=16, use_spatial_transformer=True, context_dim=6,
            skip_context=inpainting, use_checkpoint=False,
        )
    missing, unexpected = model.load_state_dict(weights, strict=False)
    # The inpainting network creates this projection but never applies it.
    if unexpected or missing != (["context_linear_projection.weight"] if inpainting else []):
        raise ValueError(f"Source weights differ: {missing=}, {unexpected=}")
    return model.eval()


def sampler(
    root: Path,
    alphas: HostArray,
    network: Callable[..., torch.Tensor],
    conditioning: torch.Tensor,
    condition: torch.Tensor | None,
    *,
    steps: int,
    initial: torch.Tensor,
    noise: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[object, torch.Tensor]:
    """Run the source DDIM sampler with recorded noise, inpainting when given a mask."""
    ddim = import_module("ldm.models.diffusion.ddim")

    def predict_mask(x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return network(torch.cat((x, conditioning), dim=1), t, context)

    def predict_latent(
        x: torch.Tensor, latent_mask: torch.Tensor, t: torch.Tensor, context: None
    ) -> torch.Tensor:
        return network(torch.cat((x, latent_mask), dim=1), t, context)

    cumulative = from_numpy(alphas)
    previous = torch.cat((torch.ones(1, dtype=cumulative.dtype), cumulative[:-1]))
    model = SimpleNamespace(
        num_timesteps=len(alphas), dims=3, device=torch.device("cpu"),
        betas=1 - cumulative / previous, alphas_cumprod=cumulative, alphas_cumprod_prev=previous,
        apply_model=predict_mask if mask is None else predict_latent,
    )
    draws: Iterator[torch.Tensor] = iter(noise)

    def recorded_noise(shape: object, device: object, repeat: bool = False) -> torch.Tensor:
        return next(draws)

    runner = (ddim.DDIMSampler if mask is None else ddim.InpaintingSampler)(model)
    # The source would move every buffer to CUDA and draw its own noise.
    runner.register_buffer = partial(setattr, runner)
    with patch.object(ddim, "noise_like", recorded_noise):
        samples, intermediates = runner.sample(
            steps, initial.shape[0], tuple(initial.shape[1:]), conditioning=condition, eta=1.0,
            mask=mask, x0=None if mask is None else conditioning, x_T=initial, verbose=False,
        )
    return intermediates, samples[:, : initial.shape[1]]
