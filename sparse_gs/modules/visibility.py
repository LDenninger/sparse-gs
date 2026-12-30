from __future__ import annotations

import torch
from torch import Tensor

from sparse_gs.common import Cameras, Splats, render


def accumulate_blending_weights(splats: Splats, cameras: Cameras) -> Tensor:
    """Return the blending weight of every primitive summed over all pixels of all cameras.

    The colours are set to 0.5, so every rendered value stays inside the [0, 1] clamp and the
    gradient identity holds at every pixel.

    Args:
        splats: Scene on the rendering device.
        cameras: Target cameras on the same device.

    Returns:
        Accumulated blending weights Wᵢ, shape (N,).
    """
    splats = splats.detach()
    weights = torch.zeros(splats.num, device=splats.means.device)
    for ii in range(len(cameras)):
        colors = torch.full((splats.num, 3), 0.5, device=splats.means.device, requires_grad=True)
        render(splats, cameras[ii], colors=colors).sum().backward()  # (1, H, W, 3) summed
        weights += colors.grad[:, 0]  # ∂(Σ_p C_p[0]) / ∂uᵢ[0] = Σ_p w_{p,i}
    return weights


def score_primitives(splats: Splats, weights: Tensor, volume_power: float) -> Tensor:
    """Return the prune score Sᵢ = Wᵢ · (νᵢ / ν̄)^γ, shape (N,).

    νᵢ is the product of the three scales of primitive i and ν̄ the 10th percentile of the volumes,
    the value at index ⌊0.9 N⌋ of the volumes sorted in decreasing order.

    Args:
        splats: Scene whose scales give the volumes.
        weights: Accumulated blending weights Wᵢ, shape (N,).
        volume_power: Exponent γ of the volume ratio.
    """
    volume = torch.prod(splats.scales_act, dim=1)  # (N,)
    reference_volume = torch.sort(volume, descending=True).values[int(len(volume) * 0.9)]
    return torch.pow(volume / reference_volume, volume_power) * weights


def count_coverage(weights: Tensor, eps: float) -> int:
    """Return K_ε, the smallest number of primitives whose largest weights carry (1 − ε) of ΣWᵢ.

    Args:
        weights: Accumulated blending weights Wᵢ, shape (N,).
        eps: Share of the total weight the dropped primitives may carry.
    """
    positive = weights[weights > 0]
    if positive.numel() == 0:
        return 0
    cumulative = torch.sort(positive, descending=True).values.double().cumsum(0)
    return int(torch.searchsorted(cumulative, (1.0 - eps) * cumulative[-1])) + 1


def keep_top(splats: Splats, scores: Tensor, count: int) -> Splats:
    """Return the ``count`` primitives with the largest ``scores`` (shape (N,)), in their original order."""
    index = torch.topk(scores, count).indices.sort().values
    return splats.subset(index)
