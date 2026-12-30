from __future__ import annotations

import pytest
import torch

from sparse_gs.common import Cameras, Splats, render
from sparse_gs.modules.visibility import accumulate_blending_weights, count_coverage, keep_top, score_primitives


def make_splats(num: int, seed: int = 0) -> Splats:
    """Return ``num`` random primitives in front of a camera at the origin looking down +z."""
    generator = torch.Generator().manual_seed(seed)
    means = torch.rand(num, 3, generator=generator) * torch.tensor([2.0, 2.0, 1.0]) + torch.tensor([-1.0, -1.0, 3.0])
    return Splats(means=means, scales=torch.log(torch.rand(num, 3, generator=generator) * 0.1 + 0.02), quats=torch.randn(num, 4, generator=generator),
                  opacities=torch.randn(num, generator=generator), sh0=torch.rand(num, 1, 3, generator=generator), shN=torch.zeros(num, 15, 3))


def test_coverage_count() -> None:
    """K_ε is the smallest top-K whose weight reaches (1 − ε) of the total; zero weights never count."""
    weights = torch.tensor([0.0, 5.0, 3.0, 1.0, 1.0, 0.0])
    assert count_coverage(weights, 0.1) == 3  # 5 + 3 + 1 = 9 ≥ 0.9 · 10
    assert count_coverage(weights, 0.0) == 4
    assert count_coverage(torch.zeros(4), 0.05) == 0


def test_keep_top_preserves_order() -> None:
    """The kept primitives are the highest-scoring ones, in their original order."""
    splats = make_splats(6)
    kept = keep_top(splats, torch.tensor([0.1, 0.9, 0.3, 0.8, 0.0, 0.5]), 3)
    assert torch.equal(kept.means, splats.means[[1, 3, 5]])


def test_score_is_weight_at_the_reference_volume() -> None:
    """A primitive at the 10th-percentile volume scores exactly its weight."""
    splats = make_splats(10)
    weights = torch.rand(10)
    volume = torch.prod(splats.scales_act, dim=1)
    reference = int(torch.argsort(volume, descending=True)[9])
    assert score_primitives(splats, weights, 0.1)[reference] == pytest.approx(float(weights[reference]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='the rasterizer needs CUDA')
def test_blending_weights_reproduce_the_image() -> None:
    """Σᵢ Wᵢ · uᵢ equals the summed image rendered with the constant colours uᵢ."""
    splats = make_splats(200).to('cuda')
    cameras = Cameras(viewmats=torch.eye(4)[None], Ks=torch.tensor([[[100.0, 0, 64], [0, 100.0, 48], [0, 0, 1]]]), width=128, height=96).to('cuda')
    weights = accumulate_blending_weights(splats, cameras)
    image_sum = render(splats, cameras, colors=torch.full((splats.num, 3), 0.5, device='cuda'))[..., 0].sum()
    assert float((0.5 * weights).sum()) == pytest.approx(float(image_sum), rel=1e-4)
