from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from sparse_gs.common import Splats, render
from sparse_gs.data import SceneViews


@dataclass
class EvalResult:
    """Protocol numbers of one scene.

    Attributes:
        psnr: Mean PSNR over the test views, dB.
        ssim: Mean SSIM over the test views.
        lpips: Mean LPIPS-VGG over the test views.
        fps: Frames per second rendering the test views at their native resolution.
        vram_mb: Peak CUDA memory allocated while rendering the test views, MiB.
        file_mb: Uncompressed PLY size, MiB.
        num_gaussians: Number of primitives rendered.
    """

    psnr: float
    ssim: float
    lpips: float
    fps: float
    vram_mb: float
    file_mb: float
    num_gaussians: int


class MetricBank:
    """PSNR, SSIM and LPIPS-VGG modules kept on one device.

    Args:
        device: Device of the metric networks.
    """

    def __init__(self, device: torch.device | str) -> None:
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg', normalize=True).to(device)

    @torch.no_grad()
    def compute(self, rendered: torch.Tensor, target: torch.Tensor) -> tuple[float, float, float]:
        """Return PSNR, SSIM and LPIPS of one image pair.

        Args:
            rendered: Rendered colours in [0, 1], shape (1, H, W, 3).
            target: Ground-truth colours in [0, 1], shape (1, H, W, 3).
        """
        rendered_chw = rendered.permute(0, 3, 1, 2)  # (1, 3, H, W)
        target_chw = target.permute(0, 3, 1, 2)  # (1, 3, H, W)
        return float(self.psnr(rendered_chw, target_chw)), float(self.ssim(rendered_chw, target_chw)), float(self.lpips(rendered_chw, target_chw))


@torch.no_grad()
def evaluate_splats(splats: Splats, views: SceneViews, device: torch.device | str = 'cuda', fps_repeats: int = 3,
                    metric_bank: MetricBank | None = None) -> EvalResult:
    """Run the protocol on ``splats`` against the test ``views``.

    Args:
        splats: Scene to evaluate, in the world frame of ``views``.
        views: Test split with its ground-truth images.
        device: CUDA device for rendering and metrics.
        fps_repeats: Timed passes over all views after one untimed warm-up pass.
        metric_bank: Reusable metric modules on ``device``. Created when omitted.

    Returns:
        The protocol numbers.
    """
    splats = splats.to(device).detach()
    cameras = views.cameras.to(device)
    bank = metric_bank or MetricBank(device)
    torch.cuda.reset_peak_memory_stats(device)

    #--- image metrics, one view at a time ---
    totals = [0.0, 0.0, 0.0]
    for ii in range(len(views)):
        metrics = bank.compute(render(splats, cameras[ii]), views.images[ii:ii + 1].to(device))
        totals = [total + value for total, value in zip(totals, metrics)]
    vram_mb = torch.cuda.max_memory_allocated(device) / 2 ** 20

    #--- speed ---
    for ii in range(len(views)):
        render(splats, cameras[ii])
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(fps_repeats):
        for ii in range(len(views)):
            render(splats, cameras[ii])
    torch.cuda.synchronize(device)
    fps = fps_repeats * len(views) / (time.perf_counter() - start)

    #--- size ---
    with tempfile.TemporaryDirectory() as tmp_dir:
        ply_path = Path(tmp_dir) / 'splats.ply'
        splats.save_to_ply(ply_path)
        file_mb = ply_path.stat().st_size / 2 ** 20

    count = len(views)
    return EvalResult(psnr=totals[0] / count, ssim=totals[1] / count, lpips=totals[2] / count, fps=fps, vram_mb=vram_mb, file_mb=file_mb,
                      num_gaussians=splats.num)
