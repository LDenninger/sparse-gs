from __future__ import annotations

from dataclasses import dataclass

import torch
from gsplat.rendering import rasterization
from torch import Tensor

from sparse_gs.common.splats import Splats


@dataclass
class Cameras:
    """A batch of pinhole cameras.

    Attributes:
        viewmats: World-to-camera transforms (extrinsics), shape (C, 4, 4).
        Ks: Intrinsics, shape (C, 3, 3).
        width: Image width in pixels.
        height: Image height in pixels.
    """

    viewmats: Tensor
    Ks: Tensor
    width: int
    height: int

    def to(self, device: torch.device | str) -> Cameras:
        """Return a copy with tensors moved to ``device``."""
        return Cameras(self.viewmats.to(device), self.Ks.to(device), self.width, self.height)

    def __len__(self) -> int:
        """Return the number of cameras."""
        return int(self.viewmats.shape[0])

    def __getitem__(self, index: slice | int) -> Cameras:
        """Return the cameras at ``index`` as a batch, also for an integer index."""
        if isinstance(index, int):
            index = slice(index, index + 1)
        return Cameras(self.viewmats[index], self.Ks[index], self.width, self.height)


def render(splats: Splats, cameras: Cameras, colors: Tensor | None = None) -> Tensor:
    """Render ``splats`` into every camera of ``cameras``.

    Args:
        splats: Scene on the same device as ``cameras``.
        cameras: Cameras to render.
        colors: Per-Gaussian RGB in place of the spherical harmonics, shape (N, 3). Defaults to
            the scene's own SH colour at its own degree.

    Returns:
        Rendered colours clamped to [0, 1], shape (C, H, W, 3).
    """
    sh_degree = splats.sh_degree if colors is None else None
    rendered, _, _ = rasterization(
        means=splats.means, quats=splats.quats, scales=splats.scales_act, opacities=splats.alphas,
        colors=splats.colors if colors is None else colors, viewmats=cameras.viewmats, Ks=cameras.Ks,
        width=cameras.width, height=cameras.height, sh_degree=sh_degree, packed=False, rasterize_mode='classic',
    )
    return rendered.clamp(0.0, 1.0)
