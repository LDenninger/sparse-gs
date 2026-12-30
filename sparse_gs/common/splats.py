from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from gsplat import export_splats
from plyfile import PlyData
from torch import Tensor


#---------------------------------------------------------------------
# Container
#---------------------------------------------------------------------
@dataclass
class Splats:
    """Raw-parameter 3DGS scene.

    Attributes:
        means: Gaussian centres, shape (N, 3).
        scales: Log standard deviations along the local axes, shape (N, 3).
        quats: Unnormalised rotation quaternions in wxyz order, shape (N, 4).
        opacities: Logit opacities, shape (N,).
        sh0: Zeroth-order spherical-harmonics colour, shape (N, 1, 3).
        shN: Higher-order spherical-harmonics colour, shape (N, K, 3), K = (deg+1)² − 1.
    """

    means: Tensor
    scales: Tensor
    quats: Tensor
    opacities: Tensor
    sh0: Tensor
    shN: Tensor

    #--- derived quantities ---
    @property
    def num(self) -> int:
        """Return the number of Gaussians."""
        return int(self.means.shape[0])

    @property
    def sh_degree(self) -> int:
        """Return the spherical-harmonics degree implied by the shape of ``shN``."""
        return int(round((self.shN.shape[1] + 1) ** 0.5)) - 1

    @property
    def scales_act(self) -> Tensor:
        """Return linear standard deviations, shape (N, 3)."""
        return torch.exp(self.scales)

    @property
    def alphas(self) -> Tensor:
        """Return opacities in (0, 1), shape (N,)."""
        return torch.sigmoid(self.opacities)

    @property
    def colors(self) -> Tensor:
        """Return the full SH coefficient tensor, shape (N, (deg+1)², 3)."""
        return torch.cat([self.sh0, self.shN], dim=1)

    #--- structural operations ---
    def subset(self, index: Tensor) -> Splats:
        """Return the Gaussians selected by ``index`` (a bool mask or integer indices)."""
        return Splats(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def to(self, device: torch.device | str) -> Splats:
        """Return a copy with every tensor moved to ``device``."""
        return Splats(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def detach(self) -> Splats:
        """Return a copy with every tensor detached from autograd."""
        return Splats(**{f.name: getattr(self, f.name).detach() for f in fields(self)})

    def as_dict(self) -> dict[str, Tensor]:
        """Return the fields as a plain dict, which is the gsplat ``splats`` state-dict layout."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @staticmethod
    def from_dict(state: dict[str, Tensor]) -> Splats:
        """Build a container from a gsplat ``splats`` state dict."""
        return Splats(**{f.name: state[f.name] for f in fields(Splats)})

    @staticmethod
    def from_activated(means: Tensor, scales_act: Tensor, quats: Tensor, alphas: Tensor, sh0: Tensor, shN: Tensor) -> Splats:
        """Build a container from linear standard deviations and opacities in (0, 1)."""
        alphas = alphas.clamp(1e-6, 1 - 1e-6)
        return Splats(means=means, scales=torch.log(scales_act.clamp_min(1e-12)), quats=quats, opacities=torch.logit(alphas), sh0=sh0, shN=shN)

    #--- file IO ---
    @staticmethod
    def load(path: Path, device: torch.device | str = 'cpu') -> Splats:
        """Load a scene from a gsplat checkpoint (``.pt``) or a 3DGS PLY (``.ply``)."""
        if path.suffix == '.ply':
            return Splats.load_from_ply(path, device)
        return Splats.load_from_ckpt(path, device)

    def save(self, path: Path) -> None:
        """Write the scene as a 3DGS PLY (``.ply``) or a gsplat checkpoint (any other suffix)."""
        if path.suffix == '.ply':
            self.save_to_ply(path)
        else:
            self.save_to_ckpt(path)

    @staticmethod
    def load_from_ckpt(ckpt_path: Path, device: torch.device | str = 'cpu') -> Splats:
        """Load the ``splats`` state dict of a gsplat trainer checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        return Splats.from_dict(ckpt['splats'])

    def save_to_ckpt(self, ckpt_path: Path, step: int = 0) -> None:
        """Write a checkpoint that gsplat's trainer and this container both load."""
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'step': step, 'splats': {key: value.detach().cpu() for key, value in self.as_dict().items()}}, ckpt_path)

    def save_to_ply(self, ply_path: Path) -> None:
        """Write a 3DGS PLY through ``gsplat.export_splats``."""
        ply_path.parent.mkdir(parents=True, exist_ok=True)
        export_splats(means=self.means.detach(), scales=self.scales.detach(), quats=self.quats.detach(), opacities=self.opacities.detach(),
                      sh0=self.sh0.detach(), shN=self.shN.detach(), format='ply', save_to=str(ply_path))

    @staticmethod
    def load_from_ply(ply_path: Path, device: torch.device | str = 'cpu') -> Splats:
        """Read a 3DGS PLY (raw log-scales, logit opacities, channel-major ``f_rest``)."""
        vertex = PlyData.read(str(ply_path))['vertex']
        names = vertex.data.dtype.names

        def stack(prefix: str, count: int) -> np.ndarray:
            return np.stack([vertex[f'{prefix}{ii}'] for ii in range(count)], axis=1).astype(np.float32)

        num_rest = sum(1 for name in names if name.startswith('f_rest_'))
        means = np.stack([vertex['x'], vertex['y'], vertex['z']], axis=1).astype(np.float32)  # (N, 3)
        sh0 = stack('f_dc_', 3)[:, None, :]  # (N, 1, 3)
        if num_rest:
            shN = stack('f_rest_', num_rest).reshape(-1, 3, num_rest // 3).transpose(0, 2, 1)  # (N, K, 3)
        else:
            shN = np.zeros((len(means), 0, 3), np.float32)
        return Splats(
            means=torch.from_numpy(means), scales=torch.from_numpy(stack('scale_', 3)), quats=torch.from_numpy(stack('rot_', 4)),
            opacities=torch.from_numpy(np.asarray(vertex['opacity'], dtype=np.float32)), sh0=torch.from_numpy(sh0),
            shN=torch.from_numpy(np.ascontiguousarray(shN)),
        ).to(device)
