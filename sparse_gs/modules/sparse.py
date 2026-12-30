from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from sparse_gs.common import Cameras, Splats
from sparse_gs.modules.merge import GaussianArrays, merge_to_count
from sparse_gs.modules.visibility import accumulate_blending_weights, count_coverage, keep_top, score_primitives


@dataclass
class SparseConfig:
    """Settings of the reduction, defaulting to the values of the paper.

    Attributes:
        coverage_eps: Share ε of the total blending weight Stage I may drop when it sets K.
        survivor_floor: Lower bound κ on the survivor count as a multiple of ρN.
        volume_power: Exponent γ of the volume factor of the prune score.
        k: Nearest neighbours per primitive in the merge graph.
        merge_cap: Largest number of pairs per merge pass, as a fraction of the survivor count.
        opacity_threshold: Drop survivors below min(threshold, median opacity) before merging,
            keeping at least the target count.
    """

    coverage_eps: float = 0.05
    survivor_floor: float = 3.0
    volume_power: float = 0.1
    k: int = 16
    merge_cap: float = 0.5
    opacity_threshold: float = 0.1


@dataclass
class SparseRecord:
    """What one reduction did.

    Attributes:
        rho: Requested retention ratio.
        num_base: Primitives N of the input scene.
        target: Requested count M.
        coverage_count: Coverage count K_ε of the blending weights.
        num_survivors: Survivors K of Stage I.
        num_merge_passes: Merge passes of Stage II.
        num_output: Primitives of the reduced scene.
        seconds: Wall-clock of the reduction, CUDA-synchronised.
    """

    rho: float
    num_base: int
    target: int
    coverage_count: int
    num_survivors: int
    num_merge_passes: int
    num_output: int
    seconds: float


def count_target(num: int, rho: float) -> int:
    """Return the primitive count max(1, round(ρ · ``num``))."""
    if num < 1:
        raise ValueError('the input scene is empty')
    if not 0 < rho <= 1:
        raise ValueError('rho must be in (0, 1]')
    return max(1, int(round(rho * num)))


def merge_splats(splats: Splats, target: int, config: SparseConfig = SparseConfig()) -> tuple[Splats, int]:
    """Run Stage II on the CPU: merge ``splats`` down to ``target`` primitives.

    Args:
        splats: Survivors of Stage I.
        target: Final primitive count M.
        config: Merge settings (``k``, ``merge_cap``, ``opacity_threshold``).

    Returns:
        The merged scene on the CPU, with unit quaternions.
        The number of merge passes.
    """
    cpu = splats.to('cpu').detach()
    colors = cpu.colors  # (K, (deg+1)², 3)
    gaussians = GaussianArrays(cpu.means.numpy(), cpu.scales_act.numpy(), torch.nn.functional.normalize(cpu.quats, dim=-1).numpy(),
                               cpu.alphas.numpy(), colors.reshape(cpu.num, -1).numpy())
    merged, num_passes = merge_to_count(gaussians, target, config.k, config.merge_cap, config.opacity_threshold)
    merged_colors = torch.from_numpy(np.ascontiguousarray(merged.colors)).reshape(merged.num, colors.shape[1], 3)  # (M, (deg+1)², 3)
    reduced = Splats.from_activated(torch.from_numpy(merged.means), torch.from_numpy(merged.scales), torch.from_numpy(merged.quats),
                                    torch.from_numpy(np.clip(merged.alphas, 0.0, 1.0)), merged_colors[:, :1], merged_colors[:, 1:])
    return reduced, num_passes


def reduce_sparse(splats: Splats, rho: float, cameras: Cameras, config: SparseConfig = SparseConfig(),
                  device: torch.device | str = 'cuda') -> tuple[Splats, SparseRecord]:
    """Reduce ``splats`` to max(1, round(ρN)) primitives that render like the original from ``cameras``.

    Args:
        splats: Scene to reduce, in the world frame of ``cameras``.
        rho: Retention ratio in (0, 1].
        cameras: Target cameras, usually the training cameras of the scene.
        config: Stage settings. Defaults to the paper's.
        device: CUDA device that renders the blending weights.

    Returns:
        The reduced scene on ``device``.
        The reduction record.
    """
    device = torch.device(device) if isinstance(device, str) else device
    start = time.perf_counter()
    target = count_target(splats.num, rho)
    splats = splats.to(device)

    #--- Stage I: visibility prune ---
    weights = accumulate_blending_weights(splats, cameras.to(device))
    coverage_count = count_coverage(weights, config.coverage_eps)
    num_survivors = min(splats.num, max(target, coverage_count, round(config.survivor_floor * rho * splats.num)))
    survivors = keep_top(splats, score_primitives(splats, weights, config.volume_power), num_survivors)

    #--- Stage II: merge ---
    num_passes = 0
    reduced = survivors
    if survivors.num > target:
        reduced, num_passes = merge_splats(survivors, target, config)
        reduced = reduced.to(device)

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    record = SparseRecord(rho=rho, num_base=splats.num, target=target, coverage_count=coverage_count, num_survivors=survivors.num,
                          num_merge_passes=num_passes, num_output=reduced.num, seconds=time.perf_counter() - start)
    return reduced, record
