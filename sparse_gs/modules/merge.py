from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

TWO_PI_32 = (2.0 * np.pi) ** 1.5


@dataclass
class GaussianArrays:
    """Activated primitives as float32 arrays, the working form of the merge.

    Attributes:
        means: Centres, shape (N, 3).
        scales: Linear standard deviations, shape (N, 3).
        quats: Unit quaternions in wxyz order, shape (N, 4).
        alphas: Opacities in (0, 1), shape (N,).
        colors: Flattened SH coefficients, shape (N, 3K).
    """

    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    alphas: np.ndarray
    colors: np.ndarray

    @property
    def num(self) -> int:
        """Return the number of primitives."""
        return int(self.means.shape[0])

    def subset(self, index: np.ndarray) -> GaussianArrays:
        """Return the primitives selected by ``index`` (a bool mask or integer indices)."""
        return GaussianArrays(self.means[index], self.scales[index], self.quats[index], self.alphas[index], self.colors[index])


#---------------------------------------------------------------------
# Rotations
#---------------------------------------------------------------------
def convert_quats_to_rotmats(quats: np.ndarray) -> np.ndarray:
    """Return the rotation matrices of wxyz quaternions (shape (N, 4)), shape (N, 3, 3), float32."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    rotmats = np.empty((quats.shape[0], 3, 3), dtype=np.float32)
    rotmats[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rotmats[:, 0, 1] = 2 * (x * y - w * z)
    rotmats[:, 0, 2] = 2 * (x * z + w * y)
    rotmats[:, 1, 0] = 2 * (x * y + w * z)
    rotmats[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rotmats[:, 1, 2] = 2 * (y * z - w * x)
    rotmats[:, 2, 0] = 2 * (x * z - w * y)
    rotmats[:, 2, 1] = 2 * (y * z + w * x)
    rotmats[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return rotmats


def convert_rotmats_to_quats(rotmats: np.ndarray) -> np.ndarray:
    """Return unit wxyz quaternions of rotation matrices (shape (N, 3, 3)), shape (N, 4), float32.

    A positive trace selects the scalar component. Otherwise, start from the largest diagonal entry.
    """
    quats = np.empty((rotmats.shape[0], 4), dtype=np.float32)
    m00, m11, m22 = rotmats[:, 0, 0], rotmats[:, 1, 1], rotmats[:, 2, 2]
    trace = m00 + m11 + m22
    mask_trace = trace > 0
    mask_00 = (m00 > m11) & (m00 > m22) & ~mask_trace
    mask_11 = (m11 > m22) & ~mask_trace & ~mask_00
    mask_22 = ~mask_trace & ~mask_00 & ~mask_11

    #--- recover the remaining components from off-diagonal sums and differences ---
    if np.any(mask_trace):
        rot, scale = rotmats[mask_trace], np.sqrt(trace[mask_trace] + 1.0) * 2.0
        quats[mask_trace] = np.stack([0.25 * scale, (rot[:, 2, 1] - rot[:, 1, 2]) / scale, (rot[:, 0, 2] - rot[:, 2, 0]) / scale,
                                      (rot[:, 1, 0] - rot[:, 0, 1]) / scale], axis=1)
    if np.any(mask_00):
        rot = rotmats[mask_00]
        scale = np.sqrt(1.0 + rot[:, 0, 0] - rot[:, 1, 1] - rot[:, 2, 2]) * 2.0
        quats[mask_00] = np.stack([(rot[:, 2, 1] - rot[:, 1, 2]) / scale, 0.25 * scale, (rot[:, 0, 1] + rot[:, 1, 0]) / scale,
                                   (rot[:, 0, 2] + rot[:, 2, 0]) / scale], axis=1)
    if np.any(mask_11):
        rot = rotmats[mask_11]
        scale = np.sqrt(1.0 + rot[:, 1, 1] - rot[:, 0, 0] - rot[:, 2, 2]) * 2.0
        quats[mask_11] = np.stack([(rot[:, 0, 2] - rot[:, 2, 0]) / scale, (rot[:, 0, 1] + rot[:, 1, 0]) / scale, 0.25 * scale,
                                   (rot[:, 1, 2] + rot[:, 2, 1]) / scale], axis=1)
    if np.any(mask_22):
        rot = rotmats[mask_22]
        scale = np.sqrt(1.0 + rot[:, 2, 2] - rot[:, 0, 0] - rot[:, 1, 1]) * 2.0
        quats[mask_22] = np.stack([(rot[:, 1, 0] - rot[:, 0, 1]) / scale, (rot[:, 0, 2] + rot[:, 2, 0]) / scale, (rot[:, 1, 2] + rot[:, 2, 1]) / scale,
                                   0.25 * scale], axis=1)
    return quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)


#---------------------------------------------------------------------
# Schedule
#---------------------------------------------------------------------
def filter_low_opacity(gaussians: GaussianArrays, threshold: float, min_count: int = 0) -> GaussianArrays:
    """Drop primitives below min(``threshold``, median opacity), keeping at least ``min_count`` in input order."""
    threshold = min(threshold, float(np.median(gaussians.alphas)))
    keep = gaussians.alphas >= threshold
    if np.count_nonzero(keep) < min_count:
        strongest = np.argsort(-gaussians.alphas, kind='stable')[:min_count]
        keep[strongest] = True
    return gaussians.subset(np.flatnonzero(keep))


def build_knn_edges(means: np.ndarray, k: int) -> np.ndarray:
    """Return the undirected k-nearest-neighbour edges of the centres (shape (N, 3)), shape (E, 2), with i < j, unique."""
    _, neighbours = cKDTree(means).query(means, k=k + 1, workers=-1)
    neighbours = neighbours[:, 1:]  # (N, k), the query point itself comes first
    first = np.repeat(np.arange(means.shape[0], dtype=np.int32), k)
    second = neighbours.reshape(-1).astype(np.int32)
    lower, upper = np.minimum(first, second), np.maximum(first, second)
    distinct = lower != upper
    return np.unique(np.stack([lower[distinct], upper[distinct]], axis=1), axis=0).astype(np.int32)


def select_disjoint_pairs(edges: np.ndarray, costs: np.ndarray, num: int, max_pairs: int) -> np.ndarray:
    """Select disjoint pairs greedily in order of increasing cost.

    Args:
        edges: Candidate pairs, shape (E, 2).
        costs: Cost of every edge, shape (E,). Non-finite costs are skipped.
        num: Number of primitives the edges index.
        max_pairs: Largest number of pairs to select.

    Returns:
        The selected pairs, shape (P, 2).
    """
    valid = np.nonzero(np.isfinite(costs))[0]
    order = valid[np.argsort(costs[valid], kind='mergesort')]  # stable, so ties keep the edge order
    used = np.zeros(num, dtype=bool)
    pairs = []
    for edge in order:
        first, second = int(edges[edge, 0]), int(edges[edge, 1])
        if used[first] or used[second]:
            continue
        used[first] = used[second] = True
        pairs.append((first, second))
        if len(pairs) >= max_pairs:
            break
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 2)


#---------------------------------------------------------------------
# Merge operator
#---------------------------------------------------------------------
def merge_pairs(gaussians: GaussianArrays, pairs: np.ndarray) -> GaussianArrays:
    """Replace every pair by its moment-matched Gaussian.

    With masses mᵢ = (2π)^(3/2) αᵢ ∏ₖ sᵢₖ and shares πᵢ = mᵢ / (mᵢ + mⱼ), the merged primitive has
    mean μ = πᵢμᵢ + πⱼμⱼ, covariance Σ = πᵢ(Σᵢ + dᵢdᵢᵀ) + πⱼ(Σⱼ + dⱼdⱼᵀ) with dᵢ = μᵢ − μ, SH
    coefficients πᵢhᵢ + πⱼhⱼ and opacity αᵢ + αⱼ − αᵢαⱼ.

    Args:
        gaussians: Primitives of the current pass.
        pairs: Disjoint pairs, shape (P, 2).

    Returns:
        The unpaired primitives in their order, followed by the P merged ones.
    """
    first, second = pairs[:, 0], pairs[:, 1]
    means, scales, alphas, colors = gaussians.means, gaussians.scales, gaussians.alphas, gaussians.colors

    #--- covariances and masses of the members ---
    covariances = []
    for member in (first, second):
        rotmats = convert_quats_to_rotmats(gaussians.quats[member])  # (P, 3, 3)
        covariances.append((rotmats * (scales[member] * scales[member]).astype(np.float32)[:, None, :]) @ np.transpose(rotmats, (0, 2, 1)))
    mass_first = TWO_PI_32 * alphas[first] * np.prod(scales[first], axis=1).astype(np.float32) + np.float32(1e-12)
    mass_second = TWO_PI_32 * alphas[second] * np.prod(scales[second], axis=1).astype(np.float32) + np.float32(1e-12)
    total = np.maximum(mass_first + mass_second, 1e-12)

    #--- moment matching ---
    merged_means = (mass_first[:, None] * means[first] + mass_second[:, None] * means[second]) / total[:, None]  # (P, 3)
    spread_first = (means[first] - merged_means).astype(np.float32)
    spread_second = (means[second] - merged_means).astype(np.float32)
    covariance_first = covariances[0] + spread_first[:, :, None] * spread_first[:, None, :]
    covariance_second = covariances[1] + spread_second[:, :, None] * spread_second[:, None, :]
    merged_cov = (mass_first[:, None, None] * covariance_first + mass_second[:, None, None] * covariance_second) / total[:, None, None]  # (P, 3, 3)
    merged_cov = 0.5 * (merged_cov + np.transpose(merged_cov, (0, 2, 1))) + np.eye(3, dtype=np.float32)[None, :, :] * 1e-8

    #--- back to scales and a proper rotation, axes in decreasing scale ---
    eigenvalues, eigenvectors = np.linalg.eigh(merged_cov)
    eigenvalues = np.maximum(eigenvalues, 1e-18).astype(np.float32)
    order = np.argsort(eigenvalues, axis=1)[:, ::-1]
    eigenvalues = np.take_along_axis(eigenvalues, order, axis=1)
    eigenvectors = np.take_along_axis(eigenvectors, order[:, None, :], axis=2)
    flip = np.linalg.det(eigenvectors).astype(np.float32) < 0
    eigenvectors[flip, :, 2] *= -1.0
    merged_scales = np.sqrt(eigenvalues).astype(np.float32)
    merged_quats = convert_rotmats_to_quats(eigenvectors.astype(np.float32))

    #--- opacity and colour ---
    merged_alphas = (alphas[first] + alphas[second] - alphas[first] * alphas[second]).astype(np.float32)
    merged_colors = ((mass_first[:, None] * colors[first] + mass_second[:, None] * colors[second]) / total[:, None]).astype(np.float32)

    keep = np.ones(gaussians.num, dtype=bool)
    keep[first] = False
    keep[second] = False
    rest = gaussians.subset(keep)
    return GaussianArrays(np.concatenate([rest.means, merged_means.astype(np.float32)]), np.concatenate([rest.scales, merged_scales]),
                          np.concatenate([rest.quats, merged_quats]), np.concatenate([rest.alphas, merged_alphas]),
                          np.concatenate([rest.colors, merged_colors]))


#---------------------------------------------------------------------
# Stage II
#---------------------------------------------------------------------
def merge_to_count(gaussians: GaussianArrays, target: int, k: int, merge_cap: float, opacity_threshold: float) -> tuple[GaussianArrays, int]:
    """Merge nearest pairs in passes until ``target`` primitives remain.

    Args:
        gaussians: Survivors of Stage I.
        target: Final primitive count M.
        k: Nearest neighbours per primitive in the candidate graph.
        merge_cap: Largest number of pairs per pass, as a fraction of the input count.
        opacity_threshold: Drop opacity below min(``opacity_threshold``, median opacity) before the
            first pass, stopping at ``target``.

    Returns:
        The ``target`` remaining primitives.
        The number of passes.

    Raises:
        ValueError: If the target is outside the input count.
        RuntimeError: If no finite pair remains before reaching the target.
    """
    if not 1 <= target <= gaussians.num:
        raise ValueError(f'target must be between 1 and {gaussians.num}')
    if target == gaussians.num:
        return gaussians, 0
    max_pairs = max(1, int(merge_cap * gaussians.num))
    gaussians = filter_low_opacity(gaussians, opacity_threshold, min_count=target)
    num_passes = 0
    while gaussians.num > target:
        edges = build_knn_edges(gaussians.means, min(max(1, k), gaussians.num - 1))
        costs = np.sum((gaussians.means[edges[:, 0]] - gaussians.means[edges[:, 1]]) ** 2, axis=1).astype(np.float32)  # (E,), D(i, j) = ‖μᵢ − μⱼ‖²
        pairs = select_disjoint_pairs(edges, costs, gaussians.num, min(gaussians.num - target, max_pairs))
        if pairs.shape[0] == 0:
            raise RuntimeError(f'no finite pair left to merge at {gaussians.num} primitives (target {target})')
        gaussians = merge_pairs(gaussians, pairs)
        num_passes += 1
    return gaussians, num_passes
