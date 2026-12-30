from __future__ import annotations

import numpy as np
import pytest

from sparse_gs.modules.merge import (GaussianArrays, build_knn_edges, convert_quats_to_rotmats, convert_rotmats_to_quats, filter_low_opacity,
                                     merge_pairs, merge_to_count, select_disjoint_pairs)


#---------------------------------------------------------------------
# Fixtures
#---------------------------------------------------------------------
def make_gaussians(num: int, seed: int = 0, num_sh: int = 16) -> GaussianArrays:
    """Return ``num`` random primitives with unit quaternions."""
    rng = np.random.default_rng(seed)
    quats = rng.normal(size=(num, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    return GaussianArrays(means=rng.normal(size=(num, 3)).astype(np.float32), scales=rng.uniform(0.01, 0.2, size=(num, 3)).astype(np.float32),
                          quats=quats, alphas=rng.uniform(0.05, 0.95, size=num).astype(np.float32),
                          colors=rng.normal(size=(num, 3 * num_sh)).astype(np.float32))


def compute_covariances(gaussians: GaussianArrays) -> np.ndarray:
    """Return Σ = R diag(s²) Rᵀ in float64, shape (N, 3, 3)."""
    rotmats = convert_quats_to_rotmats(gaussians.quats).astype(np.float64)
    return rotmats @ np.einsum('ni,ij->nij', gaussians.scales.astype(np.float64) ** 2, np.eye(3)) @ rotmats.transpose(0, 2, 1)


#---------------------------------------------------------------------
# Rotations
#---------------------------------------------------------------------
def test_quaternion_round_trip() -> None:
    """A rotation matrix converted to a quaternion and back is the same rotation."""
    rotmats = convert_quats_to_rotmats(make_gaussians(1000).quats)
    recovered = convert_quats_to_rotmats(convert_rotmats_to_quats(rotmats))
    assert np.abs(recovered - rotmats).max() < 1e-5


#---------------------------------------------------------------------
# Schedule
#---------------------------------------------------------------------
def test_knn_edges_are_unique_and_ordered() -> None:
    """Every edge appears once, with the smaller index first and no self edge."""
    edges = build_knn_edges(make_gaussians(500).means, k=8)
    assert np.all(edges[:, 0] < edges[:, 1])
    assert len(np.unique(edges, axis=0)) == len(edges)


def test_selected_pairs_are_disjoint_and_cheapest_first() -> None:
    """Greedy selection never reuses a primitive and takes the cheapest edge first."""
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int32)
    pairs = select_disjoint_pairs(edges, np.array([3.0, 1.0, 2.0, 0.5], dtype=np.float32), num=4, max_pairs=10)
    assert pairs.tolist() == [[0, 3], [1, 2]]


def test_opacity_cleanup_uses_the_median_when_lower() -> None:
    """The clean-up threshold is min(threshold, median opacity)."""
    gaussians = make_gaussians(5)
    gaussians.alphas[:] = np.array([0.01, 0.02, 0.03, 0.5, 0.6], dtype=np.float32)
    assert filter_low_opacity(gaussians, 0.1).num == 3  # median 0.03 < 0.1
    gaussians.alphas[:] = np.array([0.05, 0.2, 0.3, 0.5, 0.6], dtype=np.float32)
    assert filter_low_opacity(gaussians, 0.1).num == 4


#---------------------------------------------------------------------
# Operator
#---------------------------------------------------------------------
def test_merge_matches_the_moment_matching_formulas() -> None:
    """The merged primitive has the mass-weighted mean, covariance with spread, SH and the over opacity."""
    gaussians = make_gaussians(2)
    merged = merge_pairs(gaussians, np.array([[0, 1]], dtype=np.int32))
    assert merged.num == 1

    masses = (2 * np.pi) ** 1.5 * gaussians.alphas.astype(np.float64) * np.prod(gaussians.scales.astype(np.float64), axis=1)
    shares = masses / masses.sum()
    means = gaussians.means.astype(np.float64)
    mean = shares @ means
    spreads = means - mean
    covariance = sum(shares[ii] * (compute_covariances(gaussians)[ii] + np.outer(spreads[ii], spreads[ii])) for ii in range(2))

    assert np.allclose(merged.means[0], mean, atol=1e-5)
    assert np.allclose(compute_covariances(merged)[0], covariance, rtol=1e-3, atol=1e-7)
    assert np.allclose(merged.colors[0], shares @ gaussians.colors.astype(np.float64), atol=1e-5)
    assert merged.alphas[0] == pytest.approx(gaussians.alphas[0] + gaussians.alphas[1] - gaussians.alphas[0] * gaussians.alphas[1], abs=1e-6)
    assert np.all(np.diff(merged.scales[0]) <= 0)  # axes in decreasing scale
    assert np.linalg.det(convert_quats_to_rotmats(merged.quats))[0] == pytest.approx(1.0, abs=1e-4)


def test_merge_keeps_unpaired_primitives_first() -> None:
    """Unpaired primitives keep their order and the merged ones follow."""
    gaussians = make_gaussians(5)
    merged = merge_pairs(gaussians, np.array([[1, 3]], dtype=np.int32))
    assert merged.num == 4
    assert np.array_equal(merged.means[:3], gaussians.means[[0, 2, 4]])


def test_merge_to_count_reaches_the_target() -> None:
    """The schedule stops at exactly the target count."""
    gaussians = make_gaussians(1000)
    gaussians.alphas[:] = np.maximum(gaussians.alphas, 0.2)  # nothing below the clean-up threshold
    merged, num_passes = merge_to_count(gaussians, target=300, k=16, merge_cap=0.5, opacity_threshold=0.1)
    assert merged.num == 300
    assert num_passes >= 2  # one pass merges at most half of the input


@pytest.mark.parametrize('target', [1, 3, 4, 5])
def test_opacity_cleanup_respects_target(target: int) -> None:
    """Opacity pruning stops at the requested count and keeps the strongest survivors in input order."""
    gaussians = make_gaussians(5)
    gaussians.alphas[:] = [0.02, 0.6, 0.01, 0.5, 0.03]
    merged, passes = merge_to_count(gaussians, target=target, k=16, merge_cap=0.5, opacity_threshold=0.1)
    assert merged.num == target
    if target >= 3:
        assert passes == 0
        indices = np.sort(np.argsort(gaussians.alphas)[-target:])
        assert np.array_equal(merged.means, gaussians.means[indices])
