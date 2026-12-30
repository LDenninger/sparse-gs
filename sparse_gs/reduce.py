from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sparse_gs.common import Splats
from sparse_gs.data import FRAMES, load_views
from sparse_gs.modules import SparseConfig, reduce_sparse


def reduce(model: Path, data_dir: Path, factor: int, frame: str, rho: float, output: Path, coverage_eps: float, survivor_floor: float, k: int,
           device: str) -> None:
    """Reduce one scene and save the reduced scene with its record.

    Args:
        model: Trained scene, a gsplat checkpoint (``.pt``) or a 3DGS PLY.
        data_dir: COLMAP scene directory the model was trained on.
        factor: Downsampling factor for the COLMAP camera resolution.
        frame: World frame of the model, ``colmap`` or ``gsplat``.
        rho: Retention ratio in (0, 1].
        output: Reduced scene, ``.ply`` or ``.pt``; the record goes to the same path with ``.json``.
        coverage_eps: Share ε of the blending weight Stage I may drop.
        survivor_floor: Lower bound κ on the survivors as a multiple of ρN.
        k: Nearest neighbours per primitive in the merge graph.
        device: CUDA device.
    """
    splats = Splats.load(model)
    views = load_views(data_dir, factor, frame, 'train', load_images=False)
    config = SparseConfig(coverage_eps=coverage_eps, survivor_floor=survivor_floor, k=k)
    reduced, record = reduce_sparse(splats, rho, views.cameras, config, device)
    reduced.save(output)
    output.with_suffix('.json').write_text(json.dumps({'config': asdict(config), 'record': asdict(record)}, indent=2))
    print(f'{record.num_base} -> {record.num_survivors} survivors -> {record.num_output} primitives (target {record.target}) in {record.seconds:.1f} s')
    print(f'saved {output}')


def parse_args() -> argparse.Namespace:
    """Parse the command line of ``reduce``."""
    defaults = SparseConfig()
    parser = argparse.ArgumentParser(description='Reduce a trained scene using COLMAP cameras without reading images.')
    parser.add_argument('--model', type=Path, required=True, help='trained scene, gsplat checkpoint (.pt) or 3DGS PLY')
    parser.add_argument('--data-dir', type=Path, required=True, help='scene directory containing sparse/0 or sparse')
    parser.add_argument('--factor', type=int, default=1, help='camera downsampling factor used in training (default 1)')
    parser.add_argument('--frame', required=True, choices=FRAMES, help='original COLMAP or normalised gsplat coordinates')
    parser.add_argument('--rho', type=float, required=True, help='retention ratio in (0, 1]')
    parser.add_argument('--output', type=Path, required=True, help='reduced scene, .ply or .pt')
    parser.add_argument('--coverage-eps', type=float, default=defaults.coverage_eps, help='uncovered weight fraction for Stage I (default %(default)s)')
    parser.add_argument('--survivor-floor', type=float, default=defaults.survivor_floor, help='minimum survivors as a multiple of the target (default %(default)s)')
    parser.add_argument('--k', type=int, default=defaults.k, help='neighbours per Gaussian in the merge graph (default %(default)s)')
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    reduce(**vars(args))
