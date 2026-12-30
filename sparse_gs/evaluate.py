from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from sparse_gs.common import Splats
from sparse_gs.data import FRAMES, load_views
from sparse_gs.evaluation import evaluate_splats


def evaluate(model: Path, data_dir: Path, factor: int, frame: str, output: Path | None, device: str) -> None:
    """Evaluate one scene and report the protocol numbers.

    Args:
        model: Scene to evaluate, a gsplat checkpoint (``.pt``) or a 3DGS PLY.
        data_dir: COLMAP scene directory.
        factor: Image downsampling factor of the evaluation images.
        frame: World frame of the model, ``colmap`` or ``gsplat``.
        output: JSON file for the numbers. Defaults to printing only.
        device: CUDA device.
    """
    result = evaluate_splats(Splats.load(model), load_views(data_dir, factor, frame, 'test'), device)
    print(f'N={result.num_gaussians} PSNR {result.psnr:.2f} SSIM {result.ssim:.4f} LPIPS {result.lpips:.4f} '
          f'FPS {result.fps:.1f} VRAM {result.vram_mb:.0f} MiB size {result.file_mb:.1f} MiB')
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(asdict(result), indent=2))


def parse_args() -> argparse.Namespace:
    """Parse the command line of ``evaluate``."""
    parser = argparse.ArgumentParser(description='Measure image quality, rendering speed, peak memory and PLY size on the test split.')
    parser.add_argument('--model', type=Path, required=True, help='scene to evaluate, gsplat checkpoint (.pt) or 3DGS PLY')
    parser.add_argument('--data-dir', type=Path, required=True, help='COLMAP scene directory with sparse/0 and images')
    parser.add_argument('--factor', type=int, default=1, help='image downsampling factor of the evaluation images')
    parser.add_argument('--frame', required=True, choices=FRAMES, help='original COLMAP or normalised gsplat coordinates')
    parser.add_argument('--output', type=Path, default=None, help='JSON file for the numbers')
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    evaluate(**vars(args))
