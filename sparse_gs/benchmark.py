from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from sparse_gs.common import Splats
from sparse_gs.data import DATASETS, FRAMES, SCENES, load_views
from sparse_gs.evaluation import EvalResult, MetricBank, evaluate_splats
from sparse_gs.modules import reduce_sparse

PAPER_RHOS = (0.5, 0.3, 0.2, 0.1, 0.05)


@dataclass
class BenchmarkRow:
    """One row of the results table.

    Attributes:
        scene: Scene name.
        dataset: ``mipnerf360``, ``tandt`` or ``db``.
        rho: Retention ratio, 1 for the unreduced model.
        num_base: Primitives of the trained model.
        num_survivors: Survivors of Stage I, equal to ``num_base`` for the unreduced model.
        num_gaussians: Primitives evaluated.
        psnr: Mean test PSNR, dB.
        ssim: Mean test SSIM.
        lpips: Mean test LPIPS-VGG.
        fps: Rendering speed on the test views.
        vram_mb: Peak rendering memory, MiB.
        file_mb: PLY size, MiB.
        reduce_seconds: Wall-clock of the reduction, 0 for the unreduced model.
    """

    scene: str
    dataset: str
    rho: float
    num_base: int
    num_survivors: int
    num_gaussians: int
    psnr: float
    ssim: float
    lpips: float
    fps: float
    vram_mb: float
    file_mb: float
    reduce_seconds: float


def append_row(row: BenchmarkRow, results_path: Path) -> None:
    """Append ``row`` to the CSV at ``results_path``, writing the header for a new file."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not results_path.exists()
    with results_path.open('a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(row)))
        if is_new:
            writer.writeheader()
        writer.writerow(asdict(row))


def benchmark(model_pattern: str, frame: str, mipnerf360_root: Path | None, tandt_root: Path | None, db_root: Path | None, scenes: list[str],
              rhos: list[float], with_full: bool, results_path: Path, save_root: Path | None, device: str) -> None:
    """Reduce and evaluate every requested scene at every ratio.

    Args:
        model_pattern: Path of a trained model with ``{scene}`` in place of the scene name.
        frame: World frame of the models, ``colmap`` or ``gsplat``.
        mipnerf360_root: Directory holding the Mip-NeRF 360 scenes.
        tandt_root: Directory holding the Tanks and Temples scenes.
        db_root: Directory holding the Deep Blending scenes.
        scenes: Scenes to run, from the benchmark table.
        rhos: Retention ratios.
        with_full: Also evaluate the unreduced model.
        results_path: CSV the rows are appended to.
        save_root: Directory for the reduced PLYs, ``<scene>/rho<rho>.ply``. Defaults to not saving.
        device: CUDA device.

    Raises:
        ValueError: When the root of a requested scene's dataset is missing.
    """
    dataset_roots = {'mipnerf360': mipnerf360_root, 'tandt': tandt_root, 'db': db_root}
    bank = MetricBank(device)
    for name in scenes:
        spec = SCENES[name]
        dataset_root = dataset_roots[spec.dataset]
        if dataset_root is None:
            raise ValueError(f'scene {name} needs --{spec.dataset}-root')
        data_dir = dataset_root / name
        splats = Splats.load(Path(model_pattern.format(scene=name)))
        train_views = load_views(data_dir, spec.factor, frame, 'train', load_images=False)
        test_views = load_views(data_dir, spec.factor, frame, 'test')

        if with_full:
            result = evaluate_splats(splats, test_views, device, metric_bank=bank)
            append_row(BenchmarkRow(name, spec.dataset, 1.0, splats.num, splats.num, reduce_seconds=0.0, **_metric_fields(result)), results_path)
            print(f'{name} full: PSNR {result.psnr:.2f}')
        for rho in rhos:
            reduced, record = reduce_sparse(splats, rho, train_views.cameras, device=device)
            if save_root is not None:
                reduced.save_to_ply(save_root / name / f'rho{rho}.ply')
            result = evaluate_splats(reduced, test_views, device, metric_bank=bank)
            append_row(BenchmarkRow(name, spec.dataset, rho, record.num_base, record.num_survivors, reduce_seconds=record.seconds, **_metric_fields(result)),
                       results_path)
            print(f'{name} rho={rho}: {record.num_base} -> {record.num_survivors} -> {record.num_output}, PSNR {result.psnr:.2f}, {record.seconds:.1f} s')


def _metric_fields(result: EvalResult) -> dict[str, float | int]:
    """Return the evaluation fields a ``BenchmarkRow`` takes from an ``EvalResult``."""
    fields = asdict(result)
    return {name: fields[name] for name in ('num_gaussians', 'psnr', 'ssim', 'lpips', 'fps', 'vram_mb', 'file_mb')}


def parse_args() -> argparse.Namespace:
    """Parse the command line of ``benchmark``."""
    parser = argparse.ArgumentParser(description='Reduce and evaluate multiple scenes and append one CSV row per scene and retention ratio.')
    parser.add_argument('--model-pattern', required=True, help='path of a trained model with {scene}, e.g. models/{scene}/point_cloud.ply')
    parser.add_argument('--frame', required=True, choices=FRAMES, help='original COLMAP or normalised gsplat coordinates')
    for dataset in DATASETS:
        parser.add_argument(f'--{dataset}-root', type=Path, help=f'directory containing the {dataset} scenes')
    parser.add_argument('--scenes', nargs='+', default=list(SCENES), choices=list(SCENES), metavar='SCENE', help='scenes to run (default all 13)')
    parser.add_argument('--rhos', nargs='+', type=float, default=list(PAPER_RHOS), help='retention ratios (default %(default)s)')
    parser.add_argument('--with-full', action='store_true', help='also evaluate the unreduced models')
    parser.add_argument('--results-path', type=Path, default=Path('results/benchmark.csv'))
    parser.add_argument('--save-root', type=Path, default=None, help='directory for the reduced PLYs')
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    benchmark(**vars(args))
