<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/title-light.svg">
    <img src="assets/title-light.svg" width="100%" alt="SPARSE: Training-Free Splat Pruning And Merging with Ray and Spatial Error Bounds">
  </picture>
</h1>

<p align="center">
  <a href="https://luisdenninger.com/">Luis Denninger</a> &nbsp;·&nbsp;
  <a href="https://dominikmuhle.github.io/">Dominik Muhle</a> &nbsp;·&nbsp;
  <a href="https://cvai.cit.tum.de/members/cremers">Daniel Cremers</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.45159"><img src="assets/arxiv.svg" alt="arXiv:2612.45159" height="20"></a>&nbsp;
  <a href="https://ldenninger.github.io/sparse-gs/"><img src="assets/project-page.svg" alt="Project page" height="20"></a>
</p>

<p align="center">
  <a href="https://ldenninger.github.io/sparse-gs/#method"><img src="assets/teaser.avif" width="100%" alt="SPARSE demo showing visibility pruning and moment-matched merging of 3D Gaussians"></a>
</p>

SPARSE reduces a trained 3D Gaussian Splatting scene to a target number of Gaussians without training images or fine-tuning.
It prunes Gaussians that contribute little to the target views, then merges nearby pairs by matching their moments.

## Installation

Use Linux with an NVIDIA GPU, a CUDA toolkit compatible with PyTorch, Python 3.10+ and `uv`.

```bash
git clone https://github.com/LDenninger/sparse-gs.git
cd sparse-gs
uv sync --locked
```

The first render compiles the CUDA kernels.

## Quick start

Reduce a scene to 10% of its original Gaussian count.

```bash
uv run sparse-gs reduce \
    --model results/garden/ckpts/ckpt_29999_rank0.pt \
    --data-dir data/mipnerf360/garden --frame gsplat --factor 4 \
    --rho 0.1 --output reduced/garden.ply
```

Both input and output support gsplat checkpoints (`.pt`) and 3DGS PLY files (`.ply`).
The command also writes `reduced/garden.json` with the configuration, counts and runtime.

- `--data-dir` points to a scene with a binary or text COLMAP model in `sparse/0` or `sparse`. Use undistorted pinhole cameras.
- `--frame` must match the model. Use `colmap` for the original reconstruction or `gsplat` for normalised coordinates. The latter also requires the sparse 3D points.
- `--factor` downsamples the camera resolution to match training. The default is 1.
- `--rho` sets the target to `max(1, round(rho * N))` for a scene with `N` Gaussians.

Run `uv run sparse-gs reduce --help` for the pruning and merging settings.

## Evaluation and benchmarks

Evaluation requires the scene images in `images/` and, for downsampled views, `images_<factor>/`.
The test split contains every eighth view in filename order, starting with the first. Reduction uses the remaining poses.

```bash
uv run sparse-gs evaluate \
    --model reduced/garden.ply \
    --data-dir data/mipnerf360/garden --frame gsplat --factor 4 \
    --output reduced/garden_metrics.json
```

The benchmark evaluates 13 scenes at retention ratios of 50%, 30%, 20%, 10% and 5%.
It appends PSNR, SSIM, LPIPS-VGG, rendering speed, peak memory, PLY size, Gaussian counts and reduction time to a CSV file.

```bash
uv run sparse-gs benchmark \
    --model-pattern "results/{scene}/ckpts/ckpt_29999_rank0.pt" --frame gsplat \
    --mipnerf360-root data/mipnerf360 --tandt-root data/tandt --db-root data/db \
    --with-full --results-path results/benchmark.csv
```

Use `--scenes garden room` to select scenes and `--rhos 0.1` to run a single retention ratio.

## Citation

```bibtex
@misc{denninger2026sparse,
  title         = {{SPARSE}: Training-Free Splat Pruning And Merging with Ray and Spatial Error Bounds},
  author        = {Denninger, Luis and Muhle, Dominik and Cremers, Daniel},
  year          = {2026},
  eprint        = {2612.45159},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.45159},
  url           = {https://arxiv.org/abs/2612.45159}
}
```

## License

[Apache License 2.0](LICENSE)
