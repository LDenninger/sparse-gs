from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from sparse_gs.common import Splats
from sparse_gs.data.colmap import compute_similarity_from_cameras, load_views, transform_camera_poses


def test_ply_round_trip(tmp_path: Path) -> None:
    """A scene written as PLY and read back is unchanged."""
    generator = torch.Generator().manual_seed(0)
    splats = Splats(means=torch.randn(50, 3, generator=generator), scales=torch.randn(50, 3, generator=generator),
                    quats=torch.randn(50, 4, generator=generator), opacities=torch.randn(50, generator=generator),
                    sh0=torch.randn(50, 1, 3, generator=generator), shN=torch.randn(50, 15, 3, generator=generator))
    splats.save(tmp_path / 'scene.ply')
    loaded = Splats.load(tmp_path / 'scene.ply')
    for name, tensor in splats.as_dict().items():
        assert torch.allclose(getattr(loaded, name), tensor), name


def test_similarity_keeps_poses_rigid() -> None:
    """Normalised camera poses keep orthonormal rotations, and the median camera distance becomes 1."""
    rng = np.random.default_rng(0)
    camera_poses = np.tile(np.eye(4), (20, 1, 1))
    for ii in range(20):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        camera_poses[ii, :3, :3] = rotation * np.sign(np.linalg.det(rotation))
        camera_poses[ii, :3, 3] = rng.normal(size=3) * 5.0
    normalized = transform_camera_poses(compute_similarity_from_cameras(camera_poses), camera_poses.copy())
    rotations = normalized[:, :3, :3]
    assert np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-8)
    assert np.isclose(np.median(np.linalg.norm(normalized[:, :3, 3], axis=1)), 1.0, atol=0.5)


@pytest.mark.parametrize('frame', ['colmap', 'gsplat'])
def test_camera_only_views_match_resized_images(tmp_path: Path, frame: str) -> None:
    """The same cameras are returned with and without images, including rounding at odd resolutions."""
    model = tmp_path / 'sparse' / '0'
    model.mkdir(parents=True)
    (model / 'cameras.txt').write_text('1 PINHOLE 63 48 52 50 31 24\n')
    (model / 'images.txt').write_text('2 1 0 0 0 1 0 0 1 b.png\n0 0 1\n1 1 0 0 0 -1 0 0 1 a.png\n0 0 2\n')
    (model / 'points3D.txt').write_text('1 0 0 2 0 0 0 0\n2 1 0 0 0 0 0 0\n3 0 2 1 0 0 0 0\n')

    views = load_views(tmp_path, factor=2, frame=frame, split='train', load_images=False)
    assert views.image_names == ['b.png']
    assert views.images.numel() == 0
    assert (views.cameras.width, views.cameras.height) == (32, 24)
    assert views.cameras.Ks[0, 0, 0].item() == pytest.approx(26 * 32 / 31)

    for folder, size in [('images', (63, 48)), ('images_2', (32, 24))]:
        (tmp_path / folder).mkdir()
        for name in ('a.png', 'b.png'):
            Image.new('RGB', size).save(tmp_path / folder / name)
    loaded = load_views(tmp_path, factor=2, frame=frame, split='train')
    assert loaded.images.shape == (1, 24, 32, 3)
    assert torch.equal(views.cameras.Ks, loaded.cameras.Ks)
    assert torch.equal(views.cameras.viewmats, loaded.cameras.viewmats)


def test_colmap_views_with_empty_observations(tmp_path: Path) -> None:
    """An empty observation line preserves the next pose in a camera-only reconstruction."""
    model = tmp_path / 'sparse'
    model.mkdir()
    (model / 'cameras.txt').write_text('1 SIMPLE_PINHOLE 640 480 400 320 240\n')
    (model / 'images.txt').write_text('1 1 0 0 0 0 0 0 1 a.jpg\n\n2 1 0 0 0 1 0 0 1 b.jpg\n\n')
    views = load_views(tmp_path, factor=1, frame='colmap', split='train', load_images=False)
    assert views.image_names == ['b.jpg']
    assert torch.equal(views.cameras.Ks[0], torch.tensor([[400., 0., 320.], [0., 400., 240.], [0., 0., 1.]]))
