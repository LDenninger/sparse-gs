from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from sparse_gs.common import Cameras

FRAMES = ('colmap', 'gsplat')
PINHOLE_MODELS = {0: 'SIMPLE_PINHOLE', 1: 'PINHOLE'}
NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}  # COLMAP camera model id → parameter count
MODEL_IDS = {'SIMPLE_PINHOLE': 0, 'PINHOLE': 1, 'SIMPLE_RADIAL': 2, 'RADIAL': 3, 'OPENCV': 4, 'OPENCV_FISHEYE': 5, 'FULL_OPENCV': 6, 'FOV': 7,
             'SIMPLE_RADIAL_FISHEYE': 8, 'RADIAL_FISHEYE': 9, 'THIN_PRISM_FISHEYE': 10}


#---------------------------------------------------------------------
# COLMAP model
#---------------------------------------------------------------------
@dataclass
class ColmapCamera:
    """One COLMAP camera.

    Attributes:
        model_id: COLMAP camera model id (0 SIMPLE_PINHOLE, 1 PINHOLE, ...).
        width: Image width of the reconstruction in pixels.
        height: Image height of the reconstruction in pixels.
        params: Model parameters in COLMAP order, shape (P,).
    """

    model_id: int
    width: int
    height: int
    params: np.ndarray


@dataclass
class ColmapModel:
    """Cameras, registered images and 3D points of a reconstruction.

    Attributes:
        cameras: Camera id → camera.
        image_names: Image file names relative to the image directory, in file order.
        camera_ids: Camera id of every image, in file order.
        tf_w2c: World-to-camera transforms of the images, shape (I, 4, 4).
        points: 3D points of the reconstruction, shape (P, 3), empty when not loaded.
    """

    cameras: dict[int, ColmapCamera]
    image_names: list[str]
    camera_ids: list[int]
    tf_w2c: np.ndarray
    points: np.ndarray


def convert_qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Return the rotation matrix of a COLMAP quaternion (w, x, y, z), shape (3, 3)."""
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def compose_w2c(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Return the 4 × 4 world-to-camera transform of a COLMAP image pose."""
    tf_w2c = np.eye(4)
    tf_w2c[:3, :3] = convert_qvec_to_rotmat(qvec)
    tf_w2c[:3, 3] = tvec
    return tf_w2c


def read_colmap_binary(model_dir: Path, load_points: bool = True) -> ColmapModel:
    """Read ``cameras.bin``, ``images.bin`` and optionally ``points3D.bin`` of a COLMAP model directory."""
    #--- cameras ---
    data = (model_dir / 'cameras.bin').read_bytes()
    (num_cameras,), offset = struct.unpack_from('<Q', data, 0), 8
    cameras = {}
    for _ in range(num_cameras):
        camera_id, model_id, width, height = struct.unpack_from('<iiQQ', data, offset)
        offset += 24
        params = np.array(struct.unpack_from(f'<{NUM_PARAMS[model_id]}d', data, offset))
        offset += 8 * NUM_PARAMS[model_id]
        cameras[camera_id] = ColmapCamera(model_id, width, height, params)

    #--- images ---
    data = (model_dir / 'images.bin').read_bytes()
    (num_images,), offset = struct.unpack_from('<Q', data, 0), 8
    image_names, camera_ids, tf_w2c = [], [], []
    for _ in range(num_images):
        values = struct.unpack_from('<i7di', data, offset)
        offset += 64
        name_end = data.index(b'\x00', offset)
        image_names.append(data[offset:name_end].decode())
        offset = name_end + 1
        (num_points2d,) = struct.unpack_from('<Q', data, offset)
        offset += 8 + 24 * num_points2d
        tf_w2c.append(compose_w2c(np.array(values[1:5]), np.array(values[5:8])))
        camera_ids.append(values[8])

    #--- points ---
    points = np.empty((0, 3))
    if load_points:
        data = (model_dir / 'points3D.bin').read_bytes()
        (num_points,), offset = struct.unpack_from('<Q', data, 0), 8
        points = np.empty((num_points, 3))
        for ii in range(num_points):
            points[ii] = struct.unpack_from('<3d', data, offset + 8)
            (track_length,) = struct.unpack_from('<Q', data, offset + 43)
            offset += 51 + 8 * track_length
    return ColmapModel(cameras, image_names, camera_ids, np.stack(tf_w2c), points)


def read_colmap_text(model_dir: Path, load_points: bool = True) -> ColmapModel:
    """Read ``cameras.txt``, ``images.txt`` and optionally ``points3D.txt`` of a COLMAP model directory."""
    def read_lines(file_name: str) -> list[str]:
        return [line for line in (model_dir / file_name).read_text().splitlines() if line.strip() and not line.startswith('#')]

    cameras = {}
    for line in read_lines('cameras.txt'):
        fields = line.split()
        cameras[int(fields[0])] = ColmapCamera(MODEL_IDS[fields[1]], int(fields[2]), int(fields[3]), np.array([float(value) for value in fields[4:]]))
    image_names, camera_ids, tf_w2c = [], [], []
    lines = iter((model_dir / 'images.txt').read_text().splitlines())
    for line in lines:
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split(maxsplit=9)
        tf_w2c.append(compose_w2c(np.array([float(value) for value in fields[1:5]]), np.array([float(value) for value in fields[5:8]])))
        camera_ids.append(int(fields[8]))
        image_names.append(fields[9])
        next(lines, None)  # each pose has a second line of observations, which can be empty
    points = np.empty((0, 3))
    if load_points:
        points = np.array([[float(value) for value in line.split()[1:4]] for line in read_lines('points3D.txt')]).reshape(-1, 3)
    return ColmapModel(cameras, image_names, camera_ids, np.stack(tf_w2c), points)


def read_colmap(data_dir: Path, load_points: bool = True) -> ColmapModel:
    """Read the COLMAP model of a scene from ``sparse/0`` (or ``sparse``), binary or text.

    Args:
        data_dir: Scene directory containing the reconstruction.
        load_points: Read 3D points for world-frame normalisation.

    Raises:
        FileNotFoundError: When neither directory holds a model.
    """
    for model_dir in (data_dir / 'sparse' / '0', data_dir / 'sparse'):
        if (model_dir / 'cameras.bin').exists():
            return read_colmap_binary(model_dir, load_points)
        if (model_dir / 'cameras.txt').exists():
            return read_colmap_text(model_dir, load_points)
    raise FileNotFoundError(f'no COLMAP model in {data_dir / "sparse"}')


#---------------------------------------------------------------------
# World-frame normalisation
# Modified for SPARSE.
#---------------------------------------------------------------------
def compute_similarity_from_cameras(camera_poses: np.ndarray) -> np.ndarray:
    """Return the similarity that levels, centres and rescales the cameras, shape (4, 4).

    Args:
        camera_poses: Camera-to-world transforms in the OpenCV convention, shape (I, 4, 4).
    """
    translations = camera_poses[:, :3, 3]
    rotations = camera_poses[:, :3, :3]

    #--- align the mean camera up axis with negative y ---
    ups = np.sum(rotations * np.array([0, -1.0, 0]), axis=-1)
    world_up = np.mean(ups, axis=0)
    world_up /= np.linalg.norm(world_up)
    up_camspace = np.array([0.0, -1.0, 0.0])
    cosine = (up_camspace * world_up).sum()
    cross = np.cross(world_up, up_camspace)
    skew = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
    if cosine > -1:
        rot_align = np.eye(3) + skew + (skew @ skew) * 1 / (1 + cosine)
    else:
        rot_align = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rotations = rot_align @ rotations
    forwards = np.sum(rotations * np.array([0, 0.0, 1.0]), axis=-1)
    translations = (rot_align @ translations[..., None])[..., 0]

    #--- recentre on the median focus point of the camera axes, rescale by the median camera distance ---
    nearest = translations + (forwards * -translations).sum(-1)[:, None] * forwards
    translate = -np.median(nearest, axis=0)
    transform = np.eye(4)
    transform[:3, 3] = translate
    transform[:3, :3] = rot_align
    transform[:3, :] *= 1.0 / np.median(np.linalg.norm(translations + translate, axis=-1))
    return transform


def compute_principal_axes_alignment(points: np.ndarray) -> np.ndarray:
    """Return the rigid transform that centres ``points`` (shape (P, 3)) and puts their least-variance axis on z, shape (4, 4)."""
    centroid = np.median(points, axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points - centroid, rowvar=False))
    eigenvectors = eigenvectors[:, eigenvalues.argsort()[::-1]]
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 0] *= -1
    transform = np.eye(4)
    transform[:3, :3] = eigenvectors.T
    transform[:3, 3] = -eigenvectors.T @ centroid
    return transform


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4 × 4 transform to points, shape (P, 3)."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def transform_camera_poses(transform: np.ndarray, camera_poses: np.ndarray) -> np.ndarray:
    """Apply a 4 × 4 similarity to camera-to-world transforms, shape (I, 4, 4), and remove its scale from the rotations."""
    camera_poses = np.einsum('nij, ki -> nkj', camera_poses, transform)
    scaling = np.linalg.norm(camera_poses[:, 0, :3], axis=1)
    camera_poses[:, :3, :3] = camera_poses[:, :3, :3] / scaling[:, None, None]
    return camera_poses


def normalize_world(camera_poses: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return the camera-to-world transforms in gsplat's normalised frame, shape (I, 4, 4).

    Args:
        camera_poses: Camera-to-world transforms in the COLMAP frame, shape (I, 4, 4).
        points: 3D points of the reconstruction in the COLMAP frame, shape (P, 3).
    """
    similarity = compute_similarity_from_cameras(camera_poses)
    camera_poses = transform_camera_poses(similarity, camera_poses)
    points = transform_points(similarity, points)
    alignment = compute_principal_axes_alignment(points)
    camera_poses = transform_camera_poses(alignment, camera_poses)
    points = transform_points(alignment, points)
    if np.median(points[:, 2]) > np.mean(points[:, 2]):  # orient the denser side of the reconstruction towards the floor
        camera_poses = transform_camera_poses(np.diag([1.0, -1.0, -1.0, 1.0]), camera_poses)
    return camera_poses


#---------------------------------------------------------------------
# Views
#---------------------------------------------------------------------
@dataclass
class SceneViews:
    """Cameras and images of one split of a scene.

    Attributes:
        cameras: Pinhole cameras of the split.
        images: Ground-truth colours in [0, 1], shape (C, H, W, 3), on the CPU; empty when not loaded.
        image_names: File names of the views.
    """

    cameras: Cameras
    images: Tensor
    image_names: list[str]

    def __len__(self) -> int:
        """Return the number of views."""
        return len(self.cameras)


def list_relative_files(image_dir: Path) -> list[str]:
    """Return the sorted paths of every file below ``image_dir``, relative to it."""
    return sorted(str(path.relative_to(image_dir)) for path in image_dir.rglob('*') if path.is_file())


def resolve_image_paths(data_dir: Path, image_names: list[str], factor: int) -> tuple[list[Path], bool]:
    """Return the file of every image and whether it must be downsampled on load.

    For ``factor`` > 1, the files of ``images_<factor>`` are paired with those of ``images`` in
    sorted order. For JPEGs, resize the originals to avoid a second round of lossy compression.

    Raises:
        FileNotFoundError: When an image directory is missing.
    """
    full_dir = data_dir / 'images'
    image_dir = data_dir / f'images_{factor}' if factor > 1 else full_dir
    for directory in (full_dir, image_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f'image directory {directory} does not exist')
    if factor == 1:
        return [full_dir / name for name in image_names], False
    image_files = list_relative_files(image_dir)
    if not image_files:
        raise FileNotFoundError(f'no images in {image_dir}')
    if Path(image_files[0]).suffix.lower() == '.jpg':
        return [full_dir / name for name in image_names], True
    full_to_downsampled = dict(zip(list_relative_files(full_dir), image_files))
    return [image_dir / full_to_downsampled[name] for name in image_names], False


def load_image(image_path: Path, factor: int, downsample: bool) -> np.ndarray:
    """Return one ground-truth image, shape (H, W, 3), uint8.

    Downsampling uses Pillow's bicubic filter to (round(W / factor), round(H / factor)).
    """
    image = np.asarray(Image.open(image_path))[..., :3]
    if not downsample:
        return image
    size = (int(round(image.shape[1] / factor)), int(round(image.shape[0] / factor)))
    return np.array(Image.fromarray(image).resize(size, Image.BICUBIC))


def load_views(data_dir: Path, factor: int, frame: str, split: str, load_images: bool = True, test_every: int = 8) -> SceneViews:
    """Load the cameras, and optionally the images, of one split of a COLMAP scene.

    Poses are sorted by file name. Every ``test_every``-th pose starting with the first is a test view.

    Args:
        data_dir: Scene directory holding the COLMAP reconstruction.
        factor: Downsampling factor of the target views.
        frame: World frame of the splats, ``colmap`` or ``gsplat``. The latter uses the sparse points for alignment.
        split: ``train`` or ``test``.
        load_images: Load the ground-truth images. When disabled, derive the resolution from the cameras alone.
        test_every: Test-split period.

    Returns:
        The views of the split, images in [0, 1] on the CPU.

    Raises:
        ValueError: On an invalid frame, split, resolution, test period or camera model.
    """
    if frame not in FRAMES:
        raise ValueError(f'unknown frame {frame!r}, expected one of {FRAMES}')
    if split not in ('train', 'test'):
        raise ValueError(f'unknown split {split!r}, expected train or test')
    if factor < 1 or test_every < 1:
        raise ValueError('factor and test_every must be positive')
    model = read_colmap(data_dir, load_points=(frame == 'gsplat'))
    for camera in model.cameras.values():
        if camera.model_id not in PINHOLE_MODELS:
            raise ValueError(f'camera model {camera.model_id} has distortion; undistort the scene to PINHOLE first (colmap image_undistorter)')

    #--- poses sorted by image name, then normalised ---
    order = np.argsort(model.image_names)
    image_names = [model.image_names[ii] for ii in order]
    camera_ids = [model.camera_ids[ii] for ii in order]
    camera_poses = np.linalg.inv(model.tf_w2c)[order]  # (I, 4, 4)
    if frame == 'gsplat':
        if len(model.points) < 2:
            raise ValueError('the gsplat frame requires sparse 3D points for alignment')
        camera_poses = normalize_world(camera_poses, model.points.astype(np.float32))

    #--- intrinsics, scaled to the target resolution ---
    indices = np.arange(len(image_names))
    indices = indices[indices % test_every == 0] if split == 'test' else indices[indices % test_every != 0]
    if indices.size == 0:
        raise ValueError(f'no views in the {split} split')
    first_camera = model.cameras[camera_ids[0]]
    if factor > min(first_camera.width, first_camera.height):
        raise ValueError('factor exceeds the camera resolution')
    if load_images:
        image_paths, downsample = resolve_image_paths(data_dir, image_names, factor)
        images = [load_image(image_paths[ii], factor, downsample) for ii in indices]
        height, width = images[0].shape[:2]
        images_t = torch.from_numpy(np.stack(images)).float() / 255.0  # (C, H, W, 3)
    else:
        width, height = round(first_camera.width / factor), round(first_camera.height / factor)
        images_t = torch.empty(0)

    # Correct for the difference between the rounded raster size and integer camera downsampling.
    scale_x = width / (first_camera.width // factor)
    scale_y = height / (first_camera.height // factor)
    Ks = []
    for ii in indices:
        params = model.cameras[camera_ids[ii]].params
        fx, fy, cx, cy = (params[0], params[0], params[1], params[2]) if len(params) == 3 else params
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) / np.array([[factor], [factor], [1]])
        K[0, :] *= scale_x
        K[1, :] *= scale_y
        Ks.append(K)

    camera_poses_t = torch.from_numpy(camera_poses[indices]).float()  # (C, 4, 4)
    cameras = Cameras(viewmats=torch.linalg.inv(camera_poses_t), Ks=torch.from_numpy(np.stack(Ks)).float(), width=width, height=height)
    return SceneViews(cameras=cameras, images=images_t, image_names=[image_names[ii] for ii in indices])
