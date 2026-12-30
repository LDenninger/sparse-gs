from __future__ import annotations

from dataclasses import dataclass

DATASETS = ('mipnerf360', 'tandt', 'db')


@dataclass(frozen=True)
class SceneSpec:
    """One benchmark scene.

    Attributes:
        name: Scene name, also its directory name inside the dataset root.
        dataset: ``mipnerf360``, ``tandt`` or ``db``.
        factor: Image downsampling factor.
    """

    name: str
    dataset: str
    factor: int


SCENES: dict[str, SceneSpec] = {spec.name: spec for spec in [
    SceneSpec('bicycle', 'mipnerf360', 4),
    SceneSpec('flowers', 'mipnerf360', 4),
    SceneSpec('garden', 'mipnerf360', 4),
    SceneSpec('stump', 'mipnerf360', 4),
    SceneSpec('treehill', 'mipnerf360', 4),
    SceneSpec('bonsai', 'mipnerf360', 2),
    SceneSpec('counter', 'mipnerf360', 2),
    SceneSpec('kitchen', 'mipnerf360', 2),
    SceneSpec('room', 'mipnerf360', 2),
    SceneSpec('train', 'tandt', 1),
    SceneSpec('truck', 'tandt', 1),
    SceneSpec('drjohnson', 'db', 1),
    SceneSpec('playroom', 'db', 1),
]}
