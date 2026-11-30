from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path):
    path = Path(path).expanduser()
    scene = trimesh.load_scene(
        path,
        process=False,
        maintain_order=True,
        skip_materials=True,
    )
    if len(scene.geometry) != 1:
        raise ValueError(f"Expected one mesh in {path}; found {len(scene.geometry)}")
    mesh = next(iter(scene.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Expected a triangle mesh in {path}")
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


def write_obj(path, vertices, faces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        np.savetxt(stream, vertices, fmt="v %.6f %.6f %.6f")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def write_obj_sequence(directory, frames, faces, prefix="frame"):
    directory = Path(directory)
    paths = [directory / f"{prefix}_{index:03d}.obj" for index in range(len(frames))]
    for path, vertices in zip(paths, frames, strict=True):
        write_obj(path, vertices, faces)
    return [str(path) for path in paths]
