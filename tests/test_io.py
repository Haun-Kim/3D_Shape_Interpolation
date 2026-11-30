import numpy as np
import pytest

from meshinterp.io import load_mesh


@pytest.mark.parametrize("extension", ["off", "obj", "ply"])
def test_loader_preserves_vertex_indices(extension, tmp_path):
    vertices = np.array([[9, 9, 9], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[4, 2, 1], [3, 1, 2], [1, 3, 4], [2, 4, 3]])
    positions = "\n".join(" ".join(map(str, vertex)) for vertex in vertices)
    triangles = "\n".join("3 " + " ".join(map(str, face)) for face in faces)
    if extension == "off":
        text = f"OFF\n5 4 0\n{positions}\n{triangles}\n"
    elif extension == "obj":
        text = "\n".join("v " + line for line in positions.splitlines()) + "\n"
        text += "\n".join("f " + " ".join(map(str, face + 1)) for face in faces)
    else:
        header = (
            "ply\nformat ascii 1.0\nelement vertex 5\n"
            "property double x\nproperty double y\nproperty double z\n"
            "element face 4\nproperty list uchar int vertex_indices\nend_header\n"
        )
        text = f"{header}{positions}\n{triangles}\n"
    path = tmp_path / f"mesh.{extension}"
    path.write_text(text)

    actual_vertices, actual_faces = load_mesh(path)

    np.testing.assert_array_equal(actual_vertices, vertices)
    np.testing.assert_array_equal(actual_faces, faces)


def test_loader_rejects_material_groups_that_split_vertex_indices(tmp_path):
    path = tmp_path / "materials.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nusemtl first\nf 1 2 3\nusemtl second\nf 1 3 4\n"
    )
    with pytest.raises(ValueError, match="Expected one mesh"):
        load_mesh(path)


def test_loader_rejects_point_clouds(tmp_path):
    path = tmp_path / "points.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n")
    with pytest.raises(ValueError, match="Expected a triangle mesh"):
        load_mesh(path)
