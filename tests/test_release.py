import json

import numpy as np
import pytest
from PIL import Image

from meshinterp import ShapeInterpolator, __version__
from meshinterp.cli import main
from meshinterp.datasets import make_icosphere
from meshinterp.io import load_mesh, write_obj
from meshinterp.validation import validate_mesh_pair


def test_off_comments_and_polygon(tmp_path):
    path = tmp_path / "square.off"
    path.write_text("OFF # header\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n")
    V, F = load_mesh(path)
    assert V.shape == (4, 3)
    expected = np.array([[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(np.sort(F, axis=1), np.sort(expected, axis=1))
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    assert (normals[:, 2] > 0).all()


def test_pair_allows_reordered_and_reversed_faces():
    V, F = make_icosphere(1)
    a, b, faces = validate_mesh_pair(V, F, 1.5 * V, F[::-1, ::-1])
    assert np.array_equal(a, V) and np.array_equal(b, 1.5 * V)
    assert np.array_equal(faces, F)


def test_pair_rejects_different_triangulation():
    V, F = make_icosphere(1)
    wrong = F.copy()
    wrong[0] = wrong[1]
    with pytest.raises(ValueError, match="connectivity"):
        validate_mesh_pair(V, F, V, wrong)


@pytest.mark.parametrize(
    "problem", ["nan", "index", "float_faces", "degenerate", "disconnected", "isolated"]
)
def test_invalid_mesh_is_rejected(problem):
    V, F = make_icosphere(1)
    if problem == "nan":
        V[0, 0] = np.nan
    elif problem == "index":
        F[0, 0] = len(V)
    elif problem == "float_faces":
        F = F.astype(float)
    elif problem == "degenerate":
        F[0, 1] = F[0, 0]
    elif problem == "disconnected":
        F = np.vstack((F, F + len(V)))
        V = np.vstack((V, V + 4))
    else:
        V = np.vstack((V, [[4, 4, 4]]))
    with pytest.raises(ValueError):
        ShapeInterpolator(V, V, F)


@pytest.mark.parametrize("t", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_time_is_rejected(t):
    V, F = make_icosphere(0)
    interp = ShapeInterpolator(V, 2 * V, F)
    with pytest.raises(ValueError):
        interp(t)


def test_cli_exports_animated_gif_and_exact_endpoints(tmp_path):
    V, F = make_icosphere(0)
    source, target = tmp_path / "source.obj", tmp_path / "target.obj"
    write_obj(source, V, F)
    write_obj(target, 1.7 * V, F)
    out = tmp_path / "result"
    main(
        [
            "--source",
            str(source),
            "--target",
            str(target),
            "--out",
            str(out),
            "--frames",
            "5",
            "--gif-size",
            "48",
            "--fps",
            "10",
            "--figure",
        ]
    )
    assert {path.name for path in out.iterdir()} == {
        "input",
        "rotation",
        "animation.gif",
        "filmstrip.png",
        "report.json",
    }
    with Image.open(out / "animation.gif") as gif:
        assert gif.n_frames == 8 and gif.info["loop"] == 0
        assert gif.size == (48, 48)
        gif.seek(0)
        first = np.array(gif.convert("RGB"))
        gif.seek(4)
        assert np.any(first != np.array(gif.convert("RGB")))
    actual, _ = load_mesh(out / "rotation/rot_004.obj")
    expected, _ = load_mesh(target)
    assert np.allclose(actual, expected, atol=2e-6)
    report = json.loads((out / "report.json").read_text())
    assert report["frames"] == 5 and report["version"] == __version__
    assert report["endpoint_max_abs_error"]["target"] < 1e-8


def test_cli_reports_missing_input_without_outputs(tmp_path):
    out = tmp_path / "result"
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--source",
                str(tmp_path / "missing.off"),
                "--target",
                "also_missing.off",
                "--out",
                str(out),
            ]
        )
    assert error.value.code == 2 and not out.exists()


def test_scipy_solver_without_optional_cholmod(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def without_sksparse(name, *args, **kwargs):
        if name.startswith("sksparse"):
            raise ImportError("optional solver intentionally unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sksparse)
    V, F = make_icosphere(1)
    interp = ShapeInterpolator(V, 1.5 * V, F)
    assert interp.recon.backend == "scipy(splu)"
    assert np.allclose(interp(1), 1.5 * V, atol=1e-10)
