import json

import numpy as np
import pytest
from PIL import Image

from meshinterp import InterpolationConfig, MeshPair
from meshinterp.cli import main
from meshinterp.datasets import make_cylinder
from meshinterp.editing import RegionSelection
from meshinterp.io import write_obj


def cylinder_selection():
    source, faces = make_cylinder(n_theta=12, n_z=12)
    return RegionSelection(MeshPair(source, source + [0.3, 0, 0], faces))


def test_geodesic_brush_does_not_jump_to_nearby_disconnected_surfaces():
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.01], [1, 0, 0.01], [0, 1, 0.01]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    selection = RegionSelection(MeshPair(source, source.copy(), faces))
    selection.paint(0, radius=1.5)
    assert selection.weights[0] == 1
    assert 0 < selection.weights[1] < 1
    np.testing.assert_array_equal(selection.weights[3:], 0)


def test_erase_and_undo_restore_weights_and_handles():
    selection = cylinder_selection()
    vertex = len(selection.weights) - 1
    selection.paint(vertex, 0.7)
    selection.set_handle(vertex)
    weights = selection.weights.copy()
    target = selection.handles[vertex].copy()
    selection.paint(vertex, 0.4, erase=True)
    assert selection.weights[vertex] == 0 and vertex not in selection.handles
    selection.undo()
    np.testing.assert_array_equal(selection.weights, weights)
    np.testing.assert_array_equal(selection.handles[vertex], target)


def test_smoothing_preserves_the_zero_weight_exterior():
    selection = cylinder_selection()
    selection.paint(len(selection.weights) - 1, 0.7)
    fixed = selection.weights == 0
    selection.smooth()
    np.testing.assert_array_equal(selection.weights[fixed], 0)
    assert (selection.weights >= 0).all() and (selection.weights <= 1).all()


def test_selection_file_preserves_handles_and_rejects_a_different_mesh(tmp_path):
    selection = cylinder_selection()
    vertex = len(selection.weights) - 1
    selection.paint(vertex, 0.7)
    selection.set_handle(vertex, selection.pair.source[vertex] + [0.1, 0.2, 0.3])
    path = selection.save(tmp_path / "region.json")
    restored = RegionSelection.from_file(path, selection.pair)
    np.testing.assert_array_equal(restored.weights, selection.weights)
    np.testing.assert_array_equal(restored.handle_targets, selection.handle_targets)
    pair = selection.pair
    other = MeshPair(pair.source + 0.01, pair.target, pair.faces)
    with pytest.raises(ValueError, match="does not match"):
        RegionSelection.from_file(path, other)


def test_clear_can_be_undone():
    selection = cylinder_selection()
    selection.paint(len(selection.weights) - 1, 0.7)
    before = selection.weights.copy()
    selection.clear()
    assert not selection.weights.any()
    selection.undo()
    np.testing.assert_array_equal(selection.weights, before)


def test_handles_require_a_region():
    with pytest.raises(ValueError, match="require a local region"):
        InterpolationConfig(handle_vertices=np.array([0]))


def test_region_file_cli_preserves_handle_trajectories_and_replay(tmp_path):
    selection = cylinder_selection()
    pair = selection.pair
    write_obj(tmp_path / "source.obj", pair.source, pair.faces)
    write_obj(tmp_path / "target.obj", pair.target, pair.faces)
    pair = MeshPair.from_files(tmp_path / "source.obj", tmp_path / "target.obj")
    weights = np.clip((pair.source[:, 2] + 0.2) / 0.6, 0, 1)
    selection = RegionSelection(pair, weights)
    selection.set_handle(len(weights) - 1)
    path = selection.save(tmp_path / "region.json")
    out = tmp_path / "result"
    main(
        [
            "--source",
            str(tmp_path / "source.obj"),
            "--target",
            str(tmp_path / "target.obj"),
            "--region-file",
            str(path),
            "--out",
            str(out),
            "--frames",
            "3",
            "--gif-size",
            "48",
            "--figure",
        ]
    )
    report = json.loads((out / "report.json").read_text())
    assert report["local_interpolation"]["handle_trajectory_max_abs_error"] == 0
    assert report["local_interpolation"]["outside_max_abs_displacement"] == 0
    restored = RegionSelection.from_file(out / "region.json", pair)
    np.testing.assert_array_equal(restored.handle_targets, selection.handle_targets)
    assert len(list((out / "rotation").glob("rot_*.obj"))) == 3
    with Image.open(out / "animation.gif") as gif:
        assert gif.n_frames == 4
    with Image.open(out / "filmstrip.png") as figure:
        assert figure.format == "PNG"
    assert report["timings_seconds"]["compute_total"] > 0
    assert report["timings_seconds"]["total"] >= report["timings_seconds"]["compute_total"]
    assert not (out / "linear").exists()
