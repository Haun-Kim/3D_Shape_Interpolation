import json

import numpy as np
import pytest
from PIL import Image

from meshinterp import LocalShapeInterpolator, MeshPair
from meshinterp.cli import main
from meshinterp.datasets import bend, make_cylinder, make_icosphere
from meshinterp.editing import RegionSelection
from meshinterp.interpolation import PoissonReconstructor
from meshinterp.interpolation.gradients import interpolate_affine, prepare_interpolation
from meshinterp.io import load_mesh, write_obj


def local_pair():
    source, faces = make_cylinder(n_theta=12, n_z=12)
    target = bend(source, curvature=1.2)
    weights = np.clip((source[:, 2] + 0.25) / 0.6, 0, 1)
    return source, target, faces, weights


def test_local_sequence_preserves_fixed_vertices_and_source():
    source, target, faces, weights = local_pair()
    interp = LocalShapeInterpolator(source, target, faces, weights)
    frames = interp.sequence(7)
    np.testing.assert_allclose(frames[0], source, atol=1e-10, rtol=0)
    for vertices in frames:
        assert np.isfinite(vertices).all()
        np.testing.assert_array_equal(vertices[weights == 0], source[weights == 0])
    assert np.max(np.abs(frames[-1][weights > 0] - source[weights > 0])) > 0.1
    assert not np.allclose(frames[-1], target)


def test_soft_region_weights_change_the_local_result():
    source, target, faces, weights = local_pair()
    soft = LocalShapeInterpolator(source, target, faces, weights)(0.6)
    hard = LocalShapeInterpolator(source, target, faces, (weights > 0).astype(float))(0.6)
    assert np.max(np.abs(soft - hard)) > 1e-4


@pytest.mark.parametrize("problem", ["shape", "negative", "above_one", "nan", "zero", "one"])
def test_local_rejects_invalid_region_weights(problem):
    source, target, faces, weights = local_pair()
    if problem == "shape":
        weights = weights[:-1]
    elif problem == "negative":
        weights[0] = -0.1
    elif problem == "above_one":
        weights[0] = 1.1
    elif problem == "nan":
        weights[0] = np.nan
    elif problem == "zero":
        weights[:] = 0
    else:
        weights[:] = 1
    with pytest.raises(ValueError):
        LocalShapeInterpolator(source, target, faces, weights)


def test_face_times_interpolate_each_transform_independently():
    source, faces = make_icosphere(0)
    target = 1.4 * source
    rotvec, stretch = prepare_interpolation(source, target, faces)
    times = np.zeros(len(faces))
    times[::2] = 1
    transforms = interpolate_affine(rotvec, stretch, times)
    np.testing.assert_allclose(
        transforms[1::2], np.broadcast_to(np.eye(3), transforms[1::2].shape), atol=1e-12
    )
    np.testing.assert_allclose(
        transforms[::2], interpolate_affine(rotvec, stretch, 1)[::2], atol=1e-12
    )


def test_poisson_multiple_constraints_recover_compatible_target():
    source, faces = make_icosphere(1)
    target = 1.3 * source + [0.5, -0.2, 0.1]
    rotvec, stretch = prepare_interpolation(source, target, faces)
    fixed = np.array([0, 4, 10])
    recon = PoissonReconstructor(source, faces, fixed_vertices=fixed)
    actual = recon.solve(interpolate_affine(rotvec, stretch, 1), fixed_positions=target[fixed])
    np.testing.assert_allclose(actual, target, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(actual[fixed], target[fixed])
    with pytest.raises(ValueError, match="centroid"):
        recon.solve(
            interpolate_affine(rotvec, stretch, 1),
            fixed_positions=target[fixed],
            centroid=target.mean(0),
        )


def test_poisson_all_fixed_needs_no_factorization():
    source, faces = make_icosphere(0)
    recon = PoissonReconstructor(source, faces, fixed_vertices=np.arange(len(source)))
    transforms = np.broadcast_to(np.eye(3), (len(faces), 3, 3))
    np.testing.assert_array_equal(recon.solve(transforms, fixed_positions=source), source)
    assert recon.backend == "fixed"


@pytest.mark.parametrize("region_input", ["mask", "axis"])
def test_local_cli_exports_mask_gif_and_honest_endpoint_report(tmp_path, region_input):
    source, target, faces, weights = local_pair()
    write_obj(tmp_path / "source.obj", source, faces)
    write_obj(tmp_path / "target.obj", target, faces)
    np.savetxt(tmp_path / "weights.txt", weights)
    region_args = ["--region-mask", str(tmp_path / "weights.txt")]
    if region_input == "axis":
        region_args = ["--region-axis", "z", "--region-range", "0.4", "0.8"]
        source, _ = load_mesh(tmp_path / "source.obj")
        normalized = (source[:, 2] - source[:, 2].min()) / np.ptp(source[:, 2])
        ramp = np.clip((normalized - 0.4) / 0.4, 0, 1)
        weights = ramp**2 * (3 - 2 * ramp)
    out = tmp_path / "result"
    main(
        [
            "--source",
            str(tmp_path / "source.obj"),
            "--target",
            str(tmp_path / "target.obj"),
            *region_args,
            "--out",
            str(out),
            "--frames",
            "3",
            "--gif-size",
            "48",
        ]
    )
    report = json.loads((out / "report.json").read_text())
    assert report["mode"] == "local"
    assert "target" not in report["endpoint_max_abs_error"]
    assert report["local_interpolation"]["outside_max_abs_displacement"] == 0
    assert report["local_interpolation"]["target_is_required_endpoint"] is False
    np.testing.assert_allclose(np.loadtxt(out / "region_weights.txt"), weights)
    with Image.open(out / "animation.gif") as gif:
        assert gif.n_frames == 4 and gif.info["loop"] == 0


@pytest.mark.parametrize("start,end", [(0.25, 0.75), (0.75, 0.25)])
def test_axis_region_has_fixed_active_and_smooth_transition_vertices(start, end):
    source, target, faces, _ = local_pair()
    selection = RegionSelection.from_axis(MeshPair(source, target, faces), "z", start, end)
    ramp = (source[:, 2] - source[:, 2].min()) / np.ptp(source[:, 2])
    np.testing.assert_array_equal(selection.weights[ramp <= 0.25], int(start > end))
    np.testing.assert_array_equal(selection.weights[ramp >= 0.75], int(start < end))
    transition = selection.weights[(ramp > 0.25) & (ramp < 0.75)]
    assert np.all((transition > 0) & (transition < 1))


@pytest.mark.parametrize("start,end", [(0.5, 0.5), (-0.1, 0.8), (0.1, 1.1), (0, np.nan)])
def test_axis_region_rejects_invalid_ranges(start, end):
    source, target, faces, _ = local_pair()
    with pytest.raises(ValueError, match="Region range"):
        RegionSelection.from_axis(MeshPair(source, target, faces), "z", start, end)


def test_region_range_requires_an_axis(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--source",
                "missing.obj",
                "--target",
                "missing.obj",
                "--region-range",
                "0.4",
                "0.8",
                "--out",
                str(tmp_path),
            ]
        )
    assert error.value.code == 2
    assert "--region-range requires --region-axis" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_handles_follow_translation_while_exterior_stays_fixed():
    source, _, faces, weights = local_pair()
    target = source + [0.4, -0.1, 0.2]
    handles = np.flatnonzero(source[:, 2] == source[:, 2].max())[::4]
    interp = LocalShapeInterpolator(source, target, faces, weights, handles)
    for t in np.linspace(0, 1, 5):
        vertices = interp(t)
        np.testing.assert_array_equal(vertices[weights == 0], source[weights == 0])
        np.testing.assert_allclose(
            vertices[handles], (1 - t) * source[handles] + t * target[handles], atol=1e-12
        )
        assert np.isfinite(vertices).all()
    np.testing.assert_allclose(interp(0), source, atol=1e-10, rtol=0)
    free = np.setdiff1d(np.flatnonzero(weights > 0), handles)
    assert np.max(np.abs(interp(1)[free] - source[free])) > 0.01


def test_custom_handle_targets_override_the_target_pose():
    source, target, faces, weights = local_pair()
    handles = np.array([len(source) - 1])
    positions = source[handles] + [0.2, 0.1, 0]
    interp = LocalShapeInterpolator(source, target, faces, weights, handles, positions)
    np.testing.assert_array_equal(interp(1)[handles], positions)


@pytest.mark.parametrize("problem", ["duplicate", "fixed", "outside", "float", "shape", "nan"])
def test_invalid_handles_are_rejected(problem):
    source, target, faces, weights = local_pair()
    handles = np.array([len(source) - 1])
    positions = target[handles].copy()
    if problem == "duplicate":
        handles = np.repeat(handles, 2)
    elif problem == "fixed":
        handles = np.array([0])
    elif problem == "outside":
        handles = np.array([len(source)])
    elif problem == "float":
        handles = handles.astype(float)
    elif problem == "shape":
        positions = positions.ravel()
    else:
        positions[0, 0] = np.nan
    with pytest.raises(ValueError):
        LocalShapeInterpolator(source, target, faces, weights, handles, positions)
