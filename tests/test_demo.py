import json

import numpy as np
import pytest
from PIL import Image

from meshinterp.datasets import make_icosphere
from meshinterp.experiments.cli import main, parse_args
from meshinterp.experiments.inputs import load_input


def test_demo_no_strip_still_writes_gif(tmp_path):
    main(["--frames", "3", "--no-strip", "--no-obj", "--gif-size", "48", "--out", str(tmp_path)])
    with Image.open(tmp_path / "animation.gif") as gif:
        assert gif.is_animated and gif.n_frames == 4
    assert not (tmp_path / "filmstrip.png").exists()
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["outputs"]["gif"] and not report["outputs"]["obj"]


def test_file_adapter_skips_registration_for_reordered_faces(tmp_path):
    from meshinterp.io import write_obj

    vertices, faces = make_icosphere(0)
    write_obj(tmp_path / "a.obj", vertices, faces)
    write_obj(tmp_path / "b.obj", 2 * vertices, faces[::-1, ::-1])
    args = parse_args(
        [
            "--source",
            "files",
            "--source-mesh",
            str(tmp_path / "a.obj"),
            "--target-mesh",
            str(tmp_path / "b.obj"),
        ]
    )
    pair = load_input(args)
    assert np.allclose(pair.target, 2 * pair.source)
    assert "provided vertex correspondence" in pair.description


@pytest.fixture
def dfaust_directory(tmp_path):
    h5py = pytest.importorskip("h5py")
    directory = tmp_path / "DFAUST"
    directory.mkdir()
    vertices, faces = make_icosphere(0)
    sequence = np.array([(1 + t) * vertices for t in np.linspace(0, 1, 5)])
    with h5py.File(directory / "registrations_f.hdf5", "w") as file:
        file["faces"] = faces
        file["subject_motion"] = np.transpose(sequence, (1, 2, 0))
    return tmp_path, sequence


def test_dfaust_adapter_selects_frames_and_ground_truth(dfaust_directory):
    directory, sequence = dfaust_directory
    args = parse_args(
        ["--source", "dfaust", "--data-root", str(directory), "--frame-a", "1", "--frame-b", "3"]
    )
    pair = load_input(args)
    assert np.array_equal(pair.source, sequence[1])
    assert np.array_equal(pair.target, sequence[3])
    assert np.array_equal(pair.ground_truth, sequence[1:4])


def test_dfaust_listing_and_invalid_interval(dfaust_directory, capsys):
    directory, _ = dfaust_directory
    args = parse_args(["--source", "dfaust", "--data-root", str(directory), "--list"])
    with pytest.raises(SystemExit) as error:
        load_input(args)
    assert error.value.code == 0
    assert "subject_motion" in capsys.readouterr().out
    args.list = False
    args.frame_a = 4
    with pytest.raises(ValueError, match="frames"):
        load_input(args)
