import numpy as np
import pytest
from shapes import make_icosphere, twist

from meshinterp import __version__
from meshinterp.cli import main
from meshinterp.io import load_mesh, write_obj


def _pair(tmp_path):
    V0, F = make_icosphere(subdiv=2)
    source, target = tmp_path / "source.obj", tmp_path / "target.obj"
    write_obj(source, V0, F)
    write_obj(target, twist(V0, angle_per_unit=1.0), F)
    return source, target


def test_cli_writes_frames_that_reproduce_the_inputs(tmp_path):
    source, target = _pair(tmp_path)
    out = tmp_path / "out"
    report = main(["--source", str(source), "--target", str(target), "--out", str(out)])
    assert report["frames"] == 21 and len(report["obj_files"]) == 21
    frames = sorted(out.glob("frame_*.obj"))
    assert len(frames) == 21
    for path, reference in ((frames[0], source), (frames[-1], target)):
        np.testing.assert_allclose(load_mesh(path)[0], load_mesh(reference)[0], atol=2e-6)


def test_cli_rejects_pairs_without_correspondence(tmp_path):
    source, target = _pair(tmp_path)
    write_obj(target, *make_icosphere(subdiv=1))
    with pytest.raises(SystemExit) as raised:
        main(["--source", str(source), "--target", str(target), "--out", str(tmp_path / "o")])
    assert raised.value.code == 2
    assert not (tmp_path / "o").exists()


def test_cli_rejects_single_frame_and_reports_version(tmp_path, capsys):
    source, target = _pair(tmp_path)
    with pytest.raises(SystemExit) as raised:
        main(["--source", str(source), "--target", str(target), "--frames", "1"])
    assert raised.value.code == 2
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out
