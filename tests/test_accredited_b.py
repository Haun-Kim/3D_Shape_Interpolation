import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from meshinterp.datasets import make_icosphere, twist
from meshinterp.io import write_obj

SCRIPT = Path(__file__).resolve().parents[1] / "accredited_test" / "test_b.py"


@pytest.fixture(scope="module")
def script_b():
    spec = importlib.util.spec_from_file_location("script_b", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cases(tmp_path, *, seconds=2.0, vertex_range=(10, 20000), corrupt=False):
    V0, F = make_icosphere(subdiv=3)
    paths = {"source": tmp_path / "a.obj", "target": tmp_path / "b.obj"}
    write_obj(paths["source"], V0, F)
    write_obj(paths["target"], twist(V0, angle_per_unit=1.0), F)
    case = {"id": "sphere-1", "group": "synthetic"}
    for side, path in paths.items():
        case[side] = str(path)
        case[f"{side}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if corrupt:
        case["target_sha256"] = "0" * 64
    spec = dict(criterion_seconds=seconds, frames=5, vertex_range=list(vertex_range), cases=[case])
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(spec))
    return path


def _run(script_b, tmp_path, cases, *extra):
    return script_b.main(["--cases", str(cases), "--out", str(tmp_path / "out"), *extra])


def test_pass_writes_report(script_b, tmp_path):
    assert _run(script_b, tmp_path, _cases(tmp_path), "--repeat", "2", "--save-frames") == 0
    (run_dir,) = (tmp_path / "out").iterdir()
    report = json.loads((run_dir / "result.json").read_text())
    assert report["summary"]["passed"] and report["summary"]["count"] == 2
    assert all(m["check"]["passed"] for m in report["measurements"])
    assert "판정: PASS" in (run_dir / "result.txt").read_text()
    assert len(list((run_dir / "frames" / "sphere-1").glob("*.obj"))) == 5


def test_time_limit_failure(script_b, tmp_path):
    assert _run(script_b, tmp_path, _cases(tmp_path, seconds=0.0)) == 1


@pytest.mark.parametrize(
    "kwargs", [dict(corrupt=True), dict(vertex_range=(10000, 20000))], ids=["hash", "size"]
)
def test_setup_errors_stop_before_measuring(script_b, tmp_path, kwargs):
    assert _run(script_b, tmp_path, _cases(tmp_path, **kwargs)) == 2
    assert not (tmp_path / "out").exists()


def test_failed_result_check(script_b, tmp_path, monkeypatch):
    def broken(V0, V1, F, frames):
        return 0.01, [V0 * 0 + float("nan")] * frames, "test"

    monkeypatch.setattr(script_b, "measure_interpolation", broken)
    assert _run(script_b, tmp_path, _cases(tmp_path)) == 1


def test_prepare_data_offline_reports_missing_files(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prepare_data", SCRIPT.with_name("prepare_data.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = dict(
        repository="local",
        commit="0" * 40,
        downloads=[dict(path="data/__missing__/a.off", url="file:///missing", sha256="0" * 64)],
        scape_common_faces=dict(faces_from="data/__missing__/a.off", files=[]),
    )
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))
    assert module.main(["--data", str(path), "--offline"]) == 2
    assert not (SCRIPT.parents[1] / "data" / "__missing__").exists()
