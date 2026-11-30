import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest
from shapes import make_icosphere, twist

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


@pytest.fixture
def prepare_data(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "prepare_data", SCRIPT.with_name("prepare_data.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path / "root")
    return module


def _data_spec(tmp_path, *, downloads=(), archives=()):
    spec = dict(
        repository="local",
        commit="0" * 40,
        downloads=list(downloads),
        scape_common_faces=dict(faces_from="data/missing.off", files=[]),
        mit_mesh_animation=dict(page="local", archives=list(archives)),
    )
    path = tmp_path / "data.json"
    path.write_text(json.dumps(spec))
    return path


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _archive(tmp_path, members):
    path = tmp_path / "meshes.tgz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    data = path.read_bytes()
    return dict(
        motion="test",
        path="data/MIT/raw/test_meshes.tgz",
        url=path.as_uri(),
        size=len(data),
        sha256=_sha(data),
        files=[
            dict(member=name, path=f"data/MIT/obj/test_{i:04d}.obj", sha256=_sha(content))
            for i, (name, content) in enumerate(members.items())
            if name.endswith(".obj")
        ],
    )


def test_prepare_data_offline_reports_missing_files(prepare_data, tmp_path):
    missing = dict(path="data/a.off", url="file:///missing", sha256="0" * 64)
    assert (
        prepare_data.main(["--data", str(_data_spec(tmp_path, downloads=[missing])), "--offline"])
        == 2
    )
    assert not (tmp_path / "root").exists()


def test_prepare_data_extracts_only_listed_members(prepare_data, tmp_path):
    members = {"meshes/mesh_0000.obj": b"v 0 0 0\n", "meshes/mesh_0010.obj": b"v 1 0 0\n"}
    archive = _archive(tmp_path, {**members, "meshes/readme.txt": b"skip"})
    data = _data_spec(tmp_path, archives=[archive])
    assert prepare_data.main(["--data", str(data)]) == 0
    root = tmp_path / "root"
    assert (root / "data/MIT/obj/test_0000.obj").read_bytes() == members["meshes/mesh_0000.obj"]
    assert (root / "data/MIT/obj/test_0001.obj").read_bytes() == members["meshes/mesh_0010.obj"]
    assert sorted(p.name for p in (root / "data/MIT/obj").iterdir()) == [
        "test_0000.obj",
        "test_0001.obj",
    ]
    # 준비가 끝나면 압축 파일 없이도 확인만으로 통과한다.
    (root / archive["path"]).unlink()
    assert prepare_data.main(["--data", str(data), "--offline"]) == 0


def test_prepare_data_rejects_changed_archive(prepare_data, tmp_path):
    archive = _archive(tmp_path, {"meshes/mesh_0000.obj": b"v 0 0 0\n"})
    archive["sha256"] = "0" * 64
    assert prepare_data.main(["--data", str(_data_spec(tmp_path, archives=[archive]))]) == 2
    assert not (tmp_path / "root/data/MIT/obj").exists()
