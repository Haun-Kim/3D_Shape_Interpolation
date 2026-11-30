import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from meshinterp import (
    InterpolationConfig,
    MeshPair,
    OutputConfig,
    interpolate_pair,
    run_pipeline,
)
from meshinterp.datasets import make_icosphere
from meshinterp.io import write_obj


def test_package_runs_without_top_level_python_files(tmp_path):
    package = Path(__file__).resolve().parents[1] / "meshinterp"
    shutil.copytree(package, tmp_path / "meshinterp", ignore=shutil.ignore_patterns("__pycache__"))
    vertices, faces = make_icosphere(0)
    write_obj(tmp_path / "source.obj", vertices, faces)
    write_obj(tmp_path / "target.obj", 1.5 * vertices, faces)
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "meshinterp",
            "--source",
            "source.obj",
            "--target",
            "target.obj",
            "--frames",
            "3",
            "--no-gif",
            "--no-obj",
            "--out",
            "result",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert not list(tmp_path.glob("*.py"))
    report = json.loads((tmp_path / "result/report.json").read_text())
    assert max(report["endpoint_max_abs_error"].values()) < 1e-8


def test_compute_only_api_does_not_write_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    vertices, faces = make_icosphere(0)
    result = interpolate_pair(
        MeshPair(vertices, 1.5 * vertices, faces), InterpolationConfig(frames=5)
    )
    assert len(result.frames) == 5 and np.allclose(result.frames[-1], 1.5 * vertices)
    assert np.allclose(result.times, [0, 0.25, 0.5, 0.75, 1])
    assert not list(tmp_path.iterdir())


def test_disabled_outputs_and_callback(tmp_path):
    vertices, faces = make_icosphere(0)
    messages = []
    result, report = run_pipeline(
        MeshPair(vertices, 2 * vertices, faces),
        InterpolationConfig(frames=3),
        OutputConfig(directory=tmp_path, save_gif=False, save_obj=False),
        load_seconds=0.25,
        progress=messages.append,
    )
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]
    assert report["outputs"] == {"gif": False, "obj": False, "figure": False}
    assert any("3 frames" in message for message in messages)
    assert any("Mode: global" in message for message in messages)
    assert any("Total:" in message for message in messages)
    timings = report["timings_seconds"]
    assert timings["compute_total"] == result.setup_seconds + result.sequence_seconds
    stages = (
        "load_and_validate",
        "setup",
        "sequence",
        "obj_export",
        "render_and_encode",
        "report_analysis",
    )
    assert timings["total"] >= sum(timings[name] for name in stages)
    assert timings["total"] == result.timings["total"]
    assert json.loads((tmp_path / "report.json").read_text())["timings_seconds"] == timings


def test_ground_truth_uses_same_frame_times(tmp_path):
    vertices, faces = make_icosphere(0)
    sequence = np.array([(1 + t) * vertices for t in np.linspace(0, 1, 7)])
    run_pipeline(
        MeshPair(sequence[0], sequence[-1], faces, ground_truth=sequence),
        InterpolationConfig(frames=3),
        OutputConfig(directory=tmp_path, save_gif=False),
        progress=None,
    )
    from meshinterp.io import load_mesh

    actual, _ = load_mesh(tmp_path / "groundtruth/gt_001.obj")
    assert np.allclose(actual, sequence[3], atol=1e-6)


def test_package_cli_and_function_report_same_results(tmp_path):
    source, target = tmp_path / "source.obj", tmp_path / "target.obj"
    vertices, faces = make_icosphere(0)
    write_obj(source, vertices, faces)
    write_obj(target, 1.5 * vertices, faces)
    options = [
        "--source",
        str(source),
        "--target",
        str(target),
        "--frames",
        "3",
        "--no-gif",
        "--no-obj",
    ]
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "meshinterp", *options, "--out", str(tmp_path / "module")],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    from meshinterp.cli import main

    function_report = main([*options, "--out", str(tmp_path / "function")])
    module_report = json.loads((tmp_path / "module/report.json").read_text())
    assert module_report["input_sha256"] == function_report["input_sha256"]
    assert module_report["endpoint_max_abs_error"] == function_report["endpoint_max_abs_error"]


def test_core_import_does_not_load_experimental_registration():
    command = (
        "import sys; import meshinterp; "
        'assert "meshinterp.correspondence.nonrigid" not in sys.modules; '
        'assert "polyscope" not in sys.modules'
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", command], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
