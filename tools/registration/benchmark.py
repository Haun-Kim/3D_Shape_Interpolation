import csv
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from meshinterp import ShapeInterpolator, __version__
from meshinterp.io import load_mesh
from meshinterp.metrics import area_ratio
from meshinterp.validation import validate_mesh_pair


def main():
    results = []
    for a, b in [
        ("centaur0", "centaur3"),
        ("horse0", "horse5"),
        ("cat0", "cat3"),
        ("victoria0", "victoria1"),
        ("michael0", "michael9"),
    ]:
        started = time.perf_counter()
        V0, F0 = load_mesh(ROOT / f"data/TOSCA/off/{a}.off")
        V1, F1 = load_mesh(ROOT / f"data/TOSCA/off/{b}.off")
        V0, V1, F = validate_mesh_pair(V0, F0, V1, F1)
        load_seconds = time.perf_counter() - started
        trials = []
        for _ in range(3):
            start = time.perf_counter()
            interp = ShapeInterpolator(V0, V1, F)
            setup = time.perf_counter() - start
            start = time.perf_counter()
            middle = interp(0.5)
            single = time.perf_counter() - start
            start = time.perf_counter()
            seq = interp.sequence(21)
            sequence = time.perf_counter() - start
            assert all(np.isfinite(v).all() for v in seq)
            scale = max(float(np.linalg.norm(np.ptp(V0, axis=0))), 1.0)
            errors = [float(np.max(np.abs(seq[0] - V0))), float(np.max(np.abs(seq[-1] - V1)))]
            assert max(errors) / scale < 1e-8
            trials.append(
                dict(
                    setup_s=setup,
                    one_frame_s=single,
                    sequence21_s=sequence,
                    setup_plus_one_s=setup + single,
                    setup_plus_21_s=setup + sequence,
                    endpoint_max_abs_error=max(errors),
                    endpoint_relative_error=max(errors) / scale,
                )
            )
        record = dict(
            source=a,
            target=b,
            vertices=len(V0),
            triangles=len(F),
            frames=21,
            load_and_pair_validation_s=load_seconds,
            solver=interp.recon.backend,
            trials=trials,
            median={key: statistics.median(t[key] for t in trials) for key in trials[0]},
            all_finite=True,
            connected=True,
            midpoint_area_ratio=dict(rotation=area_ratio(F, middle, V0)),
        )
        results.append(record)
        print(a, "->", b, len(V0), "vertices;", record["median"], flush=True)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    report = dict(
        version=__version__,
        measured_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        kind="Internal reproducibility measurement; not an accredited test certificate",
        protocol="Three trials per pair, median and raw trials; setup includes validation, deformation gradients, polar decomposition and factorization. Mesh loading, OBJ export, GIF and figures are excluded from compute timings. 21 frames is our protocol, not a frame count specified in the project plan.",
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            cpu=cpu,
            logical_cpu_count=os.cpu_count(),
            packages={
                name: metadata.version(name)
                for name in ["numpy", "scipy", "libigl", "Pillow", "matplotlib"]
            },
        ),
        results=results,
    )
    out = ROOT / "docs/registration/evidence"
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (out / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "source",
                "target",
                "vertices",
                "triangles",
                "setup_s",
                "one_frame_s",
                "sequence21_s",
                "setup_plus_21_s",
                "endpoint_relative_error",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {key: result.get(key, result["median"].get(key)) for key in writer.fieldnames}
            )


if __name__ == "__main__":
    main()
