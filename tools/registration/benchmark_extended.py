import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import re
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
from meshinterp import LocalShapeInterpolator, MeshPair, ShapeInterpolator, __version__
from meshinterp.editing import RegionSelection
from meshinterp.io import load_mesh
from meshinterp.validation import validate_mesh_pair


def select_pairs(names, exhaustive):
    if exhaustive:
        return list(itertools.combinations(names, 2))
    return sorted(
        set(
            [(names[0], name) for name in names[1:]] + list(zip(names[:-1], names[1:], strict=True))
        )
    )


def global_trial(source, target, faces, frames):
    started = time.perf_counter()
    interp = ShapeInterpolator(source, target, faces)
    setup = time.perf_counter() - started
    started = time.perf_counter()
    sequence = interp.sequence(frames)
    elapsed = time.perf_counter() - started
    scale = max(float(np.linalg.norm(np.ptp(source, axis=0))), 1.0)
    error = (
        max(
            float(np.max(np.abs(sequence[0] - source))),
            float(np.max(np.abs(sequence[-1] - target))),
        )
        / scale
    )
    finite = all(np.isfinite(vertices).all() for vertices in sequence)
    return dict(
        setup_s=setup,
        sequence_s=elapsed,
        compute_total_s=setup + elapsed,
        endpoint_relative_error=error,
        all_finite=finite,
        numerical_pass=bool(finite and error < 1e-8),
        solver=interp.recon.backend,
    )


def local_trial(source, target, faces, axis, handles, frames):
    pair = MeshPair(source, target, faces)
    selection = RegionSelection.from_axis(pair, axis, 0.45, 0.7)
    if handles:
        candidates = np.flatnonzero(selection.weights >= 0.95)
        indices = np.unique(np.linspace(0, len(candidates) - 1, 3, dtype=int))
        for vertex in candidates[indices]:
            selection.set_handle(int(vertex))
    started = time.perf_counter()
    interp = LocalShapeInterpolator(
        source,
        target,
        faces,
        selection.weights,
        selection.handle_vertices,
        selection.handle_targets,
    )
    setup = time.perf_counter() - started
    started = time.perf_counter()
    sequence = interp.sequence(frames)
    elapsed = time.perf_counter() - started
    fixed_error = max(
        float(np.max(np.abs(vertices[interp.fixed_vertices] - source[interp.fixed_vertices])))
        for vertices in sequence
    )
    handle_error = 0.0
    if len(interp.handle_vertices):
        handle_error = max(
            float(
                np.max(
                    np.abs(
                        vertices[interp.handle_vertices]
                        - ((1 - t) * source[interp.handle_vertices] + t * interp.handle_targets)
                    )
                )
            )
            for t, vertices in zip(np.linspace(0, 1, frames), sequence, strict=True)
        )
    finite = all(np.isfinite(vertices).all() for vertices in sequence)
    scale = max(float(np.linalg.norm(np.ptp(source, axis=0))), 1.0)
    source_error = float(np.max(np.abs(sequence[0] - source))) / scale
    return dict(
        axis=axis,
        handles=len(interp.handle_vertices),
        active_vertices=len(interp.active_vertices),
        fixed_vertices=len(interp.fixed_vertices),
        setup_s=setup,
        sequence_s=elapsed,
        compute_total_s=setup + elapsed,
        outside_max_abs_displacement=fixed_error,
        handle_trajectory_max_abs_error=handle_error,
        source_endpoint_relative_error=source_error,
        all_finite=finite,
        numerical_pass=bool(
            finite and fixed_error == 0 and handle_error == 0 and source_error < 1e-8
        ),
    )


def summarize(records):
    groups = []
    for dataset, group in sorted({(r["dataset"], r["group"]) for r in records}):
        selected = [r for r in records if r["dataset"] == dataset and r["group"] == group]
        completed = [r for r in selected if "trials" in r]
        times = [r["median"]["compute_total_s"] for r in completed]
        raw = [t["compute_total_s"] for r in completed for t in r["trials"]]
        groups.append(
            dict(
                dataset=dataset,
                group=group,
                pairs=len(selected),
                models=len({name for r in selected for name in (r["source"], r["target"])}),
                vertices=selected[0]["vertices"],
                numerical_passes=sum(r.get("numerical_pass", False) for r in selected),
                median_compute_s=statistics.median(times) if times else None,
                min_pair_median_s=min(times) if times else None,
                max_pair_median_s=max(times) if times else None,
                max_trial_compute_s=max(raw) if raw else None,
                plan_eligible=selected[0]["plan_eligible"],
                plan_pass_all_trials=sum(r.get("plan_pass_all_trials", False) for r in selected),
            )
        )
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tosca-root", type=Path, default=ROOT / "data/TOSCA/off")
    parser.add_argument("--scape-root", type=Path, default=ROOT / "data/SCAPE/off")
    parser.add_argument("--reuse-from", type=Path)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/registration/evidence")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = {}
    groups = {}
    inventory = []
    paths = [("TOSCA", path) for path in sorted(args.tosca_root.glob("*.off"))]
    paths += [("SCAPE", path) for path in sorted(args.scape_root.glob("*.off"))]
    if not paths or not any(dataset == "SCAPE" for dataset, _ in paths):
        raise ValueError("Both TOSCA and prepared SCAPE meshes are required")
    for dataset, path in paths:
        if dataset == "TOSCA":
            match = re.fullmatch(r"([a-z]+)(\d+)", path.stem)
            if match is None:
                raise ValueError(f"Unexpected TOSCA mesh name: {path.name}")
            group, order = match[1], int(match[2])
        else:
            order = int(path.stem.removeprefix("mesh"))
            group = "human"
        key = f"{dataset}/{path.stem}"
        cache[key] = load_mesh(path)
        groups.setdefault((dataset, group), []).append((order, key))
        vertices, faces = cache[key]
        inventory.append(
            dict(
                dataset=dataset,
                group=group,
                name=key,
                vertices=len(vertices),
                triangles=len(faces),
                file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    tasks = []
    representatives = []
    for (dataset, group), ordered in sorted(groups.items()):
        names = [name for _, name in sorted(ordered)]
        vertices = len(cache[names[0]][0])
        eligible = 10_000 <= vertices <= 20_000
        pairs = select_pairs(names, exhaustive=eligible and len(names) <= 20)
        for source, target in pairs:
            tasks.append((dataset, group, source, target, eligible))
        representatives.append((dataset, group, *pairs[0], eligible))
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    report = dict(
        version=__version__,
        started_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        complete=False,
        frames=args.frames,
        repeats=args.repeats,
        protocol={
            "global_pairs": "All unordered pairs for plan-range groups of at most 20 poses; otherwise anchor-to-all plus adjacent poses. SCAPE uses 139 selected pairs, not all 2485 combinations.",
            "timing": "Fresh interpolator for every trial; setup + sequence; mesh loading, validation of the two face arrays, output export and rendering excluded. Constructor validation included.",
            "numerical": "Every frame finite; source and target relative endpoint errors < 1e-8. Scale=max(source bounding-box diagonal, 1).",
            "plan_goal": "At most 2 seconds, evaluated only for meshes with 10000-20000 original vertices; 21 frames is an internal protocol.",
            "local_cases": "First selected pair per group; x/y/z axis ROI, with and without 3 handles; one run per case, no local timing pass threshold.",
        },
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            cpu=cpu,
            thread_environment={
                key: os.environ.get(key)
                for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]
            },
            packages={
                name: metadata.version(name) for name in ["numpy", "scipy", "libigl", "trimesh"]
            },
        ),
        inventory=inventory,
        expected_global_pairs=len(tasks),
        expected_local_cases=len(representatives) * 6,
        global_results=[],
        local_results=[],
    )
    reused_global = {}
    reused_local = {}
    if args.reuse_from:
        previous = json.loads(args.reuse_from.read_text())
        if (
            not previous["complete"]
            or previous["version"] != __version__
            or previous["frames"] != args.frames
            or previous["repeats"] != args.repeats
            or previous["environment"] != report["environment"]
        ):
            raise ValueError(
                "Previous measurements use a different version, protocol or environment"
            )
        previous_inputs = {r["name"]: r["file_sha256"] for r in previous["inventory"]}
        for item in inventory:
            if (
                item["dataset"] == "TOSCA"
                and previous_inputs.get(item["name"]) != item["file_sha256"]
            ):
                raise ValueError(f"Input changed since previous measurement: {item['name']}")
        manifest = json.loads(
            (ROOT / "docs/registration/evidence/source_manifest.json").read_text()
        )
        for item in manifest["files"]:
            if (
                item["program_source"]
                and hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]
            ):
                raise ValueError(f"Program source changed: {item['path']}")
        reused_global = {
            (r["source"], r["target"]): r
            for r in previous["global_results"]
            if r["dataset"] == "TOSCA"
        }
        reused_local = {
            (r["source"], r["target"], r["axis"], r["with_handles"]): r
            for r in previous["local_results"]
            if r["dataset"] == "TOSCA"
        }
        report["reused_measurements"] = dict(
            dataset="TOSCA",
            source_report_sha256=hashlib.sha256(args.reuse_from.read_bytes()).hexdigest(),
            original_started_at=previous["started_at"],
            original_finished_at=previous["finished_at"],
            input_checksums_identical=True,
            core_source_checksums_identical=True,
            protocol_and_environment_identical=True,
        )
    destination = args.out / "extended_benchmark.json"

    def checkpoint():
        report["group_summary"] = summarize(report["global_results"])
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(destination)

    checkpoint()
    print(
        f"Inventory: {len(inventory)} meshes; {len(tasks)} global pairs; {len(representatives) * 6} local cases",
        flush=True,
    )
    for index, (dataset, group, source, target, eligible) in enumerate(tasks, 1):
        if (source, target) in reused_global:
            record = dict(reused_global[source, target], reused=True)
            report["global_results"].append(record)
            print(f"Reused global {index}/{len(tasks)} {source} -> {target}", flush=True)
            if index % 10 == 0:
                checkpoint()
            continue
        V0, F0 = cache[source]
        V1, F1 = cache[target]
        record = dict(
            dataset=dataset,
            group=group,
            source=source,
            target=target,
            vertices=len(V0),
            plan_eligible=eligible,
        )
        try:
            V0, V1, faces = validate_mesh_pair(V0, F0, V1, F1)
            trials = [global_trial(V0, V1, faces, args.frames) for _ in range(args.repeats)]
            median = {
                key: statistics.median(t[key] for t in trials)
                for key in ["setup_s", "sequence_s", "compute_total_s", "endpoint_relative_error"]
            }
            record.update(
                trials=trials,
                median=median,
                numerical_pass=all(t["numerical_pass"] for t in trials),
                plan_pass_all_trials=bool(
                    eligible and all(t["compute_total_s"] <= 2 for t in trials)
                ),
            )
            print(
                f"Global {index}/{len(tasks)} {source} -> {target}: {median['compute_total_s']:.3f}s; numerical={record['numerical_pass']}",
                flush=True,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            record.update(error=f"{type(error).__name__}: {error}", numerical_pass=False)
            print(f"Global {index}/{len(tasks)} FAILED {source} -> {target}: {error}", flush=True)
        report["global_results"].append(record)
        if index % 10 == 0 or not record["numerical_pass"]:
            checkpoint()
    checkpoint()
    for dataset, group, source, target, _ in representatives:
        V0, F0 = cache[source]
        V1, F1 = cache[target]
        for axis, handles in itertools.product("xyz", [False, True]):
            if (source, target, axis, handles) in reused_local:
                record = dict(reused_local[source, target, axis, handles], reused=True)
                report["local_results"].append(record)
                continue
            record = dict(
                dataset=dataset,
                group=group,
                source=source,
                target=target,
                axis=axis,
                with_handles=handles,
            )
            try:
                V0, V1, faces = validate_mesh_pair(V0, F0, V1, F1)
                record.update(local_trial(V0, V1, faces, axis, handles, args.frames))
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                record.update(error=f"{type(error).__name__}: {error}", numerical_pass=False)
            report["local_results"].append(record)
            print(
                f"Local {len(report['local_results'])}/{report['expected_local_cases']} {source} axis={axis} handles={handles}: numerical={record['numerical_pass']}",
                flush=True,
            )
        checkpoint()
    report["complete"] = True
    report["newly_measured_global_pairs"] = sum(
        not r.get("reused", False) for r in report["global_results"]
    )
    report["newly_measured_local_cases"] = sum(
        not r.get("reused", False) for r in report["local_results"]
    )
    report["finished_at"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    checkpoint()
    fields = [
        "dataset",
        "group",
        "source",
        "target",
        "vertices",
        "plan_eligible",
        "numerical_pass",
        "plan_pass_all_trials",
        "compute_total_s",
        "endpoint_relative_error",
        "error",
    ]
    with (args.out / "extended_benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for record in report["global_results"]:
            writer.writerow(
                {name: record.get(name, record.get("median", {}).get(name)) for name in fields}
            )
    failures = sum(
        not r["numerical_pass"] for r in report["global_results"] + report["local_results"]
    )
    print(
        f"Complete: {len(report['global_results'])} global pairs, {len(report['local_results'])} local cases, {failures} numerical failures",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
