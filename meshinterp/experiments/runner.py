import time

import numpy as np

from ..models import InterpolationConfig, OutputConfig
from ..pipeline import run_pipeline
from ..reporting import save_report
from ..visualization import comparison_strip, filmstrip, save_image
from .evaluation import evaluate, ground_truth_error, plot
from .inputs import load_input


def save_strips(pair, result, args, directory) -> list[str]:
    times = np.linspace(0, 1, args.strip_frames or args.frames)
    rotation = [result.interpolator(t) for t in times]
    labels = [f"t={t:.2f}" for t in times]
    common = dict(view=args.view, size=args.strip_size)
    strip = filmstrip(rotation, pair.faces, labels=labels, cols=args.strip_cols, **common)
    paths = [save_image(str(directory / "filmstrip.png"), strip)]
    if pair.ground_truth is not None:
        indices = np.rint(times * (len(pair.ground_truth) - 1)).astype(int)
        image = comparison_strip(
            [list(pair.ground_truth[indices]), rotation],
            pair.faces,
            row_labels=["Ground truth", "Rotation"],
            col_labels=labels,
            **common,
        )
        paths.append(save_image(str(directory / "comparison_gt.png"), image))
    return paths


def print_metrics(rows):
    print(f"\n{'t':>5} | {'Area ratio':>10} | {'Min sigma2':>10} | Flipped normals")
    for row in rows:
        print(
            f"{row['t']:5.2f} | {row['area_rot']:9.3f} | "
            f"{row['min_sv_rot']:9.3f} | {row['flip_rot']:5d}"
        )


def run(args) -> dict:
    output = OutputConfig(
        directory=args.out,
        save_obj=not args.no_obj,
        save_gif=not args.no_gif,
        gif_size=args.gif_size,
        fps=args.fps,
        view=args.view,
    )
    started = time.perf_counter()
    pair = load_input(args)
    load_seconds = time.perf_counter() - started
    print(pair.description)
    result, report = run_pipeline(
        pair, InterpolationConfig(frames=args.frames), output, load_seconds=load_seconds
    )
    started = time.perf_counter()
    rows = evaluate(result.interpolator, pair.faces, pair.source, min(args.frames, 11))
    print_metrics(rows)
    report["metrics"] = rows
    if pair.ground_truth is not None:
        errors = ground_truth_error(result.interpolator, pair.ground_truth)
        report["ground_truth_errors"] = errors
        if errors:
            mean_error = np.mean([row[1] for row in errors])
            print(f"Mean intermediate-frame error: {mean_error:.5f}")
    plot(rows, output.path / "metrics.png")
    report["timings_seconds"]["evaluation_and_plot"] = time.perf_counter() - started
    if not args.no_strip:
        started = time.perf_counter()
        save_strips(pair, result, args, output.path)
        report["outputs"]["figure"] = True
        report["timings_seconds"]["filmstrips"] = time.perf_counter() - started
    save_report(report, output.path)
    return report
