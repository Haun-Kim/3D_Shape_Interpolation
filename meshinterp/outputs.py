import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .editing import RegionSelection
from .interpolation import LocalShapeInterpolator
from .io import write_obj, write_obj_sequence
from .models import InterpolationResult, MeshPair, OutputConfig
from .visualization import filmstrip, save_gif, save_image


def export_obj_sequences(pair: MeshPair, result: InterpolationResult, directory):
    directory = Path(directory)
    write_obj(directory / "input/source.obj", pair.source, pair.faces)
    write_obj(directory / "input/target.obj", pair.target, pair.faces)
    write_obj_sequence(directory / "rotation", result.frames, pair.faces, "rot")
    if pair.ground_truth is not None:
        indices = np.rint(result.times * (len(pair.ground_truth) - 1)).astype(int)
        write_obj_sequence(directory / "groundtruth", pair.ground_truth[indices], pair.faces, "gt")


def export_figure(pair: MeshPair, result: InterpolationResult, options: OutputConfig):
    indices = np.unique(
        np.linspace(0, len(result.frames) - 1, min(5, len(result.frames))).astype(int)
    )
    times = result.times[indices]
    image = filmstrip(
        [result.frames[i] for i in indices],
        pair.faces,
        view=options.view,
        size=240,
        labels=[f"t={t:.2f}" for t in times],
        up_axis=options.up_axis,
    )
    return save_image(str(options.path / "filmstrip.png"), image)


def export_result(
    pair: MeshPair,
    result: InterpolationResult,
    options: OutputConfig,
    progress: Callable[[str], None] | None = print,
) -> list[str]:
    options.path.mkdir(parents=True, exist_ok=True)
    artifacts = []
    started = time.perf_counter()
    if isinstance(result.interpolator, LocalShapeInterpolator):
        np.savetxt(options.path / "region_weights.txt", result.interpolator.weights, fmt="%.17g")
        selection = RegionSelection(pair, result.interpolator.weights)
        for vertex, target in zip(
            result.interpolator.handle_vertices, result.interpolator.handle_targets, strict=True
        ):
            selection.set_handle(vertex, target)
        selection.save(options.path / "region.json")
        artifacts.extend(["region_weights.txt", "region.json"])
    if options.save_obj:
        export_obj_sequences(pair, result, options.path)
        artifacts.extend(["input/", "rotation/"])
        if pair.ground_truth is not None:
            artifacts.append("groundtruth/")
    result.timings["obj_export"] = time.perf_counter() - started
    started = time.perf_counter()
    if options.save_gif:
        if progress:
            progress(
                f"Rendering GIF: {len(result.frames)} frames, {options.gif_size}px, {options.fps}fps"
            )
        save_gif(
            options.path / "animation.gif",
            result.frames,
            pair.faces,
            view=options.view,
            size=options.gif_size,
            fps=options.fps,
            up_axis=options.up_axis,
        )
        artifacts.append("animation.gif")
    if options.save_figure:
        artifacts.append(export_figure(pair, result, options))
    result.timings["render_and_encode"] = time.perf_counter() - started
    return artifacts
