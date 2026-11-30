import time
from collections.abc import Callable

from .interpolation import LocalShapeInterpolator, ShapeInterpolator
from .models import InterpolationConfig, InterpolationResult, MeshPair, OutputConfig
from .outputs import export_result
from .reporting import build_report, save_report


def interpolate_pair(
    pair: MeshPair, config: InterpolationConfig | None = None
) -> InterpolationResult:
    config = config or InterpolationConfig()
    started = time.perf_counter()
    if config.region_weights is None:
        interp = ShapeInterpolator(pair.source, pair.target, pair.faces, pin=config.pin_vertex)
    else:
        interp = LocalShapeInterpolator(
            pair.source,
            pair.target,
            pair.faces,
            config.region_weights,
            config.handle_vertices,
            config.handle_targets,
        )
    setup_seconds = time.perf_counter() - started
    started = time.perf_counter()
    frames = interp.sequence(config.frames)
    sequence_seconds = time.perf_counter() - started
    return InterpolationResult(interp, frames, setup_seconds, sequence_seconds)


def run_pipeline(
    pair: MeshPair,
    config: InterpolationConfig | None = None,
    output: OutputConfig | None = None,
    *,
    load_seconds: float = 0.0,
    progress: Callable[[str], None] | None = print,
) -> tuple[InterpolationResult, dict]:
    started = time.perf_counter()
    output = output or OutputConfig()
    result = interpolate_pair(pair, config)
    result.timings["load_and_validate"] = load_seconds
    if progress:
        local = isinstance(result.interpolator, LocalShapeInterpolator)
        progress(f"Mode: {'local' if local else 'global'} interpolation")
        progress(
            f"{len(pair.source):,} vertices / {len(pair.faces):,} triangles; {len(result.frames)} frames"
        )
        if pair.alignment is not None:
            progress(
                f"Alignment: target rotated {pair.alignment.angle_degrees:.1f} deg and moved onto the source"
            )
        if local:
            interp = result.interpolator
            progress(
                f"Region: {len(interp.active_vertices):,} active / "
                f"{len(interp.fixed_vertices):,} fixed vertices; "
                f"{len(interp.handle_vertices)} handles"
            )
        progress(
            f"Compute: setup {result.setup_seconds:.3f}s + interpolation {result.sequence_seconds:.3f}s"
            f" = {result.setup_seconds + result.sequence_seconds:.3f}s"
        )
    export_result(pair, result, output, progress=progress)
    report_started = time.perf_counter()
    report = build_report(pair, result, output)
    result.timings["report_analysis"] = time.perf_counter() - report_started
    result.timings["total"] = load_seconds + time.perf_counter() - started
    report["timings_seconds"].update(result.timings)
    save_report(report, output.path)
    if progress:
        progress(
            f"Export: OBJ/region {result.timings['obj_export']:.3f}s; "
            f"render/encode {result.timings['render_and_encode']:.3f}s"
        )
        progress(f"Total: {result.timings['total']:.3f}s (including input, compute and export)")
        progress(f"Output: {output.path.resolve()}")
    return result, report
