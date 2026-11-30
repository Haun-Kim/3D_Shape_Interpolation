import argparse
import time
from pathlib import Path

import numpy as np

from ._version import __version__
from .editing import RegionSelection
from .models import InterpolationConfig, MeshPair, OutputConfig
from .pipeline import run_pipeline

VERSION = __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Global or local mesh interpolation with provided correspondence"
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--source", required=True, type=Path, help="Source mesh (.off/.obj/.ply)")
    parser.add_argument(
        "--target", required=True, type=Path, help="Target mesh with matching vertex indices"
    )
    parser.add_argument("--out", type=Path, default=Path("out/interpolation"))
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--gif-size", type=int, default=400)
    parser.add_argument("--view", default="diag", help="Camera preset or 'az,el'")
    parser.add_argument("--up-axis", type=int, choices=[1, 2], default=2)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-obj", action="store_true")
    parser.add_argument("--figure", action="store_true", help="Save a PNG frame strip")
    parser.add_argument(
        "--align",
        action="store_true",
        help="Rigidly rotate and move the target onto the source before interpolating",
    )
    region = parser.add_mutually_exclusive_group()
    region.add_argument(
        "--region-mask",
        type=Path,
        help="Text file with one region weight in [0, 1] per vertex; 0 fixes a vertex",
    )
    region.add_argument(
        "--region-file", type=Path, help="Saved ROI and handle selection from the region editor"
    )
    region.add_argument(
        "--region-axis", choices=["x", "y", "z"], help="Generate a local region along a source axis"
    )
    parser.add_argument(
        "--region-range",
        type=float,
        nargs=2,
        metavar=("START", "END"),
        help="Normalized axis positions for weights 0 and 1 (default: 0.5 0.75); requires --region-axis",
    )
    return parser


def run(args) -> dict:
    started = time.perf_counter()
    if args.region_range is not None and args.region_axis is None:
        raise ValueError("--region-range requires --region-axis")
    weights = np.loadtxt(args.region_mask, ndmin=1) if args.region_mask is not None else None
    output = OutputConfig(
        directory=args.out,
        save_obj=not args.no_obj,
        save_gif=not args.no_gif,
        save_figure=args.figure,
        gif_size=args.gif_size,
        fps=args.fps,
        view=args.view,
        up_axis=args.up_axis,
    )
    pair = MeshPair.from_files(args.source, args.target)
    selection = RegionSelection.from_file(args.region_file, pair) if args.region_file else None
    if args.region_axis is not None:
        selection = RegionSelection.from_axis(
            pair, args.region_axis, *(args.region_range or (0.5, 0.75))
        )
    handle_targets = selection.handle_targets if selection is not None else None
    if args.align:
        # A saved selection matches the files as loaded, so align after reading it and
        # move its handle targets with the target mesh.
        pair = pair.aligned()
        if handle_targets is not None and len(handle_targets):
            handle_targets = pair.alignment.apply(handle_targets)
    config = InterpolationConfig(
        frames=args.frames,
        region_weights=selection.weights if selection is not None else weights,
        handle_vertices=selection.handle_vertices if selection is not None else None,
        handle_targets=handle_targets,
    )
    _, report = run_pipeline(pair, config, output, load_seconds=time.perf_counter() - started)
    return report


def main(argv=None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"Input/execution error: {error}\n")


def entrypoint() -> int:
    main()
    return 0
