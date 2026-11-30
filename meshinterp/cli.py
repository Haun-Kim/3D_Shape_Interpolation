import argparse
import time
from pathlib import Path

from ._version import __version__
from .interpolation import ShapeInterpolator
from .io import load_mesh, write_obj_sequence
from .validation import validate_mesh_pair


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mesh-interpolate",
        description="Shape interpolation between two meshes with the same vertex order and faces",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--source", required=True, type=Path, help="Source mesh (.off/.obj/.ply)")
    parser.add_argument(
        "--target", required=True, type=Path, help="Target mesh with matching vertex indices"
    )
    parser.add_argument("--out", type=Path, default=Path("out/interpolation"))
    parser.add_argument("--frames", type=int, default=21, help="Frames including both ends")
    return parser


def run(args) -> dict:
    if args.frames < 2:
        raise ValueError("--frames must be at least 2")
    V0, F0 = load_mesh(args.source)
    V1, F1 = load_mesh(args.target)
    validate_mesh_pair(V0, F0, V1, F1)
    started = time.perf_counter()
    interpolator = ShapeInterpolator(V0, V1, F0)
    frames = interpolator.sequence(args.frames)
    seconds = time.perf_counter() - started
    paths = write_obj_sequence(args.out, frames, F0)
    print(
        f"{len(V0):,} vertices, {len(F0):,} triangles, {len(frames)} frames: "
        f"{seconds:.3f} s ({interpolator.recon.backend}) -> {args.out}"
    )
    return dict(
        vertices=len(V0),
        triangles=len(F0),
        frames=len(frames),
        interpolation_seconds=seconds,
        solver=interpolator.recon.backend,
        obj_files=paths,
    )


def main(argv=None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Input/execution error: {error}\n")


def entrypoint() -> int:
    main()
    return 0
