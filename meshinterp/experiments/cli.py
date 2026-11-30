import argparse
from pathlib import Path

from ..visualization import VIEW_PRESETS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = str(PROJECT_ROOT / "data")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="3D mesh interpolation experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--source",
        default="synthetic",
        choices=["synthetic", "tosca", "faust", "dfaust", "remesh", "files"],
    )

    p.add_argument(
        "--tosca-root",
        default=str(PROJECT_ROOT / "data" / "TOSCA" / "raw"),
        help="Directory containing TOSCA .vert/.tri files",
    )
    p.add_argument("--tosca-a", default="horse0", help="TOSCA source pose")
    p.add_argument("--tosca-b", default="horse5", help="TOSCA target pose from the same category")

    p.add_argument("--source-mesh", help="Source mesh file (.ply/.obj/.stl)")
    p.add_argument("--target-mesh", help="Target mesh file")
    p.add_argument(
        "--markers-file", help="Marker file created with python -m meshinterp.correspondence.cli"
    )
    p.add_argument(
        "--save-registered", help="Registration output path (default: <out>/registered_source.obj)"
    )
    p.add_argument("--use-cached", action="store_true", help="Reuse cached registration results")
    p.add_argument(
        "--force-register",
        action="store_true",
        help="Run registration even when connectivity matches",
    )
    p.add_argument(
        "--data-root",
        default=DATA_ROOT,
        help="Dataset root; subdirectories are selected by --source",
    )
    # FAUST
    p.add_argument(
        "--subject-a",
        "--subject",
        type=int,
        default=0,
        dest="subject_a",
        help="FAUST source subject (0-9)",
    )
    p.add_argument(
        "--subject-b",
        type=int,
        default=None,
        dest="subject_b",
        help="FAUST target subject (0-9; defaults to --subject-a)",
    )
    p.add_argument("--pose-a", type=int, default=0, help="FAUST source pose (0-9)")
    p.add_argument("--pose-b", type=int, default=3, help="FAUST target pose (0-9)")
    # DFAUST
    p.add_argument("--gender", default="f", choices=["f", "m"])
    p.add_argument(
        "--seq", default="", help="DFAUST sequence name (defaults to the first sequence)"
    )
    p.add_argument("--frame-a", type=int, default=0)
    p.add_argument("--frame-b", type=int, default=30)
    p.add_argument("--list", action="store_true", help="List DFAUST sequences and exit")

    p.add_argument("--synthetic", default="bend", choices=["bend", "twist", "scale"])

    p.add_argument(
        "--markers", type=int, default=32, help="Number of nonrigid registration markers"
    )
    p.add_argument("--remesh-ratio", type=float, default=0.45, help="Target decimation ratio")

    p.add_argument("--frames", type=int, default=21)
    p.add_argument("--out", default="out")
    p.add_argument("--no-obj", action="store_true", help="Skip OBJ sequence export")

    p.add_argument(
        "--view",
        default="front",
        help="Camera preset: "
        + "|".join(sorted(VIEW_PRESETS))
        + " or 'az,el' in degrees; use front for FAUST and diag for animals",
    )
    p.add_argument(
        "--strip-frames",
        type=int,
        default=None,
        help="Number of strip frames (defaults to --frames)",
    )
    p.add_argument("--strip-size", type=int, default=300, help="Pixel size of each strip frame")
    p.add_argument("--strip-cols", type=int, default=None, help="Number of strip columns")
    p.add_argument(
        "--no-strip", action="store_true", help="Skip PNG frame strips while keeping the GIF"
    )
    p.add_argument("--no-gif", action="store_true", help="Skip GIF export")
    p.add_argument("--gif-size", type=int, default=400, help="GIF size in pixels")
    p.add_argument("--fps", type=int, default=12, help="GIF frames per second")
    a = p.parse_args(argv)
    if a.frames < 2:
        p.error("--frames must be at least 2")
    if a.fps < 1 or a.fps > 100:
        p.error("--fps must be between 1 and 100 (GIF timing resolution: 10 ms)")
    if a.gif_size < 1 or a.strip_size < 1:
        p.error("--gif-size and --strip-size must be positive")
    if a.strip_frames is not None and a.strip_frames < 1:
        p.error("--strip-frames must be at least 1")
    if a.strip_cols is not None and a.strip_cols < 1:
        p.error("--strip-cols must be at least 1")
    return a


def main(argv=None):
    from .runner import run

    args = parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(f"Input/execution error: {error}") from error


if __name__ == "__main__":
    main()
