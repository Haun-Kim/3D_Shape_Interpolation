import argparse
import os

from ..io import load_mesh
from .markers import load_markers, pick_markers, render_markers, report_markers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--out", default="markers.txt")
    p.add_argument(
        "--load",
        default=None,
        help="Resume editing a marker file (defaults to an existing --out file)",
    )
    p.add_argument(
        "--render-only",
        action="store_true",
        help="Render marker diagnostics without opening a window",
    )
    p.add_argument("--no-image", action="store_true", help="Skip image export")
    p.add_argument("--image", default=None, help="Image output path (default: <out>.png)")
    p.add_argument("--view", default="front", help="Camera preset or az,el")
    p.add_argument("--size", type=int, default=500)
    a = p.parse_args()

    V0, F0 = load_mesh(a.source)
    V1, F1 = load_mesh(a.target)
    print(f"Source: {len(V0):,} vertices / {len(F0):,} faces")
    print(f"Target: {len(V1):,} vertices / {len(F1):,} faces")
    src = a.load or (a.out if os.path.exists(a.out) else None)
    initial = None
    if src and os.path.exists(src):
        initial = load_markers(src, V0, V1)
        print(f"Loaded {len(initial)} marker pairs: {src}")
        report_markers(V0, V1, initial)

    if a.render_only:
        if initial is None:
            raise SystemExit("--render-only requires an existing marker file")
        pairs = initial
    else:
        pairs = pick_markers(V0, F0, V1, F1, out_path=a.out, initial=initial)
        print(f"Selected {len(pairs)} marker pairs")

    if len(pairs) and not a.no_image:
        img = a.image or (os.path.splitext(a.out)[0] + ".png")
        p_ = render_markers(V0, F0, V1, F1, pairs, out_path=img, view=a.view, size=a.size)
        print(f"Marker image saved: {p_}")


if __name__ == "__main__":
    main()
