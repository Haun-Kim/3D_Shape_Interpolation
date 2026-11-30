import argparse
from pathlib import Path

import numpy as np

from ..models import MeshPair
from .region import RegionSelection


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Edit and save a local region; generate results separately with --region-file"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("out/region.json"),
        help="Save or resume an ROI and handle selection",
    )
    parser.add_argument(
        "--region-mask", type=Path, help="Initialize a new selection with an existing weight mask"
    )
    parser.add_argument("--up-axis", type=int, choices=[1, 2], default=2)
    parser.add_argument("--screenshot", type=Path, help="Save an editor screenshot and exit")
    args = parser.parse_args(argv)
    try:
        from .viewer import RegionEditor

        pair = MeshPair.from_files(args.source, args.target)
        if args.selection.exists():
            if args.region_mask is not None:
                raise ValueError("Use either an existing selection or an initial region mask")
            selection = RegionSelection.from_file(args.selection, pair)
        else:
            weights = np.loadtxt(args.region_mask, ndmin=1) if args.region_mask else None
            selection = RegionSelection(pair, weights)
        editor = RegionEditor(selection, args.selection, args.up_axis)
        editor.show(args.screenshot)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"Editor error: {error}\n")


if __name__ == "__main__":
    main()
