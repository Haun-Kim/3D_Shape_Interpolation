from pathlib import Path

from ..datasets import (
    bend,
    list_dfaust_sequences,
    load_dfaust,
    load_faust_pair,
    load_tosca_pair,
    make_cylinder,
    make_icosphere,
    twist,
)
from ..models import MeshPair

FAUST_SUBDIR = "MPI-FAUST/training/registrations"
DFAUST_FILE = {"f": "DFAUST/registrations_f.hdf5", "m": "DFAUST/registrations_m.hdf5"}


def require(path, description):
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def load_tosca(args) -> MeshPair:
    root = require(args.tosca_root, "TOSCA raw directory")
    source, target, faces = load_tosca_pair(root, args.tosca_a, args.tosca_b)
    return MeshPair(
        source, target, faces, f"TOSCA {args.tosca_a} → {args.tosca_b} (provided correspondence)"
    )


def load_faust(args) -> MeshPair:
    root = require(Path(args.data_root).expanduser() / FAUST_SUBDIR, "FAUST registrations")
    subject_b = args.subject_b if args.subject_b is not None else args.subject_a
    source, target, faces = load_faust_pair(
        root, args.subject_a, args.pose_a, subject_b, args.pose_b
    )
    description = f"FAUST subject {args.subject_a} pose {args.pose_a} → subject {subject_b} pose {args.pose_b}"
    return MeshPair(source, target, faces, description)


def load_dfaust_input(args) -> MeshPair:
    path = require(
        Path(args.data_root).expanduser() / DFAUST_FILE[args.gender], "DFAUST registrations"
    )
    available = list_dfaust_sequences(path)
    if args.list:
        print(f"{path}\n{len(available)} sequences:")
        for name in available:
            print(f"  {name}")
        raise SystemExit(0)
    if not available:
        raise ValueError("DFAUST file contains no sequences")
    name = args.seq or available[0]
    if name not in available:
        raise ValueError(
            f"DFAUST sequence {name!r} not found; use --list to inspect available sequences"
        )
    sequence, faces = load_dfaust(path, name)
    start, end = args.frame_a, min(args.frame_b, len(sequence) - 1)
    if not 0 <= start < end < len(sequence):
        raise ValueError(
            f"DFAUST frames must satisfy 0 <= frame-a < frame-b <= {len(sequence) - 1}"
        )
    return MeshPair(
        sequence[start],
        sequence[end],
        faces,
        f"DFAUST {name}, frame {start} → {end}",
        ground_truth=sequence[start : end + 1],
    )


def load_synthetic(args) -> MeshPair:
    if args.synthetic == "bend":
        source, faces = make_cylinder()
        target = bend(source, curvature=1.5)
    else:
        source, faces = make_icosphere(4)
        target = twist(source, angle_per_unit=1.5) if args.synthetic == "twist" else 1.8 * source
    return MeshPair(source, target, faces, f"Synthetic: {args.synthetic}")


def load_input(args) -> MeshPair:
    adapters = {
        "tosca": load_tosca,
        "faust": load_faust,
        "dfaust": load_dfaust_input,
        "synthetic": load_synthetic,
    }
    if args.source in adapters:
        return adapters[args.source](args)

    from .registration_inputs import load_files, load_remeshed

    return {"files": load_files, "remesh": load_remeshed}[args.source](args)
