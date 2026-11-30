import os
import re

import numpy as np

from ..io import load_mesh
from ..validation import validate_mesh_pair


def load_tosca_pair(root, shape_a="horse0", shape_b="horse5"):
    root = os.path.expanduser(str(root))
    names = [re.fullmatch(r"([a-z]+)\d+", name) for name in (shape_a, shape_b)]
    if not all(names):
        raise ValueError("TOSCA pose names must follow the pattern horse0 or centaur3")
    if names[0].group(1) != names[1].group(1):
        raise ValueError("TOSCA correspondence requires poses from the same category")

    meshes = []
    for name in (shape_a, shape_b):
        V = np.loadtxt(os.path.join(root, name + ".vert"), ndmin=2)
        F = np.loadtxt(os.path.join(root, name + ".tri"), dtype=np.int64, ndmin=2) - 1
        meshes.append((V, F))
    (V0, F0), (V1, F1) = meshes
    return validate_mesh_pair(V0, F0, V1, F1)


def load_faust_registration(root, subject, pose):
    if not (0 <= subject <= 9 and 0 <= pose <= 9):
        raise ValueError(f"subject and pose must be between 0 and 9: ({subject}, {pose})")
    idx = subject * 10 + pose
    path = os.path.join(root, f"tr_reg_{idx:03d}.ply")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; check MPI-FAUST/training/registrations")
    return load_mesh(path)


def load_faust_pair(root, subject_a=0, pose_a=0, subject_b=None, pose_b=3):
    if subject_b is None:
        subject_b = subject_a
    Va, Fa = load_faust_registration(root, subject_a, pose_a)
    Vb, Fb = load_faust_registration(root, subject_b, pose_b)
    return validate_mesh_pair(Va, Fa, Vb, Fb)


def load_dfaust(h5_path, seq_name, frames=None):
    import h5py

    with h5py.File(h5_path, "r") as fh:
        if seq_name not in fh:
            raise KeyError(
                f"Sequence '{seq_name}' not found. Available: {[k for k in fh.keys()][:20]} ..."
            )
        arr = fh[seq_name][()]  # (6890, 3, T)
        F = fh["faces"][()].astype(np.int32)  # (13776, 3)
    V_seq = np.transpose(arr, (2, 0, 1)).astype(np.float64)
    if frames is not None:
        V_seq = V_seq[list(frames)]
    return V_seq, F


def list_dfaust_sequences(h5_path):
    import h5py

    with h5py.File(h5_path, "r") as fh:
        return sorted(k for k in fh.keys() if k != "faces")
