from pathlib import Path

import numpy as np

from ..correspondence.markers import load_markers, report_markers
from ..correspondence.nonrigid import NonRigidRegistration, farthest_point_indices, remesh
from ..datasets.synthetic import make_blob, twist
from ..io import load_mesh, write_obj
from ..models import MeshPair
from ..validation import same_connectivity, validate_mesh


def load_files(args) -> MeshPair:
    if not args.source_mesh or not args.target_mesh:
        raise ValueError("Both --source-mesh and --target-mesh are required")
    source, source_faces = validate_mesh(*load_mesh(args.source_mesh))
    target, target_faces = validate_mesh(*load_mesh(args.target_mesh))
    shared = source.shape == target.shape and same_connectivity(source_faces, target_faces)
    if shared and not args.force_register:
        print("Shared connectivity confirmed; using the provided vertex correspondence")
        return MeshPair(source, target, source_faces, "Files with provided vertex correspondence")

    cache = Path(
        args.save_registered or Path(args.out).expanduser() / "registered_source.obj"
    ).expanduser()
    if args.use_cached and cache.exists():
        cached, cached_faces = validate_mesh(*load_mesh(cache))
        if cached.shape == source.shape and same_connectivity(source_faces, cached_faces):
            return MeshPair(source, cached, source_faces, f"Cached registration: {cache}")
        print("Cached connectivity does not match; recomputing registration")

    markers = load_markers(args.markers_file, source, target) if args.markers_file else None
    if markers is None:
        print("Note: registration without markers can fail for large pose differences")
    else:
        report_markers(source, target, markers)
    registration = NonRigidRegistration(source, source_faces, target, target_faces, markers)
    registered_target = registration.fit(verbose=True)
    error = registration.surface_error(registered_target)
    print(
        f"Registration {registration.fit_time:.2f}s; relative surface error {100 * error['rel_mean']:.3f}%"
    )
    write_obj(cache, registered_target, source_faces)
    return MeshPair(
        source,
        registered_target,
        source_faces,
        "Files with nonrigid registration before interpolation",
    )


def load_remeshed(args) -> MeshPair:
    source, source_faces = make_blob(subdiv=4)
    true_target = twist(source, angle_per_unit=1.0)
    target, target_faces = remesh(true_target, source_faces, ratio=args.remesh_ratio)
    source_indices = farthest_point_indices(source, args.markers)
    target_indices = [
        np.argmin(np.linalg.norm(target - true_target[i], axis=1)) for i in source_indices
    ]
    markers = np.column_stack([source_indices, target_indices])
    registration = NonRigidRegistration(source, source_faces, target, target_faces, markers)
    registered_target = registration.fit(verbose=True)
    error = registration.surface_error(registered_target)
    print(
        f"Registration {registration.fit_time:.2f}s; relative surface error {100 * error['rel_mean']:.3f}%"
    )
    return MeshPair(
        source,
        registered_target,
        source_faces,
        "Synthetic remeshing -> registration -> interpolation",
    )
