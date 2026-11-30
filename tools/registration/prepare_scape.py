import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from meshinterp.io import load_mesh
from meshinterp.validation import validate_mesh_pair


def main():
    base = ROOT / "data/SCAPE"
    files = sorted((base / "raw").glob("*.off"))
    if not files:
        raise ValueError("Download the original SCAPE meshes into data/SCAPE/raw first")
    reference, faces = load_mesh(files[0])
    destination = base / "off"
    destination.mkdir(exist_ok=True)
    records = []
    for path in files:
        vertices, original_faces = load_mesh(path)
        validate_mesh_pair(reference, faces, vertices, faces)
        output = destination / path.name
        with output.open("w") as stream:
            stream.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
            np.savetxt(stream, vertices, fmt="%.17g")
            np.savetxt(stream, np.column_stack([np.full(len(faces), 3), faces]), fmt="%d")
        restored, restored_faces = load_mesh(output)
        if not np.array_equal(vertices, restored) or not np.array_equal(faces, restored_faces):
            raise ValueError(f"Prepared mesh changed vertex data or template faces: {path.name}")
        records.append(
            dict(
                filename=path.name,
                vertices=len(vertices),
                triangles=len(faces),
                original_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                prepared_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                vertex_coordinates_identical=True,
                vertex_order_preserved=True,
                original_faces_identical=np.array_equal(original_faces, faces),
            )
        )
    summary = dict(
        dataset="SCAPE",
        meshes=len(records),
        vertices_per_mesh=len(reference),
        triangles_per_mesh=len(faces),
        reference_mesh=files[0].name,
        preparation="Preserve all original vertex coordinates and indices; use the first mesh's faces for all poses. No correspondence estimation or vertex resampling.",
        common_connectivity_verified=True,
        coordinates_and_order_preserved=True,
        files=records,
    )
    (base / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Prepared and verified {len(records)} meshes with common connectivity")


if __name__ == "__main__":
    main()
