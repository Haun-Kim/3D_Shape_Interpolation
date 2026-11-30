import numpy as np


def validate_mesh(V, F):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 3 or not np.isfinite(V).all():
        raise ValueError("Vertices must be a finite (n, 3) array")
    if F.ndim != 2 or F.shape[1] != 3 or len(F) == 0 or not np.issubdtype(F.dtype, np.integer):
        raise ValueError("Faces must be a nonempty (m, 3) array of integer indices")
    if F.min() < 0 or F.max() >= len(V):
        raise ValueError("Triangle vertex index is out of bounds")
    area2 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    if np.any(area2 < 1e-14):
        raise ValueError("Mesh contains zero-area or numerically degenerate triangles")
    return np.ascontiguousarray(V), np.ascontiguousarray(F, dtype=np.int64)


def same_connectivity(first, second):
    if first.shape != second.shape:
        return False

    def canonical(faces):
        rows = np.sort(faces, axis=1)
        return rows[np.lexsort(rows.T[::-1])]

    return np.array_equal(canonical(first), canonical(second))


def validate_mesh_pair(V0, F0, V1, F1):
    V0, F0 = validate_mesh(V0, F0)
    V1, F1 = validate_mesh(V1, F1)
    if V0.shape != V1.shape or not same_connectivity(F0, F1):
        raise ValueError(
            "Meshes must have matching vertex counts, connectivity, and vertex correspondence"
        )
    return V0, V1, F0
