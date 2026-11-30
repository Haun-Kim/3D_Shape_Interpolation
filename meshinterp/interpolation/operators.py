import numpy as np
import scipy.sparse as sp


def hat_gradients(V, F):
    """Per-triangle gradients of the piecewise-linear hat functions.

    Returns ``(grads, double_area)`` where ``grads[f, i]`` is the constant gradient of
    the hat function of corner ``i`` of triangle ``f`` (shape ``(m, 3, 3)``) and
    ``double_area`` is twice the triangle area (shape ``(m,)``).
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    P = V[F]  # (m, corner, coord)
    normal = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    double_area = np.linalg.norm(normal, axis=1)
    if not np.all(double_area > 0.0):
        raise ValueError("Gradient is undefined on zero-area triangles")
    unit_normal = normal / double_area[:, None]
    # Edge opposite corner i, oriented counterclockwise from corner i+1 to corner i+2.
    opposite = np.roll(P, -2, axis=1) - np.roll(P, -1, axis=1)
    grads = np.cross(unit_normal[:, None, :], opposite) / double_area[:, None, None]
    return grads, double_area


def gradient_operator(V, F):
    """Sparse gradient ``G`` (3m x n), area mass ``D`` (3m x 3m) and triangle areas.

    Rows are stacked by coordinate (all x components, then y, then z), the layout used
    by libigl's ``igl::grad``, so ``(G @ X).reshape(3, m, 3)`` gives per-triangle
    Jacobians. ``G.T @ D @ G`` equals the negative cotangent Laplacian.
    """
    F = np.asarray(F, dtype=np.int64)
    m, n = len(F), len(V)
    grads, double_area = hat_gradients(V, F)
    rows = np.arange(3)[:, None, None] * m + np.arange(m)[None, :, None]
    rows = np.broadcast_to(rows, (3, m, 3))
    cols = np.broadcast_to(F[None, :, :], (3, m, 3))
    vals = np.transpose(grads, (2, 0, 1))  # (coord, face, corner)
    G = sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * m, n))
    area = double_area / 2.0
    D = sp.diags(np.tile(area, 3))
    return G, D, area


def jacobians(V_src, F, X):
    G, _, _ = gradient_operator(V_src, F)
    GX = (G @ X).reshape(3, len(F), 3)
    return np.transpose(GX, (1, 2, 0))


def _pack_rhs_blocks(A):
    m = A.shape[0]
    return np.transpose(A, (2, 0, 1)).reshape(3 * m, 3)
