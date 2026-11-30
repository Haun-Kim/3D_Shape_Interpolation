import numpy as np

from .interpolation.operators import gradient_operator, jacobians


def singular_values(V_src, F, X):
    return np.linalg.svd(jacobians(V_src, F, X), compute_uv=False)


def arap_energy(V_src, F, X, area=None):
    sv = singular_values(V_src, F, X)[:, :2]
    if area is None:
        _, _, area = gradient_operator(V_src, F)
    return float(np.sum(area[:, None] * (sv - 1.0) ** 2))


def conformal_distortion(V_src, F, X):
    sv = singular_values(V_src, F, X)[:, :2]
    return sv[:, 0] / np.maximum(sv[:, 1], 1e-12)


def edge_length_error(V_ref, X, F):
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    lr = np.linalg.norm(V_ref[E[:, 0]] - V_ref[E[:, 1]], axis=1)
    lx = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    return np.abs(lx - lr) / np.maximum(lr, 1e-12)


def surface_area(F, X):
    e1 = X[F[:, 1]] - X[F[:, 0]]
    e2 = X[F[:, 2]] - X[F[:, 0]]
    return float(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1).sum())


def area_ratio(F, X, V_ref):
    return surface_area(F, X) / surface_area(F, V_ref)


def flipped_faces(V_src, F, X):

    def normals(V):
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)

    return int(np.sum(np.sum(normals(V_src) * normals(X), axis=1) < 0))
