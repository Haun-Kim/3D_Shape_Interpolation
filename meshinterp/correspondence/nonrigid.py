import time

import igl
import numpy as np
import scipy.sparse as sp

from ..interpolation.poisson import PoissonReconstructor


def _c(V, F=None):
    V = np.ascontiguousarray(V, dtype=np.float64)
    if F is None:
        return V
    return V, np.ascontiguousarray(F, dtype=np.int32)


def closest_points(P, V_tgt, F_tgt, normals_src=None, normal_thresh=0.0, max_dist=None):
    V_tgt, F_tgt = _c(V_tgt, F_tgt)
    sqrD, triangle_indices, C = igl.point_mesh_squared_distance(_c(P), V_tgt, F_tgt)
    valid = np.ones(len(P), dtype=bool)

    if normals_src is not None:
        n_tgt = igl.per_face_normals(V_tgt, F_tgt, np.array([0.0, 0.0, 1.0]))[triangle_indices]
        valid &= np.sum(normals_src * n_tgt, axis=1) > normal_thresh
    if max_dist is not None:
        valid &= sqrD < max_dist**2
    return C, valid


def rigid_align(V_src, V_tgt, src_idx=None, tgt_pts=None):
    V_src = _c(V_src)
    V_tgt = _c(V_tgt)

    if src_idx is None or tgt_pts is None:
        ca, cb = V_src.mean(0), V_tgt.mean(0)
        da = np.linalg.norm(np.ptp(V_src, axis=0))
        db = np.linalg.norm(np.ptp(V_tgt, axis=0))
        return (V_src - ca) * (db / max(da, 1e-12)) + cb

    A = V_src[np.asarray(src_idx, dtype=np.int64)]
    B = _c(tgt_pts)
    if len(A) != len(B):
        raise ValueError(f"Marker counts differ: {len(A)} vs {len(B)}")
    if len(A) < 3:
        raise ValueError(f"Similarity alignment needs at least 3 marker pairs; got {len(A)}")

    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    U, S, Vt = np.linalg.svd(A0.T @ B0)
    d = float(np.sign(np.linalg.det(U @ Vt)))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt

    scale = (S[0] + S[1] + d * S[2]) / max((A0**2).sum(), 1e-12)
    return (V_src - ca) @ R * scale + cb


class NonRigidRegistration:
    def __init__(self, V_src, F_src, V_tgt, F_tgt, markers=None):
        self.V_src, self.F_src = _c(V_src, F_src)
        self.V_tgt, self.F_tgt = _c(V_tgt, F_tgt)
        self.markers = (
            np.asarray(markers, dtype=np.int64).reshape(-1, 2)
            if markers is not None and len(markers)
            else np.zeros((0, 2), np.int64)
        )

        self.L = igl.cotmatrix(self.V_src, self.F_src).tocsc()
        self.scale = igl.bounding_box_diagonal(self.V_tgt)
        self._build_edges()

    def _build_edges(self):
        L = self.L.tocoo()
        m = L.row < L.col
        self.ei, self.ej = L.row[m], L.col[m]
        self.w = L.data[m]
        self.n = self.V_src.shape[0]

    def _local_rotations(self, X):
        d0 = self.V_src[self.ei] - self.V_src[self.ej]
        d1 = X[self.ei] - X[self.ej]
        outer = self.w[:, None, None] * d0[:, :, None] * d1[:, None, :]
        S = np.zeros((self.n, 3, 3))
        np.add.at(S, self.ei, outer)
        np.add.at(S, self.ej, outer)
        U, sig, Vt = np.linalg.svd(S)
        R = np.einsum("nij,njk->nik", Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
        neg = np.linalg.det(R) < 0
        if np.any(neg):
            Um = U.copy()
            Um[neg, :, -1] *= -1
            R[neg] = np.einsum(
                "nij,njk->nik", Vt[neg].transpose(0, 2, 1), Um[neg].transpose(0, 2, 1)
            )
        return R

    def _arap_rhs(self, R):
        d0 = self.V_src[self.ei] - self.V_src[self.ej]
        Rij = 0.5 * (R[self.ei] + R[self.ej])
        b = self.w[:, None] * np.einsum("eij,ej->ei", Rij, d0)
        rhs = np.zeros((self.n, 3))
        np.add.at(rhs, self.ei, b)
        np.add.at(rhs, self.ej, -b)
        return rhs

    def fit(
        self,
        weights=(0.0, 1.0, 10.0, 100.0, 1000.0),
        iters_per_stage=5,
        w_marker=1e4,
        normal_thresh=0.0,
        max_dist_factor=0.3,
        init=None,
        verbose=True,
    ):
        t0 = time.perf_counter()

        if init is not None:
            X = _c(init).copy()
        elif len(self.markers):
            X = rigid_align(
                self.V_src, self.V_tgt, self.markers[:, 0], self.V_tgt[self.markers[:, 1]]
            )
        else:
            X = rigid_align(self.V_src, self.V_tgt)

        Lneg = (-self.L).tocsc()
        max_dist = max_dist_factor * self.scale
        eps = 1e-8 * abs(Lneg.diagonal()).mean()
        n_fac = 0
        backend = None

        for w_c in weights:
            for _ in range(iters_per_stage):
                R = self._local_rotations(X)
                if w_c > 0:
                    nrm = igl.per_vertex_normals(_c(X), self.F_src)
                    C, valid = closest_points(
                        X, self.V_tgt, self.F_tgt, nrm, normal_thresh, max_dist
                    )
                else:
                    C = X
                    valid = np.zeros(self.n, dtype=bool)

                diag = np.where(valid, w_c, 0.0) + eps
                if len(self.markers):
                    diag[self.markers[:, 0]] += w_marker
                K = (Lneg + sp.diags(diag)).tocsc()
                backend, solve = PoissonReconstructor._factorize(K)
                n_fac += 1

                rhs = self._arap_rhs(R)
                rhs[valid] += w_c * C[valid]
                if len(self.markers):
                    rhs[self.markers[:, 0]] += w_marker * self.V_tgt[self.markers[:, 1]]
                X = solve(rhs)

            if verbose:
                err = self.surface_error(X)
                print(
                    f"    w_c={w_c:>7.1f}  matched {valid.mean() * 100:5.1f}%  "
                    f"mean surface error {err['rel_mean'] * 100:5.3f}% "
                    f"max {err['max'] / self.scale * 100:5.2f}%"
                )

        self.fit_time = time.perf_counter() - t0
        self.backend = backend
        self.n_factorizations = n_fac
        return X

    def surface_error(self, X):
        sqrD, _, _ = igl.point_mesh_squared_distance(_c(X), self.V_tgt, self.F_tgt)
        d = np.sqrt(np.maximum(sqrD, 0))
        return {
            "mean": float(d.mean()),
            "max": float(d.max()),
            "rel_mean": float(d.mean() / self.scale),
        }


def register(V_src, F_src, V_tgt, F_tgt, markers=None, **kw):
    reg = NonRigidRegistration(V_src, F_src, V_tgt, F_tgt, markers)
    return reg.fit(**kw), F_src, reg


def remesh(V, F, ratio=0.5, jitter=0.0, seed=0):
    V, F = _c(V, F)
    n_target = max(4, int(len(F) * ratio))
    VD, FD, _, _ = igl.decimate(V, F, n_target)
    if jitter > 0:
        rng = np.random.default_rng(seed)
        VD = VD + rng.normal(scale=jitter * igl.avg_edge_length(V, F), size=VD.shape)
    return _c(VD), np.ascontiguousarray(FD, dtype=np.int32)


def farthest_point_indices(V, k=16, start=0):
    V = _c(V)
    idx = [int(start)]
    d = np.linalg.norm(V - V[idx[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(V - V[i], axis=1))
    return np.asarray(idx, dtype=np.int64)


def sample_markers(V, k=16):
    idx = farthest_point_indices(V, k)
    return np.stack([idx, idx], axis=1)
