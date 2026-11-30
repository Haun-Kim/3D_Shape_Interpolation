import time

import numpy as np
import scipy.sparse.linalg as spl

from .operators import _pack_rhs_blocks, gradient_operator


class PoissonReconstructor:
    def __init__(self, V_src, F, pin=0, *, fixed_vertices=None):
        self.F = np.ascontiguousarray(F, dtype=np.int32)
        self.n = len(V_src)
        self.m = len(F)
        if fixed_vertices is None:
            if not isinstance(pin, (int, np.integer)) or not 0 <= pin < self.n:
                raise ValueError("Pinned vertex index is out of bounds")
            fixed_vertices = np.array([pin])
        self.fixed = np.asarray(fixed_vertices)
        if (
            self.fixed.ndim != 1
            or not np.issubdtype(self.fixed.dtype, np.integer)
            or len(self.fixed) == 0
            or np.any(self.fixed < 0)
            or np.any(self.fixed >= self.n)
            or len(np.unique(self.fixed)) != len(self.fixed)
        ):
            raise ValueError("Fixed vertices must be unique, valid integer indices")
        self.fixed = self.fixed.astype(np.int64, copy=True)
        self.pin = int(self.fixed[0])

        G, D, self.area = gradient_operator(V_src, self.F)
        self.GtD = (G.T @ D).tocsr()
        K = (self.GtD @ G).tocsc()

        self.free = np.setdiff1d(np.arange(self.n), self.fixed)
        Kff = K[self.free][:, self.free].tocsc()
        self.Kfc = K[self.free][:, self.fixed].tocsr()

        t0 = time.perf_counter()
        self.backend, self._solve = self._factorize(Kff) if len(self.free) else ("fixed", None)
        self._t_factor = time.perf_counter() - t0

    @staticmethod
    def _factorize(Kff):
        Kff = Kff.tocsc()
        try:
            import sksparse.cholmod as cholmod
        except ImportError:
            return "scipy(splu)", spl.splu(Kff).solve

        if hasattr(cholmod, "cho_factor"):
            return "cholmod(cho_factor)", cholmod.cho_factor(Kff).solve
        return "cholmod(cholesky)", cholmod.cholesky(Kff)

    @property
    def factorization_time(self):
        return self._t_factor

    def solve(self, A, centroid=None, *, fixed_positions=None):
        if fixed_positions is not None and centroid is not None:
            raise ValueError("Fixed positions cannot be combined with centroid translation")
        rhs = self.GtD @ _pack_rhs_blocks(A)  # (n, 3)
        X = np.zeros((self.n, 3))
        if fixed_positions is not None:
            positions = np.asarray(fixed_positions, dtype=np.float64)
            if positions.shape != (len(self.fixed), 3) or not np.isfinite(positions).all():
                raise ValueError(
                    "Fixed positions must be a finite (number of fixed vertices, 3) array"
                )
            X[self.fixed] = positions
        if len(self.free):
            X[self.free] = self._solve(rhs[self.free] - self.Kfc @ X[self.fixed])

        if centroid is not None:
            X += np.asarray(centroid) - X.mean(axis=0)
        return X
