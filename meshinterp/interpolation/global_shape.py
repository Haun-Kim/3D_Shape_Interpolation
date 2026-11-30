import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..validation import validate_mesh
from .gradients import interpolate_affine, prepare_interpolation
from .poisson import PoissonReconstructor


class ShapeInterpolator:
    def __init__(self, V0, V1, F, pin=0):
        self._prepare_meshes(V0, V1, F)
        self.recon = PoissonReconstructor(self.V0, self.F, pin=pin)

    def _prepare_meshes(self, V0, V1, F):
        V0, F = validate_mesh(V0, F)
        V1, _ = validate_mesh(V1, F)
        if V0.shape != V1.shape:
            raise ValueError("Meshes must have matching vertex counts and correspondence")
        edges = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
        graph = sp.coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(V0), len(V0))
        ).tocsr()
        if connected_components(graph, directed=False, return_labels=False) != 1:
            raise ValueError(
                "Mesh must be connected, without detached components or isolated vertices"
            )
        self.V0, self.V1, self.F = V0, V1, F

        self.rotvec, self.Sc = prepare_interpolation(V0, V1, F)

        self.c0, self.c1 = V0.mean(axis=0), V1.mean(axis=0)

    def __call__(self, t):
        if not np.isscalar(t) or not np.isfinite(t) or not 0 <= t <= 1:
            raise ValueError("Interpolation time t must be a finite scalar between 0 and 1")
        A = interpolate_affine(self.rotvec, self.Sc, t)
        c = (1.0 - t) * self.c0 + t * self.c1
        return self.recon.solve(A, centroid=c)

    def sequence(self, n_frames=11):
        if not isinstance(n_frames, (int, np.integer)) or n_frames < 2:
            raise ValueError("Frame count must be an integer of at least 2")
        return [self(t) for t in np.linspace(0.0, 1.0, n_frames)]
