import numpy as np

from .global_shape import ShapeInterpolator
from .gradients import interpolate_affine
from .poisson import PoissonReconstructor


class LocalShapeInterpolator(ShapeInterpolator):
    def __init__(self, V0, V1, F, weights, handle_vertices=None, handle_targets=None):
        self._prepare_meshes(V0, V1, F)
        self.weights = np.array(weights, dtype=np.float64, copy=True)
        if (
            self.weights.shape != (len(self.V0),)
            or not np.isfinite(self.weights).all()
            or np.any(self.weights < 0)
            or np.any(self.weights > 1)
        ):
            raise ValueError("Region weights must contain one finite value in [0, 1] per vertex")
        self.fixed_vertices = np.flatnonzero(self.weights == 0)
        self.active_vertices = np.flatnonzero(self.weights > 0)
        if not len(self.fixed_vertices) or not len(self.active_vertices):
            raise ValueError(
                "A local region needs both zero-weight fixed vertices and positive-weight active vertices"
            )
        self.handle_vertices = (
            np.empty(0, dtype=np.int64) if handle_vertices is None else np.asarray(handle_vertices)
        )
        if (
            self.handle_vertices.ndim != 1
            or not np.issubdtype(self.handle_vertices.dtype, np.integer)
            or np.any(self.handle_vertices < 0)
            or np.any(self.handle_vertices >= len(self.V0))
            or len(np.unique(self.handle_vertices)) != len(self.handle_vertices)
        ):
            raise ValueError("Handles must be unique, valid integer vertex indices")
        self.handle_vertices = self.handle_vertices.astype(np.int64, copy=True)
        if np.any(self.weights[self.handle_vertices] == 0):
            raise ValueError("Handles must lie inside the active region")
        self.handle_targets = np.array(
            self.V1[self.handle_vertices] if handle_targets is None else handle_targets,
            dtype=np.float64,
            copy=True,
        )
        if (
            self.handle_targets.shape != (len(self.handle_vertices), 3)
            or not np.isfinite(self.handle_targets).all()
        ):
            raise ValueError("Handle targets must be a finite (number of handles, 3) array")
        self.face_weights = self.weights[self.F].mean(axis=1)
        constraints = np.concatenate([self.fixed_vertices, self.handle_vertices])
        self.recon = PoissonReconstructor(self.V0, self.F, fixed_vertices=constraints)

    def __call__(self, t):
        if not np.isscalar(t) or not np.isfinite(t) or not 0 <= t <= 1:
            raise ValueError("Interpolation time t must be a finite scalar between 0 and 1")
        transforms = interpolate_affine(self.rotvec, self.Sc, t * self.face_weights)
        positions = np.concatenate(
            [
                self.V0[self.fixed_vertices],
                (1 - t) * self.V0[self.handle_vertices] + t * self.handle_targets,
            ]
        )
        return self.recon.solve(transforms, fixed_positions=positions)
