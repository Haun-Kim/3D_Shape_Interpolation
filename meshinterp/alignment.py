"""Rigid alignment of a target mesh onto a source mesh with the same vertex order.

Interpolation assumes that the two meshes share their overall orientation. When the
whole body is turned by close to 180 degrees, neighbouring triangles may pick opposite
rotation directions and the in-between frames tear. Aligning the target first removes
that global turn while keeping the target's shape.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RigidAlignment:
    """Rotation and translation that move the target vertices onto the source vertices."""

    rotation: np.ndarray
    translation: np.ndarray

    @property
    def angle_degrees(self) -> float:
        R = self.rotation
        # atan2 stays accurate near 0 and 180 degrees, unlike arccos of the trace alone.
        twice_sine = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return float(np.degrees(np.arctan2(twice_sine, np.trace(R) - 1.0)))

    def apply(self, points) -> np.ndarray:
        return np.asarray(points, dtype=np.float64) @ self.rotation.T + self.translation


def rigid_alignment(source, target) -> RigidAlignment:
    """Least-squares rotation and translation from target to source (Kabsch method).

    Both arrays list corresponding vertices in the same order. The rotation is proper
    (determinant +1), so the target is never mirrored and keeps its shape.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or source.shape != target.shape or len(source) < 3:
        raise ValueError("Alignment needs two (n, 3) vertex arrays in the same vertex order")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Alignment needs finite vertex coordinates")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (target - target_center).T @ (source - source_center)
    U, _, Vt = np.linalg.svd(covariance)
    reflection = np.sign(np.linalg.det(Vt.T @ U.T))
    rotation = Vt.T @ np.diag([1.0, 1.0, reflection]) @ U.T
    translation = source_center - rotation @ target_center
    return RigidAlignment(rotation, translation)


def align_target(source, target) -> tuple[np.ndarray, RigidAlignment]:
    """Return the target moved onto the source, and the rigid motion that was used."""
    alignment = rigid_alignment(source, target)
    return alignment.apply(target), alignment
