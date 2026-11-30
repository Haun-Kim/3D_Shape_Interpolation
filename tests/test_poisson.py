import time

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation

from meshinterp.datasets import bend, make_cylinder, make_icosphere, twist
from meshinterp.interpolation import ShapeInterpolator
from meshinterp.interpolation.operators import gradient_operator, jacobians
from meshinterp.metrics import (
    area_ratio,
    edge_length_error,
    flipped_faces,
    singular_values,
)

TOL = 1e-8


def _mesh():
    return make_icosphere(subdiv=3)


def _align(X, ref):
    return X - X.mean(0) + ref.mean(0)


def test_grad_convention():
    V, F = _mesh()
    J = jacobians(V, F, V)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    e1 = V[F[:, 1]] - V[F[:, 0]]
    assert np.abs(np.einsum("fij,fj->fi", J, e1) - e1).max() < 1e-10, (
        "Tangent vectors were not preserved"
    )

    assert np.abs(np.einsum("fij,fj->fi", J, n)).max() < 1e-10, "Normals are not in the nullspace"

    sv = np.linalg.svd(J, compute_uv=False)
    assert sv[:, 2].max() < 1e-10, f"Expected rank 2 (sigma3={sv[:, 2].max():.2e})"


def _cotmatrix(V, F):
    """Cotangent Laplacian with libigl's sign convention (negative semidefinite)."""
    rows, cols, vals = [], [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        a = V[F[:, j]] - V[F[:, i]]
        b = V[F[:, k]] - V[F[:, i]]
        cot = np.einsum("fd,fd->f", a, b) / np.linalg.norm(np.cross(a, b), axis=1)
        rows += [F[:, j], F[:, k], F[:, j], F[:, k]]
        cols += [F[:, k], F[:, j], F[:, j], F[:, k]]
        vals += [cot / 2, cot / 2, -cot / 2, -cot / 2]
    n = len(V)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)
    )


def test_identity_matrix():
    V, F = _mesh()
    G, D, _ = gradient_operator(V, F)
    err = abs(((G.T @ D @ G).tocsc() + _cotmatrix(V, F)).toarray()).max()
    assert err < 1e-9, f"Matrix identity failed: {err:.2e}"


def test_master_t1_recovers_target():
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.2)
    interp = ShapeInterpolator(V0, V1, F)
    X = interp(1.0)
    err = np.abs(_align(X, V1) - V1).max()
    scale = np.ptp(V1, axis=0).max()
    assert err / scale < TOL, f"Reconstruction error at t=1: {err:.3e} (relative {err / scale:.3e})"


def test_master_t0_recovers_source():
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.2)
    X = ShapeInterpolator(V0, V1, F)(0.0)
    err = np.abs(_align(X, V0) - V0).max()
    assert err / np.ptp(V0, axis=0).max() < TOL, f"Reconstruction error at t=0: {err:.3e}"


def test_rigid_motion_stays_rigid():
    V0, F = _mesh()
    R = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    V1 = V0 @ R.T + np.array([2.0, 0, 0])
    interp = ShapeInterpolator(V0, V1, F)
    worst = max(edge_length_error(V0, interp(t), F).max() for t in np.linspace(0, 1, 11))
    assert worst < 1e-6, f"Rigid interpolation changed edge lengths: {worst:.3e}"


def test_uniform_scale_midpoint():
    V0, F = _mesh()
    X = ShapeInterpolator(V0, 2.0 * V0, F)(0.5)
    err = np.abs(_align(X, 1.5 * V0) - 1.5 * V0).max()
    assert err / 1.5 < 1e-8, f"Expected 1.5V at the midpoint: {err:.3e}"


def test_pin_independence():
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.0)
    Xa = ShapeInterpolator(V0, V1, F, pin=0)(0.4)
    Xb = ShapeInterpolator(V0, V1, F, pin=317)(0.4)
    err = np.abs(_align(Xa, Xb) - Xb).max()
    assert err / np.ptp(V0, axis=0).max() < 1e-8, f"Reconstruction depends on pin: {err:.3e}"


def test_symmetry():
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.0)
    fwd = ShapeInterpolator(V0, V1, F)
    bwd = ShapeInterpolator(V1, V0, F)
    worst = 0.0
    for t in (0.25, 0.5, 0.75):
        a, b = fwd(t), bwd(1.0 - t)
        worst = max(worst, np.abs(_align(a, b) - b).max())
    assert np.isfinite(worst) and worst / np.ptp(V0, axis=0).max() < 0.1


def test_bend_no_shrinkage():
    V0, F = make_cylinder()
    V1 = bend(V0, curvature=1.5)
    interp = ShapeInterpolator(V0, V1, F)
    worst = min(area_ratio(F, interp(t), V0) for t in np.linspace(0.1, 0.9, 9))
    assert worst > 0.99, f"Synthetic bend lost {1 - worst:.1%} of surface area"
    flips = max(flipped_faces(V0, F, interp(t)) for t in np.linspace(0, 1, 11))
    assert flips == 0, f"Found {flips} flipped faces"


def test_bend_keeps_nondegenerate_faces():
    V0, F = make_cylinder()
    interp = ShapeInterpolator(V0, bend(V0, curvature=1.5), F)
    minimum = np.inf
    for t in np.linspace(0.05, 0.95, 19):
        values = singular_values(V0, F, interp(t))[:, :2]
        assert np.isfinite(values).all()
        assert (values > 1e-8).all(), f"Degenerate faces at t={t:.2f}"
        minimum = min(minimum, float(values.min()))


def test_prefactorization_speed():
    V0, F = make_icosphere(5)
    V1 = twist(V0, angle_per_unit=1.0)

    t0 = time.perf_counter()
    interp = ShapeInterpolator(V0, V1, F)
    t_setup = time.perf_counter() - t0

    interp(0.5)
    ts = []
    for t in np.linspace(0.05, 0.95, 20):
        a = time.perf_counter()
        interp(t)
        ts.append(time.perf_counter() - a)
    t_frame = float(np.median(ts))

    total_100 = t_setup + 100 * t_frame
    assert total_100 < 2.0, f"100 frames took {total_100:.2f}s, exceeding the target"
