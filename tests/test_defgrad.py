import numpy as np
from scipy.spatial.transform import Rotation

from meshinterp.datasets import make_icosphere, twist
from meshinterp.interpolation.gradients import (
    deformation_gradients,
    face_frames,
    interpolate_affine,
    polar_decompose,
    prepare_interpolation,
    rotation_angles,
)

TOL = 1e-10


def _mesh():
    return make_icosphere(subdiv=3)


def _err(A, B):
    return float(np.abs(A - B).max())


def test_rigid_gives_exact_rotation():
    V, F = _mesh()
    R_true = Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
    V2 = V @ R_true.T + np.array([5.0, -2.0, 0.5])

    S = deformation_gradients(V, V2, F)
    err = _err(S, np.broadcast_to(R_true, S.shape))
    assert err < TOL, f"Rigid transform mismatch: max error {err:.3e}"


def test_uniform_scale():
    V, F = _mesh()
    s = 1.7
    S = deformation_gradients(V, s * V, F)
    err = _err(S, np.broadcast_to(s * np.eye(3), S.shape))
    assert err < TOL, f"Uniform scale mismatch: max error {err:.3e}"


def test_similarity():
    V, F = _mesh()
    s = 0.6
    R_true = Rotation.from_rotvec([1.0, 0.2, -0.4]).as_matrix()
    M = s * R_true
    S = deformation_gradients(V, V @ M.T, F)
    err = _err(S, np.broadcast_to(M, S.shape))
    assert err < TOL, f"Similarity transform mismatch: max error {err:.3e}"


def test_general_affine_tangent_only():
    V, F = _mesh()
    A = np.array([[1.4, 0.3, 0.0], [0.0, 0.8, 0.2], [0.1, 0.0, 1.1]])
    V2 = V @ A.T
    S = deformation_gradients(V, V2, F)

    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    for e in (e1, e2):
        lhs = np.einsum("fij,fj->fi", S, e)  # S @ e
        rhs = e @ A.T  # A @ e
        assert _err(lhs, rhs) < 1e-10, "Tangential components do not match"

    full = _err(S, np.broadcast_to(A, S.shape))
    assert full > 1e-3, "General affine fixture unexpectedly matches the full transform"


def test_polar_reconstructs():
    V, F = _mesh()
    V2 = twist(V, angle_per_unit=1.5)
    S = deformation_gradients(V, V2, F)
    R, Sc = polar_decompose(S)

    assert _err(np.einsum("fij,fjk->fik", R, Sc), S) < TOL, "R@Sc != S"
    eye = np.broadcast_to(np.eye(3), R.shape)
    assert _err(np.einsum("fji,fjk->fik", R, R), eye) < TOL, "R is not orthogonal"
    det = np.linalg.det(R)
    assert np.all(det > 0.999), f"Minimum det(R): {det.min():.6f}"
    assert _err(Sc, np.transpose(Sc, (0, 2, 1))) < TOL, "Sc is not symmetric"


def test_frame_determinant_always_positive():
    V, F = _mesh()
    V2 = V.copy()
    V2[:, 0] *= -1.0

    assert np.all(np.linalg.det(face_frames(V, F)) > 0)
    assert np.all(np.linalg.det(face_frames(V2, F)) > 0)

    S = deformation_gradients(V, V2, F)
    det = np.linalg.det(S)
    assert np.all(det > 0), f"Unexpected nonpositive det(S): {det.min():.4f}"

    R, Sc = polar_decompose(S)
    assert _err(np.einsum("fij,fjk->fik", R, Sc), S) < TOL
    assert np.all(np.linalg.det(R) > 0.999)


def test_polar_det_fix_contract():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(200, 3, 3))
    S[:100] *= -1.0
    neg = np.linalg.det(S) < 0
    assert neg.sum() > 20, "Fixture needs more negative-determinant cases"

    R, Sc = polar_decompose(S)
    assert _err(np.einsum("fij,fjk->fik", R, Sc), S) < 1e-9, "R@Sc != S"
    det = np.linalg.det(R)
    assert np.all(det > 0.999), f"Determinant correction failed: minimum det(R) {det.min():.4f}"

    assert np.min(np.linalg.eigvalsh(Sc[neg])) < 0, "Reflection was not transferred to Sc"


def test_endpoints():
    V, F = _mesh()
    V2 = twist(V, angle_per_unit=1.2)
    S = deformation_gradients(V, V2, F)
    rotvec, Sc = prepare_interpolation(V, V2, F)

    A0 = interpolate_affine(rotvec, Sc, 0.0)
    A1 = interpolate_affine(rotvec, Sc, 1.0)

    e0 = _err(A0, np.broadcast_to(np.eye(3), A0.shape))
    e1 = _err(A1, S)
    assert e0 < TOL, f"Expected identity at t=0: {e0:.3e}"
    assert e1 < TOL, f"Expected the target transform at t=1: {e1:.3e}"


def test_half_rotation():
    V, F = _mesh()
    R90 = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    rotvec, Sc = prepare_interpolation(V, V @ R90.T, F)

    A = interpolate_affine(rotvec, Sc, 0.5)
    ang = np.linalg.norm(Rotation.from_matrix(A).as_rotvec(), axis=1)
    err = float(np.abs(ang - np.pi / 4).max())
    assert err < 1e-9, f"Expected 45-degree midpoint rotation: maximum error {err:.3e} rad"


def test_rigid_interpolation_preserves_stretch():
    V, F = _mesh()
    R90 = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    rotvec, Sc = prepare_interpolation(V, V @ R90.T, F)
    A = interpolate_affine(rotvec, Sc, 0.5)
    sv = np.linalg.svd(A, compute_uv=False)
    assert np.allclose(sv, 1.0, atol=1e-9, rtol=0), "Rigid interpolation changed stretch"


def test_branch_problem_is_visible():
    V, F = _mesh()
    rotvec, _ = prepare_interpolation(V, twist(V, angle_per_unit=0.5), F)
    small = rotation_angles(rotvec).max()
    rotvec, _ = prepare_interpolation(V, twist(V, angle_per_unit=4.0), F)
    large = rotation_angles(rotvec).max()
    assert 0 <= small < large <= np.pi + 1e-12
