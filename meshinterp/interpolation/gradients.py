import numpy as np
from scipy.spatial.transform import Rotation


def face_frames(V, F):
    v0 = V[F[:, 0]]  # (nf, 3)
    e1 = V[F[:, 1]] - v0  # (nf, 3)
    e2 = V[F[:, 2]] - v0  # (nf, 3)
    n = np.cross(e1, e2)  # (nf, 3)
    nrm = np.linalg.norm(n, axis=1, keepdims=True)  # (nf, 1)
    if np.any(nrm < 1e-14):
        bad = int(np.sum(nrm < 1e-14))
        raise ValueError(f"Mesh contains {bad} degenerate triangles")
    # Square-root normalization preserves uniform scaling in the normal column.
    n = n / np.sqrt(nrm)
    return np.stack([e1, e2, n], axis=2)  # (nf, 3, 3) : nf, 3 coordinates, 3 basis vectors


class DeformationGradient:
    def __init__(self, V_src, F):
        self.F = F
        self.frames_src = face_frames(V_src, F)  # (nf, 3, 3)
        # frame_src is full rank, so we can invert it.
        self.inv_src = np.linalg.inv(self.frames_src)  # (nf, 3, 3) (inv only last two axes)

    def compute(self, V_tgt):
        frames_tgt = face_frames(V_tgt, self.F)
        return frames_tgt @ self.inv_src


def deformation_gradients(V_src, V_tgt, F):
    # It is eqaul to Jacobian of the mapping from source to target.
    return DeformationGradient(V_src, F).compute(V_tgt)


def polar_decompose(S):
    U, sig, Vt = np.linalg.svd(S)  # (nf, 3, 3) -> (nf, 3, 3), (nf, 3), (nf, 3, 3)
    d = np.linalg.det(U @ Vt)
    flip = d < 0
    if np.any(flip):
        U = U.copy()
        sig = sig.copy()
        U[flip, :, -1] *= -1.0  # Flip the last column of U for flipped faces
        sig[flip, -1] *= -1.0
    R = U @ Vt

    Sc = (np.transpose(Vt, (0, 2, 1)) * sig[:, None, :]) @ Vt
    return R, Sc


def prepare_interpolation(V_src, V_tgt, F):
    S = deformation_gradients(V_src, V_tgt, F)
    R, Sc = polar_decompose(S)
    # (nf, 3), rotvec = angle * axis (axis is unit vector)
    rotvec = Rotation.from_matrix(R).as_rotvec()
    return rotvec, Sc


def interpolate_affine(rotvec, Sc, t):
    m = Sc.shape[0]
    times = np.broadcast_to(t, (m,))
    Rt = Rotation.from_rotvec(times[:, None] * rotvec).as_matrix()
    eye = np.broadcast_to(np.eye(3), (m, 3, 3))
    alpha = times[:, None, None]
    Sct = (1.0 - alpha) * eye + alpha * Sc
    return Rt @ Sct


def rotation_angles(rotvec):
    return np.linalg.norm(rotvec, axis=1)


def face_areas(V, F):
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def stretch_report(Sc):
    ev = np.linalg.eigvalsh(Sc)
    return {
        "min": float(ev.min()),
        "max": float(ev.max()),
        "mean": float(ev.mean()),
        "inverted_faces": int(np.sum(ev.min(axis=1) < 0)),
    }
