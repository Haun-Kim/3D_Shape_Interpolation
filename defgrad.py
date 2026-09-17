"""
defgrad.py -- 1단계(변형 그래디언트) + 2단계(극분해/회전 보간).

1단계 출처: Sumner & Popovic, "Deformation Transfer for Triangle Meshes",
            SIGGRAPH 2004. 가상 4번째 정점으로 삼각형에서 3x3 아핀 행렬 추출.
2단계 출처: Alexa, Cohen-Or & Levin, "As-Rigid-As-Possible Shape Interpolation",
            SIGGRAPH 2000. 회전/신축 분리 후 각각 보간.
            3D 회전의 log/exp는 Alexa, "Linear Combination of Transformations",
            SIGGRAPH 2002 참조.

모든 함수는 면(face) 축에 대해 벡터화되어 있다. Python 레벨 루프 없음.
"""
import numpy as np
from scipy.spatial.transform import Rotation


# ==========================================================================
# 1단계 : 변형 그래디언트
# ==========================================================================

def face_frames(V, F):
    """각 삼각형의 3x3 프레임 [e1 | e2 | n] 을 만든다 (열 벡터 3개).

    Sumner & Popovic 2004:
        e1 = v2 - v1
        e2 = v3 - v1
        n  = (e1 x e2) / sqrt(|e1 x e2|)      <- sqrt 정규화가 핵심

    sqrt를 쓰는 이유: 삼각형을 s배 균일 스케일하면 |e1 x e2|가 s^2배가 되므로
    sqrt를 취해야 법선 열도 정확히 s배가 된다. 그래야 균일 스케일에 대해
    S = sI 가 나온다. sqrt를 빼면 두께 방향만 다르게 스케일되는 아티팩트 발생.

    Returns
    -------
    frames : (m, 3, 3)   frames[f, :, k] 가 k번째 열 벡터
    """
    v0 = V[F[:, 0]]
    e1 = V[F[:, 1]] - v0
    e2 = V[F[:, 2]] - v0
    n = np.cross(e1, e2)
    nrm = np.linalg.norm(n, axis=1, keepdims=True)
    if np.any(nrm < 1e-14):
        bad = int(np.sum(nrm < 1e-14))
        raise ValueError(f'퇴화 삼각형 {bad}개 (면적 0). 메쉬를 정리하세요.')
    n = n / np.sqrt(nrm)
    return np.stack([e1, e2, n], axis=2)


class DeformationGradient:
    """소스 메쉬를 기준으로 변형 그래디언트를 계산한다.

    소스 프레임의 역행렬은 t와 무관하므로 생성자에서 한 번만 계산해 캐싱한다.
    """

    def __init__(self, V_src, F):
        self.F = F
        self.frames_src = face_frames(V_src, F)
        self.inv_src = np.linalg.inv(self.frames_src)   # 배치 역행렬, (m,3,3)

    def compute(self, V_tgt):
        """S_j = V~_j @ V_j^{-1}   ->  (m, 3, 3)"""
        frames_tgt = face_frames(V_tgt, self.F)
        return frames_tgt @ self.inv_src        # 배치 matmul (einsum보다 ~5x 빠름)


def deformation_gradients(V_src, V_tgt, F):
    """일회성 계산용 래퍼."""
    return DeformationGradient(V_src, F).compute(V_tgt)


# ==========================================================================
# 2단계 : 극분해 + 회전/신축 보간
# ==========================================================================

def polar_decompose(S):
    """S = R @ Sc  로 분해. R은 회전(det=+1), Sc는 대칭.

    SVD로 S = U diag(sig) Vt 를 얻고
        R  = U Vt
        Sc = V diag(sig) Vt
    det(U Vt) = -1 인 면(뒤집힌 삼각형)은 가장 작은 특이값 쪽 부호를 반전한다.
    이 보정을 빼면 해당 삼각형만 뒤집힌 채로 보간된다.
    (부호 보정은 Sorkine & Alexa, SGP 2007 의 회전 추정과 동일한 처리)

    Returns
    -------
    R  : (m, 3, 3)  회전 행렬
    Sc : (m, 3, 3)  대칭 신축/전단 행렬
    """
    U, sig, Vt = np.linalg.svd(S)
    d = np.linalg.det(U @ Vt)
    flip = d < 0
    if np.any(flip):
        U = U.copy(); sig = sig.copy()
        U[flip, :, -1] *= -1.0      # numpy svd는 특이값 내림차순 -> 마지막이 최소
        sig[flip, -1] *= -1.0
    R = U @ Vt
    # Sc = V diag(sig) V^T,  V = Vt^T. 열 스케일링으로 diag 곱을 피한다.
    Sc = (np.transpose(Vt, (0, 2, 1)) * sig[:, None, :]) @ Vt
    return R, Sc


def prepare_interpolation(V_src, V_tgt, F):
    """t가 바뀌어도 안 변하는 것들을 미리 계산한다.

    Returns
    -------
    rotvec : (m, 3)     log(R). 축*각도 표현. 크기는 [0, pi]의 주분기.
    Sc     : (m, 3, 3)  대칭 성분
    """
    S = deformation_gradients(V_src, V_tgt, F)
    R, Sc = polar_decompose(S)
    rotvec = Rotation.from_matrix(R).as_rotvec()
    return rotvec, Sc


def interpolate_affine(rotvec, Sc, t):
    """A(t) = exp(t * log R) @ ((1-t) I + t Sc)

    Alexa et al. 2000 식. 회전은 지수 사상으로, 신축은 선형으로 보간.
    t=0 -> I, t=1 -> R @ Sc = S 가 되어야 한다.
    """
    Rt = Rotation.from_rotvec(t * rotvec).as_matrix()
    m = Sc.shape[0]
    eye = np.broadcast_to(np.eye(3), (m, 3, 3))
    Sct = (1.0 - t) * eye + t * Sc
    return Rt @ Sct


# ==========================================================================
# 진단용 유틸
# ==========================================================================

def rotation_angles(rotvec):
    """면별 회전 각도(라디안). 큰 각도가 많으면 4단계(분기 일관성)가 필요."""
    return np.linalg.norm(rotvec, axis=1)


def face_areas(V, F):
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def stretch_report(Sc):
    """신축 성분의 고유값 통계. 1에서 멀수록 큰 변형."""
    ev = np.linalg.eigvalsh(Sc)
    return {
        'min': float(ev.min()), 'max': float(ev.max()),
        'mean': float(ev.mean()),
        'inverted_faces': int(np.sum(ev.min(axis=1) < 0)),
    }