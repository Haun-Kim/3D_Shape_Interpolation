"""
test_defgrad.py -- 1/2단계 검증 게이트.

이 테스트들이 통과하기 전에 3단계로 넘어가면 안 된다.
버그가 3단계에서야 증상으로 나타나는데, 그때는 원인 추적이 훨씬 어렵다.

실행: python3 -m shapeinterp.test_defgrad   (또는 pytest)
"""
import numpy as np
from scipy.spatial.transform import Rotation

from mesh_io import make_icosphere, twist
from defgrad import (
    face_frames, deformation_gradients, polar_decompose,
    prepare_interpolation, interpolate_affine, rotation_angles,
)

TOL = 1e-10


def _mesh():
    return make_icosphere(subdiv=3)     # 642정점 / 1280면


def _err(A, B):
    return float(np.abs(A - B).max())


# --------------------------------------------------------------------------
# 1단계 게이트
# --------------------------------------------------------------------------

def test_rigid_gives_exact_rotation():
    """★ 가장 중요한 테스트.

    타겟 = 소스에 강체 변환을 가한 것이면, 모든 면의 S가 정확히 그 회전이어야 한다.
    실패하면: 프레임 열 순서, einsum 인덱스, 또는 sqrt 정규화가 틀렸다.
    """
    V, F = _mesh()
    R_true = Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
    V2 = V @ R_true.T + np.array([5.0, -2.0, 0.5])   # 회전 + 평행이동

    S = deformation_gradients(V, V2, F)
    err = _err(S, np.broadcast_to(R_true, S.shape))
    assert err < TOL, f'강체 테스트 실패: max err {err:.3e}'
    return err


def test_uniform_scale():
    """균일 스케일 s -> 모든 S = sI. sqrt 정규화가 맞는지 확인하는 테스트."""
    V, F = _mesh()
    s = 1.7
    S = deformation_gradients(V, s * V, F)
    err = _err(S, np.broadcast_to(s * np.eye(3), S.shape))
    assert err < TOL, f'균일 스케일 테스트 실패: max err {err:.3e}'
    return err


def test_similarity():
    """상사변환 sR -> S = sR."""
    V, F = _mesh()
    s = 0.6
    R_true = Rotation.from_rotvec([1.0, 0.2, -0.4]).as_matrix()
    M = s * R_true
    S = deformation_gradients(V, V @ M.T, F)
    err = _err(S, np.broadcast_to(M, S.shape))
    assert err < TOL, f'상사변환 테스트 실패: max err {err:.3e}'
    return err


def test_general_affine_tangent_only():
    """일반 아핀 A에 대해서는 S != A 이다. 접평면 성분만 일치한다.

    이유: 법선 열이 n' = det(A) A^{-T} n 로 변하지 A n 이 아니기 때문.
    Sumner의 가상 정점은 3x3을 '정의'해 줄 뿐, 법선 방향은 모델링 선택이다.
    3단계 복원이 면내 성분만 피팅하는 것과 정확히 정합한다.
    이 테스트는 실패가 아니라 '이렇게 동작하는 게 맞다'는 확인이다.
    """
    V, F = _mesh()
    A = np.array([[1.4, 0.3, 0.0],
                  [0.0, 0.8, 0.2],
                  [0.1, 0.0, 1.1]])
    V2 = V @ A.T
    S = deformation_gradients(V, V2, F)

    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    for e in (e1, e2):
        lhs = np.einsum('fij,fj->fi', S, e)     # S @ e
        rhs = e @ A.T                            # A @ e
        assert _err(lhs, rhs) < 1e-10, '접평면 성분이 안 맞음'

    full = _err(S, np.broadcast_to(A, S.shape))
    assert full > 1e-3, '일반 아핀인데 S가 A와 같게 나옴 (테스트 자체를 의심)'
    return full


# --------------------------------------------------------------------------
# 2단계 게이트
# --------------------------------------------------------------------------

def test_polar_reconstructs():
    """R @ Sc == S 이고 R은 직교, det(R)=+1."""
    V, F = _mesh()
    V2 = twist(V, angle_per_unit=1.5)
    S = deformation_gradients(V, V2, F)
    R, Sc = polar_decompose(S)

    assert _err(np.einsum('fij,fjk->fik', R, Sc), S) < TOL, 'R@Sc != S'
    eye = np.broadcast_to(np.eye(3), R.shape)
    assert _err(np.einsum('fji,fjk->fik', R, R), eye) < TOL, 'R이 직교가 아님'
    det = np.linalg.det(R)
    assert np.all(det > 0.999), f'det(R) 최소값 {det.min():.6f} (부호 보정 누락?)'
    assert _err(Sc, np.transpose(Sc, (0, 2, 1))) < TOL, 'Sc가 대칭이 아님'
    return float(np.abs(det - 1).max())


def test_frame_determinant_always_positive():
    """가상 정점 구성의 구조적 성질: det(frame) > 0 이 항상 성립한다.

    프레임의 3열 n은 e1 x e2 에서 유도되므로 방향이 항상 e1,e2와 오른손계다.
    따라서 소스/타겟 프레임 모두 det > 0 이고, det(S) = det(F~)/det(F) > 0 이다.

    귀결: 메쉬를 거울 반사시켜도 det(S) = +1 이다. 반사가 음의 행렬식으로
    나타나지 않고 회전 + 신축으로 흡수된다. 즉 polar_decompose의 부호 보정은
    '메쉬 기하 때문에' 발동하는 일이 없다. 그래도 남겨두는 이유는
    (a) 수치적 준퇴화, (b) 사면체 메쉬나 다른 프레임 구성으로 확장할 때,
    (c) S를 외부에서 주입하는 경우 때문. 즉 방어적 코드다.
    """
    V, F = _mesh()
    V2 = V.copy()
    V2[:, 0] *= -1.0                       # 거울 반사

    assert np.all(np.linalg.det(face_frames(V, F)) > 0)
    assert np.all(np.linalg.det(face_frames(V2, F)) > 0)

    S = deformation_gradients(V, V2, F)
    det = np.linalg.det(S)
    assert np.all(det > 0), f'det(S) 최소 {det.min():.4f} (구조적으로 불가능해야 함)'

    R, Sc = polar_decompose(S)
    assert _err(np.einsum('fij,fjk->fik', R, Sc), S) < TOL
    assert np.all(np.linalg.det(R) > 0.999)
    return f'det(S) in [{det.min():.4f}, {det.max():.4f}]'


def test_polar_det_fix_contract():
    """polar_decompose의 부호 보정 자체를 직접 검증한다.

    메쉬로는 det<0을 만들 수 없으므로 (위 테스트 참조) 행렬을 직접 주입한다.
    함수의 계약을 테스트하는 것이지 파이프라인을 테스트하는 게 아니다.
    """
    rng = np.random.default_rng(0)
    S = rng.normal(size=(200, 3, 3))
    S[:100] *= -1.0                        # 절반은 det<0 이 되도록 유도
    neg = np.linalg.det(S) < 0
    assert neg.sum() > 20, '테스트 데이터에 det<0 케이스가 부족함'

    R, Sc = polar_decompose(S)
    assert _err(np.einsum('fij,fjk->fik', R, Sc), S) < 1e-9, 'R@Sc != S'
    det = np.linalg.det(R)
    assert np.all(det > 0.999), f'부호 보정 실패: det(R) 최소 {det.min():.4f}'
    # det<0 입력은 반사가 Sc의 음수 고유값으로 흡수되어야 한다
    assert np.min(np.linalg.eigvalsh(Sc[neg])) < 0, '반사가 Sc로 안 넘어감'
    return float(np.abs(det - 1).max())


def test_endpoints():
    """★ t=0에서 I, t=1에서 S. 2단계의 핵심 게이트."""
    V, F = _mesh()
    V2 = twist(V, angle_per_unit=1.2)
    S = deformation_gradients(V, V2, F)
    rotvec, Sc = prepare_interpolation(V, V2, F)

    A0 = interpolate_affine(rotvec, Sc, 0.0)
    A1 = interpolate_affine(rotvec, Sc, 1.0)

    e0 = _err(A0, np.broadcast_to(np.eye(3), A0.shape))
    e1 = _err(A1, S)
    assert e0 < TOL, f't=0에서 I가 아님: {e0:.3e}'
    assert e1 < TOL, f't=1에서 S가 아님: {e1:.3e}'
    return max(e0, e1)


def test_half_rotation():
    """순수 90도 회전의 t=0.5는 정확히 45도 회전이어야 한다."""
    V, F = _mesh()
    R90 = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    rotvec, Sc = prepare_interpolation(V, V @ R90.T, F)

    A = interpolate_affine(rotvec, Sc, 0.5)
    ang = np.linalg.norm(Rotation.from_matrix(A).as_rotvec(), axis=1)
    err = float(np.abs(ang - np.pi / 4).max())
    assert err < 1e-9, f'중간 각도가 45도가 아님: 최대 오차 {err:.3e} rad'
    return err


def test_no_shrinkage_vs_linear():
    """회전 보간이 선형 보간의 수축 문제를 실제로 해결하는지 정성 확인.

    90도 회전에서 선형 보간의 중간 프레임은 길이가 cos(45)=0.707배로 줄어든다.
    회전 보간은 1.0을 유지한다.
    """
    V, F = _mesh()
    R90 = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    V2 = V @ R90.T

    lin_mid = 0.5 * V + 0.5 * V2
    r = np.linalg.norm(lin_mid, axis=1)
    # 수축률은 회전축까지의 거리에 따라 다르다. 축 위의 점은 안 줄고(1.0),
    # 축에서 가장 먼 점이 cos(45)=0.707로 최대 수축한다.
    assert abs(r.min() - np.cos(np.pi / 4)) < 1e-6, f'최대 수축이 예상과 다름: {r.min():.4f}'
    assert r.max() < 1.0 + 1e-9

    rotvec, Sc = prepare_interpolation(V, V2, F)
    A = interpolate_affine(rotvec, Sc, 0.5)
    sv = np.linalg.svd(A, compute_uv=False)     # 특이값 = 국소 신축률
    assert abs(sv.mean() - 1.0) < 1e-9, '회전 보간인데 신축률이 1이 아님'
    assert abs(sv.min() - 1.0) < 1e-9 and abs(sv.max() - 1.0) < 1e-9

    return f'선형 최대수축 {r.min():.4f} vs 회전보간 {sv.mean():.4f}'


def test_branch_problem_is_visible():
    """4단계(분기 일관성)가 왜 필요한지 보여주는 진단.

    큰 비틀림에서 회전 각도가 pi 근처에 몰리면 log의 주분기가 튄다.
    여기서 max 각도가 pi에 가까워지면 4단계 구현이 필요하다는 신호.
    """
    V, F = _mesh()
    rotvec, _ = prepare_interpolation(V, twist(V, angle_per_unit=0.5), F)
    small = rotation_angles(rotvec).max()
    rotvec, _ = prepare_interpolation(V, twist(V, angle_per_unit=4.0), F)
    large = rotation_angles(rotvec).max()
    return float(small), float(large)


# --------------------------------------------------------------------------

def main():
    import time
    checks = [
        ('1단계 강체 -> S=R           ', test_rigid_gives_exact_rotation),
        ('1단계 균일스케일 -> S=sI     ', test_uniform_scale),
        ('1단계 상사변환 -> S=sR       ', test_similarity),
        ('1단계 일반아핀 접평면만 일치 ', test_general_affine_tangent_only),
        ('2단계 R@Sc=S, R직교, det=+1  ', test_polar_reconstructs),
        ('1단계 프레임 det 항상 양수  ', test_frame_determinant_always_positive),
        ('2단계 부호보정 계약         ', test_polar_det_fix_contract),
        ('2단계 t=0->I, t=1->S         ', test_endpoints),
        ('2단계 90도의 절반은 45도     ', test_half_rotation),
        ('2단계 선형 대비 수축 없음    ', test_no_shrinkage_vs_linear),
        ('진단  회전 각도 분포         ', test_branch_problem_is_visible),
    ]
    print('=' * 62)
    ok = True
    for name, fn in checks:
        try:
            t0 = time.perf_counter()
            r = fn()
            dt = (time.perf_counter() - t0) * 1e3
            print(f'  PASS  {name} {r!s:<26} ({dt:6.1f} ms)')
        except AssertionError as e:
            ok = False
            print(f'  FAIL  {name} {e}')
    print('=' * 62)
    print('전부 통과. 3단계로 진행하세요.' if ok else '실패한 게이트를 먼저 고치세요.')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())