"""
test_poisson.py -- 3단계 검증 게이트.

★ 마스터 테스트: t=1에서 타겟 메쉬가 (평행이동 제외) 정확히 복원되어야 한다.
   이게 실패하면 1~3단계 어딘가가 틀린 것이다.
"""
import time
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .mesh_io import make_icosphere, twist, make_cylinder, bend
    from .poisson import (PoissonReconstructor, ShapeInterpolator, jacobians,
                          gradient_operator, arap_energy, edge_length_error,
                          flipped_faces, singular_values, area_ratio)
    from .defgrad import deformation_gradients
else:
    from mesh_io import make_icosphere, twist, make_cylinder, bend
    from poisson import (PoissonReconstructor, ShapeInterpolator, jacobians,
                         gradient_operator, arap_energy, edge_length_error,
                         flipped_faces, singular_values, area_ratio)
    from defgrad import deformation_gradients

TOL = 1e-8


def _mesh():
    return make_icosphere(subdiv=3)      # 642정점 / 1280면


def _align(X, ref):
    """평행이동만 제거하고 비교 (복원은 평행이동까지만 결정됨)."""
    return X - X.mean(0) + ref.mean(0)


# --------------------------------------------------------------------------

def test_grad_convention():
    """igl.grad 규약 확인: 항등사상의 야코비안은 접평면에서 I, 법선은 0."""
    V, F = _mesh()
    J = jacobians(V, F, V)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    # 접평면 벡터는 보존
    e1 = V[F[:, 1]] - V[F[:, 0]]
    assert np.abs(np.einsum('fij,fj->fi', J, e1) - e1).max() < 1e-10, '접평면 미보존'
    # 법선은 영공간
    assert np.abs(np.einsum('fij,fj->fi', J, n)).max() < 1e-10, '법선이 영공간이 아님'
    # 따라서 랭크 2
    sv = np.linalg.svd(J, compute_uv=False)
    assert sv[:, 2].max() < 1e-10, f'랭크가 2가 아님 (sigma3={sv[:,2].max():.2e})'
    return float(sv[:, 2].max())


def test_identity_matrix():
    """G^T D G == -L  (부호 규약 포함)."""
    import scipy.sparse as sp
    import igl
    V, F = _mesh()
    V = np.ascontiguousarray(V); F = np.ascontiguousarray(F.astype(np.int32))
    G, D, _ = gradient_operator(V, F)
    err = abs(((G.T @ D @ G).tocsc() + igl.cotmatrix(V, F)).toarray()).max()
    assert err < 1e-9, f'항등식 불성립: {err:.2e}'
    return err


def test_master_t1_recovers_target():
    """★ 마스터 테스트. t=1 -> 타겟 메쉬 정확 복원."""
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.2)
    interp = ShapeInterpolator(V0, V1, F)
    X = interp(1.0)
    err = np.abs(_align(X, V1) - V1).max()
    scale = np.ptp(V1, axis=0).max()
    assert err / scale < TOL, f't=1 복원 오차 {err:.3e} (상대 {err/scale:.3e})'
    return err / scale


def test_master_t0_recovers_source():
    """t=0 -> 소스 메쉬 정확 복원."""
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.2)
    X = ShapeInterpolator(V0, V1, F)(0.0)
    err = np.abs(_align(X, V0) - V0).max()
    assert err / np.ptp(V0, axis=0).max() < TOL, f't=0 복원 오차 {err:.3e}'
    return err / np.ptp(V0, axis=0).max()


def test_rigid_motion_stays_rigid():
    """소스와 타겟이 강체 변환 관계면, 모든 t에서 왜곡이 0이어야 한다.

    선형 보간이 실패하는 바로 그 케이스다.
    """
    V0, F = _mesh()
    R = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    V1 = V0 @ R.T + np.array([2.0, 0, 0])
    interp = ShapeInterpolator(V0, V1, F)

    worst_rot, worst_lin = 0.0, 0.0
    for t in np.linspace(0, 1, 11):
        worst_rot = max(worst_rot, edge_length_error(V0, interp(t), F).max())
        worst_lin = max(worst_lin, edge_length_error(V0, interp.linear(t), F).max())

    assert worst_rot < 1e-6, f'강체인데 엣지 길이가 변함: {worst_rot:.3e}'
    assert worst_lin > 0.2, '선형 보간이 수축을 안 일으킴 (테스트 자체를 의심)'
    return f'회전보간 {worst_rot:.2e} vs 선형 {worst_lin:.3f}'


def test_uniform_scale_midpoint():
    """V와 2V의 중간은 1.5V 여야 한다."""
    V0, F = _mesh()
    X = ShapeInterpolator(V0, 2.0 * V0, F)(0.5)
    err = np.abs(_align(X, 1.5 * V0) - 1.5 * V0).max()
    assert err / 1.5 < 1e-8, f'중간이 1.5V가 아님: {err:.3e}'
    return err


def test_pin_independence():
    """고정 정점을 바꿔도 (평행이동 제외) 같은 결과."""
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.0)
    Xa = ShapeInterpolator(V0, V1, F, pin=0)(0.4)
    Xb = ShapeInterpolator(V0, V1, F, pin=317)(0.4)
    err = np.abs(_align(Xa, Xb) - Xb).max()
    assert err / np.ptp(V0, axis=0).max() < 1e-8, f'pin 의존성 발생: {err:.3e}'
    return err


def test_symmetry():
    """interp(A,B,t) 와 interp(B,A,1-t) 가 같아야 한다.

    잘 보고되지 않는 지표라 논문에 넣으면 좋다.
    """
    V0, F = _mesh()
    V1 = twist(V0, angle_per_unit=1.0)
    fwd = ShapeInterpolator(V0, V1, F)
    bwd = ShapeInterpolator(V1, V0, F)
    worst = 0.0
    for t in (0.25, 0.5, 0.75):
        a, b = fwd(t), bwd(1.0 - t)
        worst = max(worst, np.abs(_align(a, b) - b).max())
    return worst / np.ptp(V0, axis=0).max()      # 정보용, 엄밀히 0은 아님


def test_bend_no_shrinkage():
    """★ 선형 보간의 수축을 회전 보간이 해결하는지.

    원통을 굽히는 케이스를 쓴다. 국소 회전이 커서 선형 보간이 무너지는 대표
    상황이다 (사지 수축). 구에 twist를 거는 건 부적절한데, 비틀린 구는 여전히
    같은 구라서 형상 변화가 아니기 때문이다.

    지표는 면적비를 쓴다. 두 방식은 maxσ가 거의 같고 minσ(압축)에서만 갈리므로,
    늘어남과 줄어듦을 합산하는 지표(sum (sigma-1)^2)로는 신호가 상쇄된다.
    면적은 특이값의 곱이라 상쇄가 없다.
    """
    V0, F = make_cylinder()
    V1 = bend(V0, curvature=1.5)
    interp = ShapeInterpolator(V0, V1, F)

    worst_rot = worst_lin = 1.0
    for t in np.linspace(0.1, 0.9, 9):
        worst_rot = min(worst_rot, area_ratio(F, interp(t), V0))
        worst_lin = min(worst_lin, area_ratio(F, interp.linear(t), V0))

    assert worst_rot > 0.99, f'회전 보간이 면적을 {1-worst_rot:.1%} 잃음'
    assert worst_lin < 0.92, '선형 보간이 수축을 안 일으킴 (테스트를 의심)'
    flips = max(flipped_faces(V0, F, interp(t)) for t in np.linspace(0, 1, 11))
    assert flips == 0, f'뒤집힌 면 {flips}개'
    return f'최소 면적비 회전 {worst_rot:.3f} vs 선형 {worst_lin:.3f}, 뒤집힘 {flips}'


def test_bend_less_compression():
    """압축(minσ)에서 회전 보간이 모든 t에서 선형보다 낫다.

    "차이가 0.1 이상" 같은 절대 문턱값은 자의적이므로 쓰지 않는다.
    대신 임의 상수가 없는 주장을 검증한다: 구간 전체에서 예외 없이 우세할 것.
    """
    V0, F = make_cylinder()
    V1 = bend(V0, curvature=1.5)
    interp = ShapeInterpolator(V0, V1, F)

    worse = []
    for t in np.linspace(0.05, 0.95, 19):
        r = singular_values(V0, F, interp(t))[:, 1].min()
        l = singular_values(V0, F, interp.linear(t))[:, 1].min()
        if r <= l:
            worse.append((round(float(t), 2), round(float(r), 3), round(float(l), 3)))
    assert not worse, f'선형이 더 나은 t가 있음: {worse}'

    ts = np.linspace(0.05, 0.95, 19)
    r = min(singular_values(V0, F, interp(t))[:, 1].min() for t in ts)
    l = min(singular_values(V0, F, interp.linear(t))[:, 1].min() for t in ts)
    return f'최악 sigma2 회전 {r:.3f} vs 선형 {l:.3f} (19개 t 전부 우세)'


def test_prefactorization_speed():
    """★ 과제 목표 검증: 사전 인수분해 후 프레임당 비용."""
    V0, F = make_icosphere(5)             # 10,242정점 / 20,480면
    V1 = twist(V0, angle_per_unit=1.0)

    t0 = time.perf_counter()
    interp = ShapeInterpolator(V0, V1, F)
    t_setup = time.perf_counter() - t0

    interp(0.5)
    ts = []
    for t in np.linspace(0.05, 0.95, 20):
        a = time.perf_counter(); interp(t); ts.append(time.perf_counter() - a)
    t_frame = float(np.median(ts))

    total_100 = t_setup + 100 * t_frame
    assert total_100 < 2.0, f'100프레임 총 {total_100:.2f}초 — 목표 초과'
    return (f'{len(V0):,}정점 | 사전계산 {t_setup*1000:.0f}ms, '
            f'프레임당 {t_frame*1000:.1f}ms, 100프레임 {total_100:.2f}초')


# --------------------------------------------------------------------------

def main():
    checks = [
        ('igl.grad 규약 (랭크2)       ', test_grad_convention),
        ('G^T D G = -L 항등식         ', test_identity_matrix),
        ('★ t=1 -> 타겟 정확 복원     ', test_master_t1_recovers_target),
        ('  t=0 -> 소스 정확 복원     ', test_master_t0_recovers_source),
        ('강체 관계는 전 구간 무왜곡  ', test_rigid_motion_stays_rigid),
        ('V~2V 중간 = 1.5V            ', test_uniform_scale_midpoint),
        ('pin 정점 무관성             ', test_pin_independence),
        ('보간 대칭성 (정보)          ', test_symmetry),
        ('★ 굽힘: 면적 보존 (무수축)  ', test_bend_no_shrinkage),
        ('   굽힘: 압축 개선           ', test_bend_less_compression),
        ('★ 사전인수분해 속도         ', test_prefactorization_speed),
    ]
    print('=' * 74)
    ok = True
    for name, fn in checks:
        try:
            a = time.perf_counter(); r = fn(); dt = (time.perf_counter() - a) * 1e3
            print(f'  PASS  {name} {r!s:<30} ({dt:7.1f} ms)')
        except AssertionError as e:
            ok = False
            print(f'  FAIL  {name} {e}')
    print('=' * 74)
    print('3단계 완료. 전역 형태 보간이 동작합니다.' if ok else '실패 게이트를 고치세요.')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())