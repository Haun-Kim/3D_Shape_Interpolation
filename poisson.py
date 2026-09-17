"""
poisson.py -- 3단계: 면별 A(t)로부터 정점 좌표 복원.

출처
----
최소자승 정식화 : Sumner & Popovic, SIGGRAPH 2004, 4절
G^T D G 형태    : Yu et al., "Mesh Editing with Poisson-Based Gradient Field
                  Manipulation", SIGGRAPH 2004
형태 보간 적용  : Xu et al., "Poisson Shape Interpolation", SPM 2005
사전 인수분해   : Botsch & Kobbelt, SIGGRAPH 2004 /
                  Botsch et al., "Efficient Linear System Solvers for Mesh
                  Processing", 2005

핵심 아이디어
------------
    min_X  sum_f  area_f * || J_f(X) - A_f(t) ||_F^2

J_f(X)는 X에 선형이므로 정규방정식이 나온다:

    (G^T D G) X = G^T D B(t)

여기서 G^T D G 는 cotangent 라플라시안 -L 과 같고, **t와 무관하다.**
따라서 Cholesky 인수분해를 딱 한 번만 하고 매 프레임 back-substitution만 한다.
이게 2초 목표의 전부다.

알아둘 점: igl.grad가 만드는 J_f(X)는 랭크 2다 (소스 법선이 영공간).
A_f(t)의 법선 방향 성분은 어떤 X로도 맞출 수 없으므로 잔차의 상수항이 되고,
argmin에는 영향을 주지 않는다. 즉 복원은 접평면 성분만 피팅한다.
1단계에서 가상 정점이 필요했던 것과 달리 여기서는 필요 없는 이유다.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from defgrad import prepare_interpolation, interpolate_affine


# ==========================================================================
# 미분 연산자
# ==========================================================================

def _igl():
    try:
        import igl
        return igl
    except ImportError:
        raise ImportError(
            'libigl이 필요합니다.  pip install libigl  (또는 environment.yml 참조)')


def gradient_operator(V, F):
    """면별 그래디언트 연산자 G (3m x n) 와 면적 대각행렬 D (3m x 3m).

    G의 행 배열 규약: [x성분 전체 면; y성분 전체 면; z성분 전체 면]
    즉 G @ u 를 (3, m) 로 reshape하면 [축, 면] 이 된다.
    """
    igl = _igl()
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int32)
    G = igl.grad(V, F).tocsr()
    area = igl.doublearea(V, F) / 2.0
    D = sp.diags(np.tile(area, 3))
    return G, D, area


def jacobians(V_src, F, X):
    """X의 면별 야코비안 J_f (m,3,3), J[f,i,j] = d(X_i)/d(src_j).

    검증/진단용. 복원 자체에는 안 쓴다.
    """
    G, _, _ = gradient_operator(V_src, F)
    GX = (G @ X).reshape(3, len(F), 3)
    return np.transpose(GX, (1, 2, 0))


def _pack_rhs_blocks(A):
    """A (m,3,3) -> B (3m,3).  G@X 와 같은 배열로 맞춘다.

    B[j*m + f, i] = A[f, i, j]
    """
    m = A.shape[0]
    return np.transpose(A, (2, 0, 1)).reshape(3 * m, 3)


# ==========================================================================
# 3단계 : 사전 인수분해된 복원기
# ==========================================================================

class PoissonReconstructor:
    """면별 아핀 행렬 -> 정점 좌표. 시스템 행렬을 한 번만 인수분해한다.

    Parameters
    ----------
    V_src : (n,3)  소스 메쉬 (그래디언트 연산자의 기준)
    F     : (m,3)
    pin   : int    영공간(평행이동) 제거용으로 고정할 정점 인덱스

    Notes
    -----
    (G^T D G)는 상수함수가 영공간이라 특이행렬이다. 정점 하나를 원점에 고정해
    유일해를 만든 뒤, solve()에서 원하는 무게중심으로 평행이동한다.
    정칙화(eps*I)를 더하는 방법도 있으나 미세한 편향이 생기므로 고정 방식을 쓴다.
    """

    def __init__(self, V_src, F, pin=0):
        self.F = np.ascontiguousarray(F, dtype=np.int32)
        self.n = len(V_src)
        self.m = len(F)
        self.pin = int(pin)

        G, D, self.area = gradient_operator(V_src, self.F)
        self.GtD = (G.T @ D).tocsr()           # (n, 3m) — 매 프레임 재사용
        K = (self.GtD @ G).tocsc()             # == -L, t와 무관

        self.free = np.setdiff1d(np.arange(self.n), [self.pin])
        Kff = K[self.free][:, self.free].tocsc()

        import time
        t0 = time.perf_counter()
        self.backend, self._solve = self._factorize(Kff)
        self._t_factor = time.perf_counter() - t0

    @staticmethod
    def _factorize(Kff):
        """희소 SPD 인수분해. 우변 (n,3)을 한 번에 받는 함수를 돌려준다.

        scikit-sparse는 0.5.0에서 API가 완전히 바뀌었다:
          - 0.4.x : cholesky(A) -> Factor,  factor(b)
          - 0.5.x : cho_factor(A) -> CholeskyFactor,  fac.solve(b)
                    (cholesky(A)는 이제 (R, perm) 튜플을 반환한다)
        둘 다 지원하고, 없으면 scipy로 폴백한다.
        어느 경로를 탔는지는 self.backend 로 확인할 수 있다.
        """
        Kff = Kff.tocsc()
        try:
            import sksparse.cholmod as ch
            if hasattr(ch, 'cho_factor'):                  # 0.5.x
                fac = ch.cho_factor(Kff)
                return 'cholmod(cho_factor)', (lambda B: fac.solve(B))
            fac = ch.cholesky(Kff)                          # 0.4.x
            return 'cholmod(cholesky)', (lambda B: fac(B))
        except ImportError:
            pass
        solve = spl.factorized(Kff)                         # scipy 폴백
        return ('scipy(splu)',
                lambda B: np.stack([solve(B[:, k]) for k in range(B.shape[1])], axis=1))

    @property
    def factorization_time(self):
        return self._t_factor

    def solve(self, A, centroid=None):
        """A (m,3,3) -> X (n,3).

        centroid를 주면 결과의 무게중심을 거기에 맞춘다.
        안 주면 pin 정점이 원점에 놓인 상태로 반환된다.
        """
        rhs = self.GtD @ _pack_rhs_blocks(A)               # (n, 3)
        X = np.zeros((self.n, 3))
        X[self.free] = self._solve(rhs[self.free])         # 3개 열 한 번에

        if centroid is not None:
            X += np.asarray(centroid) - X.mean(axis=0)
        return X


# ==========================================================================
# 1~3단계 통합 파이프라인
# ==========================================================================

class ShapeInterpolator:
    """두 메쉬 사이를 보간한다. 연결성이 같아야 한다.

    >>> interp = ShapeInterpolator(V0, V1, F)
    >>> Vt = interp(0.5)
    """

    def __init__(self, V0, V1, F, pin=0):
        V0 = np.ascontiguousarray(V0, dtype=np.float64)
        V1 = np.ascontiguousarray(V1, dtype=np.float64)
        assert V0.shape == V1.shape, '두 메쉬의 정점 수가 다릅니다 (대응 필요)'
        self.V0, self.V1, self.F = V0, V1, F

        # 1~2단계: t와 무관한 것들
        self.rotvec, self.Sc = prepare_interpolation(V0, V1, F)
        # 3단계: 인수분해
        self.recon = PoissonReconstructor(V0, F, pin=pin)
        # 무게중심은 선형 보간
        self.c0, self.c1 = V0.mean(axis=0), V1.mean(axis=0)

    def __call__(self, t):
        A = interpolate_affine(self.rotvec, self.Sc, t)
        c = (1.0 - t) * self.c0 + t * self.c1
        return self.recon.solve(A, centroid=c)

    def sequence(self, n_frames=11):
        """[0,1]을 균등 분할한 시퀀스."""
        return [self(t) for t in np.linspace(0.0, 1.0, n_frames)]

    def linear(self, t):
        """비교용 베이스라인: 정점 선형 보간."""
        return (1.0 - t) * self.V0 + t * self.V1


# ==========================================================================
# 평가 지표
# ==========================================================================

def singular_values(V_src, F, X):
    """면별 야코비안의 특이값 (m,3). 접평면 랭크2라 3번째는 ~0."""
    return np.linalg.svd(jacobians(V_src, F, X), compute_uv=False)


def arap_energy(V_src, F, X, area=None):
    """면적 가중 ARAP 에너지: sum area * ||J - R||^2, R은 J에 가장 가까운 회전.

    접평면 랭크2 문제를 피하려고 접평면 2x2 성분에서 잰다.
    값이 작을수록 국소적으로 강체에 가깝다.
    """
    sv = singular_values(V_src, F, X)[:, :2]      # 접평면 두 개
    if area is None:
        _, _, area = gradient_operator(V_src, F)
    return float(np.sum(area[:, None] * (sv - 1.0) ** 2))


def conformal_distortion(V_src, F, X):
    """등각 왜곡 sigma1/sigma2. 1이면 각도 보존."""
    sv = singular_values(V_src, F, X)[:, :2]
    return sv[:, 0] / np.maximum(sv[:, 1], 1e-12)


def edge_length_error(V_ref, X, F):
    """참조 메쉬 대비 엣지 길이 상대 오차 (강체 보간 검증용)."""
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    lr = np.linalg.norm(V_ref[E[:, 0]] - V_ref[E[:, 1]], axis=1)
    lx = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    return np.abs(lx - lr) / np.maximum(lr, 1e-12)


def surface_area(F, X):
    """전체 표면적."""
    e1 = X[F[:, 1]] - X[F[:, 0]]
    e2 = X[F[:, 2]] - X[F[:, 0]]
    return float(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1).sum())


def area_ratio(F, X, V_ref):
    """참조 대비 면적비. 선형 보간의 수축을 가장 잘 드러내는 지표.

    회전 보간과 선형 보간은 maxσ가 같게 나오는 경우가 많고 minσ(압축)에서만
    갈린다. 면적은 특이값의 곱이라 이 차이를 상쇄 없이 잡아낸다.
    """
    return surface_area(F, X) / surface_area(F, V_ref)


def flipped_faces(V_src, F, X):
    """법선이 뒤집힌 면 개수."""
    def normals(V):
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    return int(np.sum(np.sum(normals(V_src) * normals(X), axis=1) < 0))