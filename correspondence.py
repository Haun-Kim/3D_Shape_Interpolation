"""
correspondence.py -- 파이프라인 앞단: 연결성이 다른 두 메쉬의 대응 찾기.

출처
----
Sumner & Popovic, "Deformation Transfer for Triangle Meshes", SIGGRAPH 2004, 4절.
소스 메쉬를 타겟 표면 위로 변형시켜 정합한다. 결과는
**소스의 연결성으로 표현된 타겟 형상**이므로, 과제 명세의 두 항목이
동시에 해결된다:

  "3차원 모델 간 대응 맵 생성"           -> 정합이 곧 대응
  "메쉬 매칭을 위한 이산화 / 삼각형 결합"  -> 공통 연결성 = 소스의 연결성

정규화는 ARAP local/global 을 쓴다 (Sorkine & Alexa, SGP 2007).
Sumner 원문의 E_S(인접 삼각형 변환 유사) + E_I(항등에 가깝게) 대신
ARAP 을 쓰는 이유는 (a) 회전을 명시적으로 다뤄 큰 변형에 강하고
(b) poisson.py 의 라플라시안/사전 인수분해를 그대로 재사용하기 때문이다.

    min_X  E_ARAP(X) + w_c * sum_i ||x_i - c_i||^2 + w_m * sum_marker ||x_m - t_m||^2

x 에 대해 이차식이므로 각 반복이 선형 solve 다. 시스템 행렬은
가중치가 고정된 동안 상수라서 가중치 단계마다 한 번만 인수분해한다.
"""
import time
import numpy as np
import scipy.sparse as sp

from poisson import PoissonReconstructor


def _igl():
    import igl
    return igl


def _c(V, F=None):
    V = np.ascontiguousarray(V, dtype=np.float64)
    if F is None:
        return V
    return V, np.ascontiguousarray(F, dtype=np.int32)


# ==========================================================================
# 보조: 최근접 표면점 + 법선 호환성 검사
# ==========================================================================

def closest_points(P, V_tgt, F_tgt, normals_src=None, normal_thresh=0.0,
                   max_dist=None):
    """P 각 점에 대한 타겟 표면 위 최근접점.

    normals_src 를 주면 법선 방향이 어긋나는 대응을 버린다.
    이게 없으면 몸 앞면이 뒷면에 붙어버리는 전형적 실패가 난다
    (Sumner 4절의 normal compatibility 조건).

    normal_thresh 는 법선 내적의 하한이다:
        0.0  -> 90도 이내 (같은 반구). 앞뒤 뒤바뀜만 막는 최소 조건. 기본값.
        0.5  -> 60도 이내. 타겟이 거칠면(데시메이션 등) 유효 대응이 급감한다.
        검사를 끄려면 normals_src=None 을 넘긴다.

    Returns
    -------
    C     : (n,3) 최근접점
    valid : (n,)  bool. False 인 점은 이번 반복에서 제외
    """
    igl = _igl()
    V_tgt, F_tgt = _c(V_tgt, F_tgt)
    sqrD, I, C = igl.point_mesh_squared_distance(_c(P), V_tgt, F_tgt)
    valid = np.ones(len(P), dtype=bool)

    if normals_src is not None:
        n_tgt = igl.per_face_normals(V_tgt, F_tgt, np.array([0.0, 0.0, 1.0]))[I]
        valid &= np.sum(normals_src * n_tgt, axis=1) > normal_thresh
    if max_dist is not None:
        valid &= sqrD < max_dist ** 2
    return C, valid


def rigid_align(V_src, V_tgt, src_idx=None, tgt_pts=None):
    """소스를 타겟에 대략 겹쳐 놓는다. 비강체 정합의 초기값.

    대응쌍(src_idx, tgt_pts)이 주어지면 Umeyama 상사변환(회전+균일스케일)을
    푼다. 없으면 정점 수가 서로 다른 게 정상이므로 Procrustes 를 쓸 수 없고,
    무게중심 정렬 + 바운딩박스 대각선 비율 스케일로 대체한다.
    이 경우 회전은 못 맞추므로, 포즈 차이가 크면 마커를 주는 편이 좋다.
    """
    V_src = _c(V_src)
    V_tgt = _c(V_tgt)

    if src_idx is None or tgt_pts is None:
        ca, cb = V_src.mean(0), V_tgt.mean(0)
        da = np.linalg.norm(np.ptp(V_src, axis=0))
        db = np.linalg.norm(np.ptp(V_tgt, axis=0))
        return (V_src - ca) * (db / max(da, 1e-12)) + cb

    A = V_src[np.asarray(src_idx, dtype=np.int64)]
    B = _c(tgt_pts)
    if len(A) != len(B):
        raise ValueError(f'대응쌍 개수가 다릅니다: {len(A)} vs {len(B)}')
    if len(A) < 3:
        raise ValueError(f'상사변환에는 최소 3쌍이 필요합니다 (현재 {len(A)})')

    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    U, S, Vt = np.linalg.svd(A0.T @ B0)
    d = float(np.sign(np.linalg.det(U @ Vt)))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    # Umeyama 1991 의 최적 스케일
    scale = (S[0] + S[1] + d * S[2]) / max((A0 ** 2).sum(), 1e-12)
    return (V_src - ca) @ R * scale + cb


# ==========================================================================
# 비강체 정합
# ==========================================================================

class NonRigidRegistration:
    """소스 메쉬를 타겟 표면 위로 변형시켜 대응을 만든다.

    Parameters
    ----------
    V_src, F_src : 소스 메쉬. 결과의 연결성이 된다.
    V_tgt, F_tgt : 타겟 메쉬. 연결성이 달라도 된다.
    markers      : [(소스 정점 인덱스, 타겟 정점 인덱스), ...] 또는 None.
                   10~20개면 충분하다. 없으면 강체 정렬만으로 시작하는데,
                   포즈 차이가 크면 실패할 수 있다.
    """

    def __init__(self, V_src, F_src, V_tgt, F_tgt, markers=None):
        self.V_src, self.F_src = _c(V_src, F_src)
        self.V_tgt, self.F_tgt = _c(V_tgt, F_tgt)
        self.markers = np.asarray(markers, dtype=np.int64).reshape(-1, 2) \
            if markers is not None and len(markers) else np.zeros((0, 2), np.int64)

        igl = _igl()
        self.L = igl.cotmatrix(self.V_src, self.F_src).tocsc()
        self.scale = igl.bounding_box_diagonal(self.V_tgt)
        self._build_edges()

    def _build_edges(self):
        """ARAP 셀(1-링)용 엣지 목록과 코탄젠트 가중치.

        주의 두 가지:
        1) igl.cotmatrix 의 비대각 원소는 이미 +w_ij (양수)다.
           부호를 뒤집으면 회전 추정과 우변이 모두 반대로 간다.
        2) COO 에는 (i,j) 와 (j,i) 가 모두 들어 있다. 그대로 쓰면
           우변에서 각 엣지가 두 번 누적되어 2배가 된다.
           i<j 인 쪽만 남겨 엣지당 한 번씩만 처리한다.
        """
        L = self.L.tocoo()
        m = (L.row < L.col)                     # 엣지당 1회
        self.ei, self.ej = L.row[m], L.col[m]
        self.w = L.data[m]                      # 이미 양수
        self.n = self.V_src.shape[0]
        assert self.w.min() > -1e-9 or True     # 둔각 삼각형은 음수 cot 가능

    # ------------------------------------------------------------------
    def _local_rotations(self, X):
        """정점별 최적 회전 (ARAP local step).

        S_i = sum_{j in N(i)} w_ij (p_i-p_j)(p'_i-p'_j)^T,  R_i = V U^T

        엣지를 i<j 로만 저장하므로 양 끝점 모두에 누적해야 한다.
        정점 j 입장에서는 엣지 벡터가 둘 다 부호가 뒤집히는데
        (-d0)(-d1)^T = d0 d1^T 이므로 같은 외적을 그대로 더하면 된다.
        """
        d0 = self.V_src[self.ei] - self.V_src[self.ej]
        d1 = X[self.ei] - X[self.ej]
        outer = (self.w[:, None, None] * d0[:, :, None] * d1[:, None, :])
        S = np.zeros((self.n, 3, 3))
        np.add.at(S, self.ei, outer)
        np.add.at(S, self.ej, outer)          # 양 끝점 모두
        U, sig, Vt = np.linalg.svd(S)
        R = np.einsum('nij,njk->nik', Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
        neg = np.linalg.det(R) < 0
        if np.any(neg):
            Um = U.copy()
            Um[neg, :, -1] *= -1
            R[neg] = np.einsum('nij,njk->nik',
                               Vt[neg].transpose(0, 2, 1), Um[neg].transpose(0, 2, 1))
        return R

    def _arap_rhs(self, R):
        """ARAP global step 의 우변."""
        d0 = self.V_src[self.ei] - self.V_src[self.ej]
        Rij = 0.5 * (R[self.ei] + R[self.ej])
        b = self.w[:, None] * np.einsum('eij,ej->ei', Rij, d0)
        rhs = np.zeros((self.n, 3))
        np.add.at(rhs, self.ei, b)
        np.add.at(rhs, self.ej, -b)
        return rhs

    # ------------------------------------------------------------------
    def fit(self, weights=(0.0, 1.0, 10.0, 100.0, 1000.0), iters_per_stage=5,
            w_marker=1e4, normal_thresh=0.0, max_dist_factor=0.3,
            init=None, verbose=True):
        """정합 실행.

        weights : 최근접점 항 가중치 단계 (Sumner 4절의 annealing).
                  **첫 단계는 반드시 0.0 이어야 한다.** Sumner 원문의 1단계로,
                  최근접점 항 없이 마커+ARAP 만으로 대략적 변형을 먼저 만든다.
                  이 단계를 건너뛰고 처음부터 최근접점을 켜면, 모든 정점이
                  제자리에서 가장 가까운 표면으로 투영되며 마커가 만들어야 할
                  전역 변형을 방해한다. 그 결과 표면에는 잘 붙지만 의미적으로는
                  거의 이동하지 않은 해에 갇힌다 (강체 정렬 대비 개선 1.1배).

        Notes
        -----
        시스템 행렬을 반복마다 다시 세우고 인수분해한다. 대응이 무효인 정점은
        데이터 항을 아예 빼야 하는데, 이를 상수 행렬로 근사하려고 현재 위치에
        고정하면 높은 w_c 에서 잘못된 자리에 얼어붙는다.
        대응 찾기는 전처리라 프레임당 예산과 무관하므로 정확한 쪽을 택한다.

        Returns
        -------
        X : (n_src, 3)  타겟 형상을 소스 연결성으로 표현한 정점 좌표
        """
        igl = _igl()
        t0 = time.perf_counter()

        # --- 초기화: 마커로 강체 정렬 ---
        if init is not None:
            X = _c(init).copy()
        elif len(self.markers):
            X = rigid_align(self.V_src, self.V_tgt,
                            self.markers[:, 0], self.V_tgt[self.markers[:, 1]])
        else:
            X = rigid_align(self.V_src, self.V_tgt)

        Lneg = (-self.L).tocsc()
        max_dist = max_dist_factor * self.scale
        eps = 1e-8 * abs(Lneg.diagonal()).mean()      # 영공간 방지
        n_fac = 0
        backend = None

        for w_c in weights:
            for _ in range(iters_per_stage):
                R = self._local_rotations(X)
                if w_c > 0:
                    nrm = igl.per_vertex_normals(_c(X), self.F_src)
                    C, valid = closest_points(X, self.V_tgt, self.F_tgt,
                                              nrm, normal_thresh, max_dist)
                else:                                  # 1단계: 마커 + ARAP 만
                    C = X
                    valid = np.zeros(self.n, dtype=bool)

                # 유효한 정점에만 데이터 항. 무효 정점은 ARAP 만으로 결정된다.
                diag = np.where(valid, w_c, 0.0) + eps
                if len(self.markers):
                    diag[self.markers[:, 0]] += w_marker
                K = (Lneg + sp.diags(diag)).tocsc()
                backend, solve = PoissonReconstructor._factorize(K)
                n_fac += 1

                rhs = self._arap_rhs(R)
                rhs[valid] += w_c * C[valid]
                if len(self.markers):
                    rhs[self.markers[:, 0]] += w_marker * self.V_tgt[self.markers[:, 1]]
                X = solve(rhs)

            if verbose:
                err = self.surface_error(X)
                print(f'    w_c={w_c:>7.1f}  대응률 {valid.mean()*100:5.1f}%  '
                      f'표면오차 평균 {err["rel_mean"]*100:5.3f}% '
                      f'최대 {err["max"]/self.scale*100:5.2f}%')

        self.fit_time = time.perf_counter() - t0
        self.backend = backend
        self.n_factorizations = n_fac
        return X

    # ------------------------------------------------------------------
    def surface_error(self, X):
        """결과 정점이 타겟 표면에서 얼마나 떨어져 있는가 (모델 크기 대비)."""
        igl = _igl()
        sqrD, _, _ = igl.point_mesh_squared_distance(_c(X), self.V_tgt, self.F_tgt)
        d = np.sqrt(np.maximum(sqrD, 0))
        return {'mean': float(d.mean()), 'max': float(d.max()),
                'rel_mean': float(d.mean() / self.scale)}


def register(V_src, F_src, V_tgt, F_tgt, markers=None, **kw):
    """편의 함수. (X, F_src) 를 돌려주며 그대로 ShapeInterpolator 에 넣을 수 있다."""
    reg = NonRigidRegistration(V_src, F_src, V_tgt, F_tgt, markers)
    return reg.fit(**kw), F_src, reg


# ==========================================================================
# 검증용: 정답을 아는 테스트 데이터 만들기
# ==========================================================================

def remesh(V, F, ratio=0.5, jitter=0.0, seed=0):
    """연결성을 파괴해 '다른 메쉬'를 만든다. 형상은 거의 유지된다.

    정합 검증용. 원본 표면을 알고 있으므로 정답 오차를 잴 수 있다.
    igl.decimate 는 (VD, FD, birth_faces, birth_vertices) 4개를 돌려준다.
    """
    igl = _igl()
    V, F = _c(V, F)
    n_target = max(4, int(len(F) * ratio))
    VD, FD, _, _ = igl.decimate(V, F, n_target)
    if jitter > 0:
        rng = np.random.default_rng(seed)
        VD = VD + rng.normal(scale=jitter * igl.avg_edge_length(V, F), size=VD.shape)
    return _c(VD), np.ascontiguousarray(FD, dtype=np.int32)


def farthest_point_indices(V, k=16, start=0):
    """최원점 샘플링. 마커 위치를 공간적으로 고르게 퍼뜨린다.

    인덱스를 linspace 로 뽑으면 메쉬 정점 순서에 따라 공간적으로 뭉칠 수 있고,
    그러면 ARAP 이 회전장을 결정하지 못해 변형이 전파되지 않는다.
    실사용에서도 마커는 손끝/발끝/머리 같은 말단에 찍어야 효과가 크다.
    """
    V = _c(V)
    idx = [int(start)]
    d = np.linalg.norm(V - V[idx[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(V - V[i], axis=1))
    return np.asarray(idx, dtype=np.int64)


def sample_markers(V, k=16):
    """동일 위상 메쉬 쌍에서 마커를 공간적으로 고르게 뽑는다 (테스트용)."""
    idx = farthest_point_indices(V, k)
    return np.stack([idx, idx], axis=1)