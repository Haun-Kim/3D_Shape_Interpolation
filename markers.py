"""
markers.py -- 마커 입출력 + 대화형 선택.

마커란
------
"소스의 이 점과 타겟의 이 점은 같은 부위"라고 사람이 알려주는 쌍이다.
최근접점 정합만으로는 의미를 알 수 없기 때문에 필요하다. 예를 들어
팔을 든 포즈와 내린 포즈에서 손끝의 '가장 가까운 타겟 표면'은
손끝이 아니라 허리일 수 있다.

FPS(최원점 샘플링)는 마커를 어디에 찍을지 고르게 퍼뜨리는 데만 쓴다.
소스와 타겟에 FPS 를 따로 돌린 두 점 집합 사이에는 아무 대응이 없다.
짝짓기는 사람이 해야 한다.

파일 형식 (한 줄에 한 쌍, # 은 주석)
-----------------------------------
정점 인덱스로:
    1234  5678

좌표로 (가장 가까운 정점에 스냅됨. MeshLab/Blender 에서 좌표를 읽어 적을 때):
    0.12 0.34 0.56   0.13 0.35 0.58

두 형식을 한 파일에 섞어 써도 된다.
"""
import os
import numpy as np


def save_markers(path, pairs, comment=''):
    """(k,2) 인덱스 쌍을 파일로 저장."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('# source_vertex_index  target_vertex_index\n')
        if comment:
            for line in str(comment).splitlines():
                fh.write(f'# {line}\n')
        for a, b in pairs:
            fh.write(f'{a} {b}\n')
    return path


def load_markers(path, V_src, V_tgt):
    """마커 파일 -> (k,2) 인덱스 쌍.

    좌표로 적힌 줄은 가장 가까운 정점으로 스냅한다.
    """
    path = os.path.expanduser(str(path))
    if not os.path.exists(path):
        raise FileNotFoundError(f'마커 파일 없음: {path}')

    pairs, snapped = [], 0
    for lineno, raw in enumerate(open(path), 1):
        line = raw.split('#')[0].strip()
        if not line:
            continue
        tok = line.replace(',', ' ').split()
        if len(tok) == 2:
            a, b = int(tok[0]), int(tok[1])
            if not (0 <= a < len(V_src)):
                raise ValueError(f'{path}:{lineno} 소스 인덱스 {a} 범위 초과 '
                                 f'(0~{len(V_src)-1})')
            if not (0 <= b < len(V_tgt)):
                raise ValueError(f'{path}:{lineno} 타겟 인덱스 {b} 범위 초과 '
                                 f'(0~{len(V_tgt)-1})')
            pairs.append((a, b))
        elif len(tok) == 6:
            p = np.array(tok[:3], dtype=np.float64)
            q = np.array(tok[3:], dtype=np.float64)
            a = int(np.argmin(np.linalg.norm(V_src - p, axis=1)))
            b = int(np.argmin(np.linalg.norm(V_tgt - q, axis=1)))
            pairs.append((a, b))
            snapped += 1
        else:
            raise ValueError(f'{path}:{lineno} 토큰 {len(tok)}개 '
                             f'(인덱스 쌍이면 2개, 좌표 쌍이면 6개여야 함): {line}')

    if not pairs:
        raise ValueError(f'{path}: 마커가 하나도 없습니다')
    out = np.asarray(pairs, dtype=np.int64)
    if snapped:
        print(f'  마커 {len(out)}개 중 {snapped}개를 좌표에서 정점으로 스냅')
    return out


def marker_quality(V_src, V_tgt, pairs):
    """마커 배치 진단. 뭉쳐 있으면 ARAP 이 회전장을 결정하지 못한다."""
    A, B = V_src[pairs[:, 0]], V_tgt[pairs[:, 1]]
    sa = np.linalg.norm(np.ptp(V_src, axis=0))

    def spread(P, scale):
        if len(P) < 2:
            return 0.0
        d = np.linalg.norm(P[:, None] - P[None], axis=2)
        np.fill_diagonal(d, np.inf)
        return float(d.min(axis=1).mean() / scale)

    # 소스 마커의 순서와 타겟 마커의 순서가 얼마나 일치하는가
    # (뒤집힌 대응이 섞였는지 대략 확인)
    from scipy.spatial.distance import pdist
    da, db = pdist(A), pdist(B)
    corr = float(np.corrcoef(da, db)[0, 1]) if len(A) > 2 else 1.0

    return {
        'count': len(pairs),
        'spread': spread(A, sa),
        'pair_distance_corr': corr,
        'duplicate_src': int(len(pairs) - len(np.unique(pairs[:, 0]))),
        'duplicate_tgt': int(len(pairs) - len(np.unique(pairs[:, 1]))),
    }


def report_markers(V_src, V_tgt, pairs):
    q = marker_quality(V_src, V_tgt, pairs)
    print(f'  마커 {q["count"]}개  분산도 {q["spread"]:.3f}  '
          f'쌍거리 상관 {q["pair_distance_corr"]:.3f}')
    if q['count'] < 8:
        print('  [경고] 마커가 너무 적습니다. 16개 이상을 권합니다.')
    if q['spread'] < 0.05:
        print('  [경고] 마커가 뭉쳐 있습니다. 말단에 고르게 찍으세요.')
    # 문턱값 근거 (블롭+비틀림 24마커 실측):
    #   정답 0.77 / 2개 뒤바뀜 0.58 / 6개 뒤바뀜 0.31 / 전부 무작위 0.04
    # 변형 자체가 쌍거리를 바꾸므로 정답도 1.0 이 아니다.
    # 큰 변형에서는 정답도 0.6 근처까지 내려갈 수 있어 0.5 를 경계로 둔다.
    if q['pair_distance_corr'] < 0.5:
        print(f'  [경고] 쌍거리 상관 {q["pair_distance_corr"]:.2f} — 짝이 잘못된 '
              '마커가 섞였을 가능성이 높습니다.')
    elif q['pair_distance_corr'] < 0.65:
        print(f'  [참고] 쌍거리 상관 {q["pair_distance_corr"]:.2f} — 변형이 크거나 '
              '일부 마커가 어긋났을 수 있습니다.')
    if q['duplicate_src'] or q['duplicate_tgt']:
        print(f'  [경고] 중복 마커: 소스 {q["duplicate_src"]}, 타겟 {q["duplicate_tgt"]}')
    return q


# --------------------------------------------------------------------------
# 대화형 선택 (polyscope)
# --------------------------------------------------------------------------

def render_markers(V_src, F_src, V_tgt, F_tgt, pairs, out_path='markers.png',
                   view='front', size=500, offset_factor=1.35, label=True):
    """마커가 표시된 두 메쉬를 한 장의 이미지로 저장한다.

    클릭 화면을 다시 띄우는 것보다 이쪽이 발표 자료에 넣기 편하다.
    디스플레이가 필요 없다 (render.py 의 소프트웨어 렌더러 사용).
    대응하는 점끼리 같은 색으로 칠해진다.
    """
    from render import (render_mesh, parse_view, save_image, sequence_bounds,
                        _camera_basis)

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    az, el = parse_view(view)
    right, up, fwd = _camera_basis(az, el)

    # 화면 기준 가로로 밀어야 뷰 각도와 무관하게 좌(소스)-우(타겟)가 유지된다.
    # 월드 +x 로 밀면 카메라 방위각에 따라 좌우가 뒤집힌다.
    span = max(float(np.ptp(V_src @ right)), float(np.ptp(V_tgt @ right)))
    Vt = V_tgt - V_tgt.mean(0) + V_src.mean(0) + right * (offset_factor * max(span, 1e-9))

    bounds = sequence_bounds([V_src, Vt])
    img_s = render_mesh(V_src, F_src, az, el, size=size, bounds=bounds,
                        color=(0.55, 0.65, 0.85))
    img_t = render_mesh(Vt, F_tgt, az, el, size=size, bounds=bounds,
                        color=(0.90, 0.70, 0.50))
    img = np.minimum(img_s, img_t)          # 배경이 흰색이라 겹쳐도 안전

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import cm
    except ImportError:
        return save_image(out_path, img)

    def project(P):
        from render import _camera_basis
        right, up, fwd = _camera_basis(az, el)
        c, r = bounds
        Q = P - c
        x = (Q @ right / (r * 1.06) * 0.5 + 0.5) * (size - 1)
        y = (1.0 - (Q @ up / (r * 1.06) * 0.5 + 0.5)) * (size - 1)
        return x, y

    xs, ys = project(V_src[pairs[:, 0]])
    xt, yt = project(Vt[pairs[:, 1]])
    colors = cm.hsv(np.linspace(0, 0.92, max(len(pairs), 1)))

    fig = plt.figure(figsize=(img.shape[1] / 100, img.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis('off')
    for k in range(len(pairs)):
        ax.plot([xs[k], xt[k]], [ys[k], yt[k]], '-', color=colors[k],
                lw=0.6, alpha=0.35)
        ax.plot(xs[k], ys[k], 'o', color=colors[k], ms=5, mec='k', mew=0.4)
        ax.plot(xt[k], yt[k], 'o', color=colors[k], ms=5, mec='k', mew=0.4)
        if label:
            ax.text(xs[k], ys[k] - 8, str(k), fontsize=5, ha='center',
                    color='black')
            ax.text(xt[k], yt[k] - 8, str(k), fontsize=5, ha='center',
                    color='black')
    xa, _ = project(V_src.mean(0)[None])
    xb, _ = project(Vt.mean(0)[None])
    ax.text(float(xa[0]), img.shape[0] - 10, 'source', fontsize=8,
            ha='center', color='#2b4c8c')
    ax.text(float(xb[0]), img.shape[0] - 10, 'target', fontsize=8,
            ha='center', color='#a05a1e')
    ax.set_title(f'{len(pairs)} marker pairs', fontsize=9)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h, w, 4)[..., :3] / 255.0
    plt.close(fig)
    return save_image(out_path, buf)


PICKER_HELP = """
사용법
------
1. 두 메쉬가 나란히 표시됩니다 (소스: 파랑, 타겟: 주황).
2. 소스에서 한 점을 클릭 -> 타겟에서 대응하는 점을 클릭. 이 순서로 반복.
3. 'Save' 버튼을 누르면 마커 파일이 저장됩니다.

요령
----
- 손끝, 발끝, 머리, 어깨, 무릎 같은 말단/관절에 찍으세요.
- 16~32개면 충분합니다. 개수보다 고르게 퍼뜨리는 게 중요합니다.
- 순서는 상관없지만 소스-타겟을 번갈아 찍어야 짝이 맞습니다.
"""


def pick_markers(V_src, F_src, V_tgt, F_tgt, out_path='markers.txt',
                 offset=None, initial=None):
    """polyscope 로 마커를 직접 찍는다. 디스플레이가 필요하다.

    WSL2 는 WSLg 가 있으면 그대로 뜬다. 안 뜨면 X 서버가 필요하다.
    화면을 못 쓰는 환경이면 마커 파일을 손으로 작성하세요 (형식은 모듈 문서 참조).
    """
    try:
        import polyscope as ps
    except ImportError:
        raise ImportError('pip install polyscope 가 필요합니다')

    print(PICKER_HELP)
    if offset is None:
        offset = np.array([1.5 * np.ptp(V_src[:, 0]).max(), 0.0, 0.0])
    Vt_shift = V_tgt + offset

    ps.init()
    ps.set_up_dir('z_up')
    ms = ps.register_surface_mesh('source', V_src, F_src,
                                  color=(0.3, 0.5, 0.9))
    mt = ps.register_surface_mesh('target', Vt_shift, F_tgt,
                                  color=(0.9, 0.6, 0.2))
    # 클릭 결과를 면이 아니라 정점 인덱스로 받는다
    for m in (ms, mt):
        try:
            m.set_selection_mode('vertices_only')
        except Exception:
            pass

    init_pairs = []
    if initial is not None and len(initial):
        init_pairs = [(int(a), int(b)) for a, b in np.asarray(initial).reshape(-1, 2)]
        print(f'  기존 마커 {len(init_pairs)}쌍을 불러왔습니다. 이어서 편집하세요.')
    state = {'pairs': init_pairs, 'pending': None}
    rad = 0.006 * float(np.linalg.norm(np.ptp(V_src, axis=0)))

    def redraw():
        p = state['pairs']
        if p:
            ps.register_point_cloud('markers_src', V_src[[x[0] for x in p]],
                                    radius=rad, color=(1, 0, 0))
            ps.register_point_cloud('markers_tgt', Vt_shift[[x[1] for x in p]],
                                    radius=rad, color=(1, 0, 0))
        if state['pending'] is not None:
            ps.register_point_cloud('pending', V_src[[state['pending']]],
                                    radius=rad * 1.6, color=(0, 1, 0))
        elif ps.has_point_cloud('pending'):
            ps.remove_point_cloud('pending')

    def read_pick():
        """polyscope 2.x: get_selection() 은 PickResult 객체.

        구버전은 (name, index) 튜플이었다. 둘 다 처리한다.
        """
        try:
            r = ps.get_selection()
        except Exception:
            return None, None
        if r is None:
            return None, None
        if isinstance(r, tuple):                     # 구버전
            return (r[0], int(r[1])) if r[0] else (None, None)
        if not getattr(r, 'is_hit', False):          # 2.x
            return None, None
        name = r.structure_name
        return (name, int(r.local_index)) if name else (None, None)

    def callback():
        import polyscope.imgui as psim
        psim.TextUnformatted(f'마커 {len(state["pairs"])}쌍')
        psim.TextUnformatted('타겟(주황)에서 대응점을 클릭하세요'
                             if state['pending'] is not None else
                             '소스(파랑)에서 점을 클릭하세요')
        if psim.Button('마지막 취소'):
            if state['pending'] is not None:
                state['pending'] = None
            elif state['pairs']:
                state['pairs'].pop()
            redraw()
        psim.SameLine()
        if psim.Button('Save'):
            save_markers(out_path, state['pairs'],
                         f'picked interactively, {len(state["pairs"])} pairs')
            print(f'  저장: {out_path} ({len(state["pairs"])}쌍)')

        name, idx = read_pick()
        if name is None:
            return
        # 같은 클릭이 여러 프레임 반복 처리되는 걸 막는다
        if state.get('last') == (name, idx):
            return
        state['last'] = (name, idx)

        if name == 'source':
            state['pending'] = idx
            redraw()
        elif name == 'target' and state['pending'] is not None:
            state['pairs'].append((state['pending'], idx))
            state['pending'] = None
            ps.reset_selection()
            state['last'] = None
            redraw()

    redraw()
    ps.set_user_callback(callback)
    ps.show()
    return np.asarray(state['pairs'], dtype=np.int64).reshape(-1, 2)