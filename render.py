"""
render.py -- 메쉬를 고정 카메라로 렌더링해 한 장의 필름스트립 이미지로 이어붙인다.

디스플레이가 필요 없다. numpy 만으로 z-buffer 래스터라이저를 돌린다
(polyscope 헤드리스는 빌드에 EGL 이 없으면 실패하므로 의존하지 않는다).

논문 그림 용도라 결과물은 무광 음영 + 단일 방향광 + 흰 배경이다.

카메라
-----
azimuth(방위각), elevation(고도각)으로 지정한다. 단위는 도(degree).
    azimuth   0 : +Y 에서 바라봄 (FAUST 인체의 정면)
    elevation 0 : 수평,  양수면 위에서 내려다봄

프리셋:
    'front'  (0, 0)     FAUST 인체 정면
    'side'   (90, 0)
    'top'    (0, 89)
    'diag'   (35, 25)   동물 데이터에 적당한 대각 위
"""
import os
import numpy as np

VIEW_PRESETS = {
    'front': (0.0, -90.0),
    'back': (180.0, 0.0),
    'side': (90.0, 0.0),
    'left': (-90.0, 0.0),
    'top': (0.0, 89.0),
    'diag': (135.0, 25.0),
    'diag_high': (40.0, 45.0),
}


def parse_view(view):
    """'front' 또는 'az,el' 문자열 -> (azimuth, elevation)."""
    if isinstance(view, (tuple, list)):
        return float(view[0]), float(view[1])
    v = str(view).strip().lower()
    if v in VIEW_PRESETS:
        return VIEW_PRESETS[v]
    parts = v.replace(':', ',').split(',')
    if len(parts) == 2:
        return float(parts[0]), float(parts[1])
    raise ValueError(
        f"뷰를 해석할 수 없습니다: {view!r}. "
        f"프리셋 {sorted(VIEW_PRESETS)} 또는 'az,el' 형식")


def _camera_basis(azimuth, elevation, up_axis=2):
    """카메라의 (right, up, forward) 정규직교 기저.

    up_axis=2 (Z-up) 기준. azimuth 는 up 축 둘레 회전, elevation 은 올려보기.
    """
    az, el = np.radians(azimuth), np.radians(elevation)
    # 시선 방향(카메라 -> 물체)
    d = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    if up_axis == 1:                       # Y-up 데이터
        d = d[[0, 2, 1]]
    d = d / np.linalg.norm(d)
    world_up = np.zeros(3)
    world_up[up_axis] = 1.0
    if abs(float(d @ world_up)) > 0.999:   # 정수리에서 내려다보는 경우
        world_up = np.array([0.0, 1.0, 0.0]) if up_axis != 1 else np.array([0.0, 0.0, 1.0])
    right = np.cross(d, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return right, up, d


def render_mesh(V, F, azimuth=0.0, elevation=0.0, size=400, bounds=None,
                up_axis=2, bg=(1.0, 1.0, 1.0), color=(0.62, 0.70, 0.85),
                light=(0.3, 0.4, 0.85), ambient=0.35, supersample=2,
                margin=1.06, smooth=True):
    """메쉬 한 장을 렌더링해 (size, size, 3) float RGB [0,1] 로 돌려준다.

    bounds : (center, radius). 여러 프레임에 같은 값을 주면 카메라가 고정되어
             프레임 간 크기와 위치가 흔들리지 않는다. None 이면 이 메쉬로 계산.
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    S = int(size * max(1, supersample))

    if bounds is None:
        lo, hi = V.min(0), V.max(0)
        center = 0.5 * (lo + hi)
        radius = 0.5 * float(np.linalg.norm(hi - lo))
    else:
        center, radius = bounds
        center = np.asarray(center, dtype=np.float64)
        radius = float(radius)
    radius = max(radius, 1e-9) * margin

    right, up, fwd = _camera_basis(azimuth, elevation, up_axis)
    P = V - center
    x = P @ right
    y = P @ up
    z = P @ fwd                                    # 클수록 멀다

    # 정사영. 프레임 간 비교가 목적이므로 원근 왜곡을 넣지 않는다.
    px = (x / radius * 0.5 + 0.5) * (S - 1)
    py = (1.0 - (y / radius * 0.5 + 0.5)) * (S - 1)

    # 음영 (정점 법선 -> 부드럽게, 아니면 면 법선)
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-15)
    if smooth:
        vn = np.zeros_like(V)
        w = fl                                      # 면적 가중
        for k in range(3):
            np.add.at(vn, F[:, k], fn * w)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-15)
        nrm = vn
    else:
        nrm = None

    L = np.asarray(light, dtype=np.float64)
    L = L / np.linalg.norm(L)
    Lc = np.array([L @ right, L @ up, -(L @ fwd)])  # 카메라 공간 광원

    img = np.empty((S, S, 3), dtype=np.float64)
    img[:] = np.asarray(bg, dtype=np.float64)
    zbuf = np.full((S, S), np.inf)
    base = np.asarray(color, dtype=np.float64)

    # 뒷면 제거: 카메라 공간에서 앞을 향하는 면만
    facing = -(fn @ fwd)
    vis = np.where(facing > 0)[0]
    # 먼 것부터 그리면 z-buffer 충돌이 줄어든다
    zc = z[F[vis]].mean(axis=1)
    vis = vis[np.argsort(-zc)]

    def shade(n_cam):
        d = np.clip(n_cam @ Lc if n_cam.ndim == 1 else n_cam @ Lc, 0.0, 1.0)
        return np.clip(ambient + (1.0 - ambient) * d, 0.0, 1.0)

    for f in vis:
        i0, i1, i2 = F[f]
        ax, ay, az_ = px[i0], py[i0], z[i0]
        bx, by, bz = px[i1], py[i1], z[i1]
        cx, cy, cz = px[i2], py[i2], z[i2]

        x0 = max(int(np.floor(min(ax, bx, cx))), 0)
        x1 = min(int(np.ceil(max(ax, bx, cx))) + 1, S)
        y0 = max(int(np.floor(min(ay, by, cy))), 0)
        y1 = min(int(np.ceil(max(ay, by, cy))) + 1, S)
        if x0 >= x1 or y0 >= y1:
            continue

        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(det) < 1e-12:
            continue

        ys, xs = np.mgrid[y0:y1, x0:x1]
        pxs = xs + 0.5
        pys = ys + 0.5
        w1 = ((pxs - ax) * (cy - ay) - (cx - ax) * (pys - ay)) / det
        w2 = ((bx - ax) * (pys - ay) - (pxs - ax) * (by - ay)) / det
        w0 = 1.0 - w1 - w2
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue

        zz = w0 * az_ + w1 * bz + w2 * cz
        sub = zbuf[y0:y1, x0:x1]
        hit = inside & (zz < sub)
        if not hit.any():
            continue
        sub[hit] = zz[hit]

        if smooth:
            n = (w0[..., None] * nrm[i0] + w1[..., None] * nrm[i1]
                 + w2[..., None] * nrm[i2])
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-15)
            n_cam = np.stack([n @ right, n @ up, -(n @ fwd)], axis=-1)
            sh = np.clip(ambient + (1.0 - ambient)
                         * np.clip(n_cam @ Lc, 0, 1), 0, 1)[hit]
        else:
            n = fn[f]
            n_cam = np.array([n @ right, n @ up, -(n @ fwd)])
            sh = np.clip(ambient + (1.0 - ambient)
                         * np.clip(float(n_cam @ Lc), 0, 1), 0, 1)

        tile = img[y0:y1, x0:x1]
        tile[hit] = base * np.asarray(sh).reshape(-1, 1) \
            if np.ndim(sh) else base * sh

    if supersample > 1:
        k = supersample
        img = img.reshape(size, k, size, k, 3).mean(axis=(1, 3))
    return np.clip(img, 0.0, 1.0)


def sequence_bounds(frames, margin=1.0):
    """모든 프레임을 감싸는 (center, radius). 카메라 고정용."""
    lo = np.min([V.min(0) for V in frames], axis=0)
    hi = np.max([V.max(0) for V in frames], axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.5 * float(np.linalg.norm(hi - lo)) * margin
    return center, radius


def filmstrip(frames, F, view='front', size=400, gap=8, cols=None,
              labels=None, bg=(1.0, 1.0, 1.0), **kw):
    """여러 프레임을 렌더링해 한 장으로 이어붙인다.

    카메라와 스케일은 전 프레임에 동일하게 고정된다.
    cols 를 주면 여러 줄로 배치한다.
    """
    az, el = parse_view(view)
    bounds = sequence_bounds(frames)
    imgs = [render_mesh(V, F, az, el, size=size, bounds=bounds, bg=bg, **kw)
            for V in frames]

    n = len(imgs)
    cols = n if not cols else min(cols, n)
    rows = int(np.ceil(n / cols))
    H = rows * size + (rows - 1) * gap
    W = cols * size + (cols - 1) * gap
    out = np.empty((H, W, 3), dtype=np.float64)
    out[:] = np.asarray(bg, dtype=np.float64)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        y, x = r * (size + gap), c * (size + gap)
        out[y:y + size, x:x + size] = im

    if labels:
        out = _draw_labels(out, labels, size, gap, cols)
    return np.clip(out, 0, 1)


def _draw_labels(img, labels, size, gap, cols):
    """각 칸 아래에 t 값을 찍는다. matplotlib 이 있을 때만."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return img
    H, W = img.shape[:2]
    band = max(18, size // 14)
    rows = int(np.ceil(len(labels) / cols))
    canvas = np.ones((H + rows * band, W, 3))
    for r in range(rows):
        y = r * (size + gap)
        canvas[y + r * band:y + r * band + size] = img[y:y + size]
    fig = plt.figure(figsize=(W / 100, canvas.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(canvas); ax.axis('off')
    for i, lab in enumerate(labels):
        r, c = divmod(i, cols)
        cx = c * (size + gap) + size / 2
        cy = r * (size + gap + band) + size + band * 0.72
        ax.text(cx, cy, str(lab), ha='center', va='center',
                fontsize=max(7, size // 40), color='black')
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h, w, 4)[..., :3] / 255.0
    plt.close(fig)
    return buf


def comparison_strip(rows, F, view='front', size=300, gap=8, row_labels=None,
                     col_labels=None, bg=(1.0, 1.0, 1.0),
                     row_colors=None, **kw):
    """여러 방법을 행으로 쌓아 비교 그림을 만든다 (논문 그림용).

    rows       : [[프레임,...], [프레임,...]]  예) [회전보간, 선형보간]
    row_colors : 행마다 다른 색. 기본은 제안 방법 파랑 / 베이스라인 주황.

    카메라와 스케일은 모든 행/열에 동일하게 고정된다.
    """
    az, el = parse_view(view)
    bounds = sequence_bounds([V for r in rows for V in r])
    if row_colors is None:
        palette = [(0.62, 0.70, 0.85), (0.90, 0.68, 0.45),
                   (0.68, 0.85, 0.68), (0.85, 0.68, 0.85)]
        row_colors = [palette[i % len(palette)] for i in range(len(rows))]

    grid = [[render_mesh(V, F, az, el, size=size, bounds=bounds, bg=bg,
                         color=row_colors[r], **kw) for V in rows[r]]
            for r in range(len(rows))]

    nr, nc = len(grid), max(len(g) for g in grid)
    lab_w = size // 3 if row_labels else 0
    H = nr * size + (nr - 1) * gap
    W = lab_w + nc * size + (nc - 1) * gap
    out = np.empty((H, W, 3), dtype=np.float64)
    out[:] = np.asarray(bg, dtype=np.float64)
    for r, g in enumerate(grid):
        for c, im in enumerate(g):
            y, x = r * (size + gap), lab_w + c * (size + gap)
            out[y:y + size, x:x + size] = im

    if row_labels or col_labels:
        out = _annotate(out, row_labels, col_labels, size, gap, lab_w, nr, nc)
    return np.clip(out, 0, 1)


def _annotate(img, row_labels, col_labels, size, gap, lab_w, nr, nc):
    """행 이름(왼쪽)과 열 이름(아래)을 얹는다. matplotlib 필요."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return img
    H, W = img.shape[:2]
    band = max(20, size // 12) if col_labels else 0
    canvas = np.ones((H + band, W, 3))
    canvas[:H] = img
    fig = plt.figure(figsize=(W / 100, canvas.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(canvas); ax.axis('off')
    fs = max(8, size // 26)
    if row_labels:
        for r, lab in enumerate(row_labels):
            ax.text(lab_w * 0.5, r * (size + gap) + size / 2, str(lab),
                    ha='center', va='center', fontsize=fs, rotation=90)
    if col_labels:
        for c, lab in enumerate(col_labels):
            ax.text(lab_w + c * (size + gap) + size / 2, H + band * 0.6,
                    str(lab), ha='center', va='center', fontsize=fs)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h, w, 4)[..., :3] / 255.0
    plt.close(fig)
    return buf


def save_image(path, img):
    """PNG 저장. matplotlib 없으면 PPM 으로 폴백."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.image as mpimg
        mpimg.imsave(path, arr)
        return path
    except ImportError:
        pass
    alt = os.path.splitext(path)[0] + '.ppm'
    with open(alt, 'wb') as fh:
        fh.write(b'P6\n%d %d\n255\n' % (arr.shape[1], arr.shape[0]))
        fh.write(arr.tobytes())
    return alt


def save_gif(path, frames, F, view='front', size=400, fps=12, pingpong=True,
             bg=(1.0, 1.0, 1.0), **kw):
    """보간 시퀀스를 애니메이션 GIF 로 저장한다. 공유용으로 가장 편하다.

    pingpong=True 면 0->1->0 으로 왕복해 끊김 없이 반복된다.
    """
    from PIL import Image
    az, el = parse_view(view)
    bounds = sequence_bounds(frames)
    imgs = [render_mesh(V, F, az, el, size=size, bounds=bounds, bg=bg, **kw)
            for V in frames]
    if pingpong and len(imgs) > 2:
        imgs = imgs + imgs[-2:0:-1]
    pil = [Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8))
           for im in imgs]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    pil[0].save(path, save_all=True, append_images=pil[1:],
                duration=int(1000 / max(fps, 1)), loop=0, optimize=True)
    return path


def pick_frames(seq, k=6):
    """시퀀스에서 k장을 균등 간격으로 뽑는다 (양 끝 포함)."""
    if k >= len(seq):
        return list(range(len(seq)))
    return list(np.linspace(0, len(seq) - 1, k).astype(int))