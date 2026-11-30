import numpy as np

VIEW_PRESETS = {
    "front": (0.0, -90.0),
    "back": (180.0, 0.0),
    "side": (90.0, 0.0),
    "left": (-90.0, 0.0),
    "top": (0.0, 89.0),
    "diag": (135.0, 25.0),
    "diag_high": (40.0, 45.0),
}


def parse_view(view):
    if isinstance(view, (tuple, list)):
        return float(view[0]), float(view[1])
    v = str(view).strip().lower()
    if v in VIEW_PRESETS:
        return VIEW_PRESETS[v]
    parts = v.replace(":", ",").split(",")
    if len(parts) == 2:
        return float(parts[0]), float(parts[1])
    raise ValueError(f"Invalid view {view!r}; use a preset {sorted(VIEW_PRESETS)} or 'az,el'")


def _camera_basis(azimuth, elevation, up_axis=2):
    az, el = np.radians(azimuth), np.radians(elevation)

    d = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    if up_axis == 1:
        d = d[[0, 2, 1]]
    d = d / np.linalg.norm(d)
    world_up = np.zeros(3)
    world_up[up_axis] = 1.0
    if abs(float(d @ world_up)) > 0.999:
        world_up = np.array([0.0, 1.0, 0.0]) if up_axis != 1 else np.array([0.0, 0.0, 1.0])
    right = np.cross(d, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return right, up, d


def render_mesh(
    V,
    F,
    azimuth=0.0,
    elevation=0.0,
    size=400,
    bounds=None,
    up_axis=2,
    bg=(1.0, 1.0, 1.0),
    color=(0.62, 0.70, 0.85),
    light=(-0.35, 0.45, 1.0),
    ambient=0.6,
    supersample=2,
    margin=1.06,
    smooth=True,
):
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
    z = P @ fwd

    px = (x / radius * 0.5 + 0.5) * (S - 1)
    py = (1.0 - (y / radius * 0.5 + 0.5)) * (S - 1)

    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-15)
    if smooth:
        vn = np.zeros_like(V)
        w = fl
        for k in range(3):
            np.add.at(vn, F[:, k], fn * w)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-15)
        nrm = vn
    else:
        nrm = None

    L = np.asarray(light, dtype=np.float64)
    L = L / np.linalg.norm(L)

    img = np.empty((S, S, 3), dtype=np.float64)
    img[:] = np.asarray(bg, dtype=np.float64)
    zbuf = np.full((S, S), np.inf)
    base = np.asarray(color, dtype=np.float64)

    facing = -(fn @ fwd)
    vis = np.where(facing > 0)[0]

    zc = z[F[vis]].mean(axis=1)
    vis = vis[np.argsort(-zc)]

    def shade(n_cam):

        key = np.clip(n_cam @ L, 0.0, 1.0)
        fill = np.clip(n_cam[..., 2], 0.0, 1.0)
        diffuse = 0.75 * key + 0.25 * fill
        return np.clip(ambient + (1.0 - ambient) * diffuse, 0.0, 1.0)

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
            n = w0[..., None] * nrm[i0] + w1[..., None] * nrm[i1] + w2[..., None] * nrm[i2]
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-15)
            n_cam = np.stack([n @ right, n @ up, -(n @ fwd)], axis=-1)
            sh = shade(n_cam)[hit]
        else:
            n = fn[f]
            n_cam = np.array([n @ right, n @ up, -(n @ fwd)])
            sh = shade(n_cam)

        tile = img[y0:y1, x0:x1]
        tile[hit] = base * np.asarray(sh).reshape(-1, 1) if np.ndim(sh) else base * sh

    if supersample > 1:
        k = supersample
        img = img.reshape(size, k, size, k, 3).mean(axis=(1, 3))
    return np.clip(img, 0.0, 1.0)


def sequence_bounds(frames, margin=1.0):
    lo = np.min([V.min(0) for V in frames], axis=0)
    hi = np.max([V.max(0) for V in frames], axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.5 * float(np.linalg.norm(hi - lo)) * margin
    return center, radius
