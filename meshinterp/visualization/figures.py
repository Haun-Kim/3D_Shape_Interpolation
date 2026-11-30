import numpy as np

from .renderer import parse_view, render_mesh, sequence_bounds


def filmstrip(
    frames, F, view="front", size=400, gap=8, cols=None, labels=None, bg=(1.0, 1.0, 1.0), **kw
):
    az, el = parse_view(view)
    bounds = sequence_bounds(frames)
    imgs = [render_mesh(V, F, az, el, size=size, bounds=bounds, bg=bg, **kw) for V in frames]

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
        out[y : y + size, x : x + size] = im

    if labels:
        out = _draw_labels(out, labels, size, gap, cols)
    return np.clip(out, 0, 1)


def _draw_labels(img, labels, size, gap, cols):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = img.shape[:2]
    band = max(18, size // 14)
    rows = int(np.ceil(len(labels) / cols))
    canvas = np.ones((H + rows * band, W, 3))
    for r in range(rows):
        y = r * (size + gap)
        canvas[y + r * band : y + r * band + size] = img[y : y + size]
    fig = plt.figure(figsize=(W / 100, canvas.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas)
    ax.axis("off")
    for i, lab in enumerate(labels):
        r, c = divmod(i, cols)
        cx = c * (size + gap) + size / 2
        cy = r * (size + gap + band) + size + band * 0.72
        ax.text(
            cx, cy, str(lab), ha="center", va="center", fontsize=max(7, size // 40), color="black"
        )
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h, w, 4)[..., :3] / 255.0
    plt.close(fig)
    return buf


def comparison_strip(
    rows,
    F,
    view="front",
    size=300,
    gap=8,
    row_labels=None,
    col_labels=None,
    bg=(1.0, 1.0, 1.0),
    row_colors=None,
    **kw,
):
    az, el = parse_view(view)
    bounds = sequence_bounds([V for r in rows for V in r])
    if row_colors is None:
        palette = [(0.62, 0.70, 0.85), (0.90, 0.68, 0.45), (0.68, 0.85, 0.68), (0.85, 0.68, 0.85)]
        row_colors = [palette[i % len(palette)] for i in range(len(rows))]

    grid = [
        [
            render_mesh(V, F, az, el, size=size, bounds=bounds, bg=bg, color=row_colors[r], **kw)
            for V in rows[r]
        ]
        for r in range(len(rows))
    ]

    nr, nc = len(grid), max(len(g) for g in grid)
    lab_w = size // 3 if row_labels else 0
    H = nr * size + (nr - 1) * gap
    W = lab_w + nc * size + (nc - 1) * gap
    out = np.empty((H, W, 3), dtype=np.float64)
    out[:] = np.asarray(bg, dtype=np.float64)
    for r, g in enumerate(grid):
        for c, im in enumerate(g):
            y, x = r * (size + gap), lab_w + c * (size + gap)
            out[y : y + size, x : x + size] = im

    if row_labels or col_labels:
        out = _annotate(out, row_labels, col_labels, size, gap, lab_w, nr, nc)
    return np.clip(out, 0, 1)


def _annotate(img, row_labels, col_labels, size, gap, lab_w, nr, nc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = img.shape[:2]
    band = max(20, size // 12) if col_labels else 0
    canvas = np.ones((H + band, W, 3))
    canvas[:H] = img
    fig = plt.figure(figsize=(W / 100, canvas.shape[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas)
    ax.axis("off")
    fs = max(8, size // 26)
    if row_labels:
        for r, lab in enumerate(row_labels):
            ax.text(
                lab_w * 0.5,
                r * (size + gap) + size / 2,
                str(lab),
                ha="center",
                va="center",
                fontsize=fs,
                rotation=90,
            )
    if col_labels:
        for c, lab in enumerate(col_labels):
            ax.text(
                lab_w + c * (size + gap) + size / 2,
                H + band * 0.6,
                str(lab),
                ha="center",
                va="center",
                fontsize=fs,
            )
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h, w, 4)[..., :3] / 255.0
    plt.close(fig)
    return buf


def pick_frames(seq, k=6):
    if k >= len(seq):
        return list(range(len(seq)))
    return list(np.linspace(0, len(seq) - 1, k).astype(int))
