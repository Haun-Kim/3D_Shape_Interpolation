import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist


def save_markers(path, pairs, comment=""):
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write("# source_vertex_index  target_vertex_index\n")
        if comment:
            for line in str(comment).splitlines():
                fh.write(f"# {line}\n")
        for a, b in pairs:
            fh.write(f"{a} {b}\n")
    return path


def load_markers(path, V_src, V_tgt):
    path = os.path.expanduser(str(path))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Marker file not found: {path}")

    pairs, snapped = [], 0
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        tok = line.replace(",", " ").split()
        if len(tok) == 2:
            a, b = int(tok[0]), int(tok[1])
            if not (0 <= a < len(V_src)):
                raise ValueError(f"{path}:{lineno} Source index {a} is outside 0-{len(V_src) - 1}")
            if not (0 <= b < len(V_tgt)):
                raise ValueError(f"{path}:{lineno} Target index {b} is outside 0-{len(V_tgt) - 1}")
            pairs.append((a, b))
        elif len(tok) == 6:
            p = np.array(tok[:3], dtype=np.float64)
            q = np.array(tok[3:], dtype=np.float64)
            a = int(np.argmin(np.linalg.norm(V_src - p, axis=1)))
            b = int(np.argmin(np.linalg.norm(V_tgt - q, axis=1)))
            pairs.append((a, b))
            snapped += 1
        else:
            raise ValueError(
                f"{path}:{lineno} Expected 2 indices or 6 coordinates; got {len(tok)} tokens "
                f"in line: {line}"
            )

    if not pairs:
        raise ValueError(f"{path}: no markers found")
    out = np.asarray(pairs, dtype=np.int64)
    if snapped:
        print(f"  Snapped {snapped} of {len(out)} markers to vertices")
    return out


def marker_quality(V_src, V_tgt, pairs):
    A, B = V_src[pairs[:, 0]], V_tgt[pairs[:, 1]]
    sa = np.linalg.norm(np.ptp(V_src, axis=0))

    def spread(P, scale):
        if len(P) < 2:
            return 0.0
        d = np.linalg.norm(P[:, None] - P[None], axis=2)
        np.fill_diagonal(d, np.inf)
        return float(d.min(axis=1).mean() / scale)

    da, db = pdist(A), pdist(B)
    corr = float(np.corrcoef(da, db)[0, 1]) if len(A) > 2 else 1.0

    return {
        "count": len(pairs),
        "spread": spread(A, sa),
        "pair_distance_corr": corr,
        "duplicate_src": int(len(pairs) - len(np.unique(pairs[:, 0]))),
        "duplicate_tgt": int(len(pairs) - len(np.unique(pairs[:, 1]))),
    }


def report_markers(V_src, V_tgt, pairs):
    q = marker_quality(V_src, V_tgt, pairs)
    print(
        f"  Markers: {q['count']}  spread {q['spread']:.3f}  "
        f"pair-distance correlation {q['pair_distance_corr']:.3f}"
    )
    if q["count"] < 8:
        print("  Warning: too few markers; at least 16 are recommended")
    if q["spread"] < 0.05:
        print("  Warning: markers are clustered; spread them across extremities")

    if q["pair_distance_corr"] < 0.5:
        print(
            f"  Warning: pair-distance correlation {q['pair_distance_corr']:.2f}; "
            "marker pairs may be incorrect"
        )
    elif q["pair_distance_corr"] < 0.65:
        print(
            f"  Note: pair-distance correlation {q['pair_distance_corr']:.2f}; "
            "deformation may be large or some markers may be misplaced"
        )
    if q["duplicate_src"] or q["duplicate_tgt"]:
        print(
            f"  Warning: duplicate markers: source {q['duplicate_src']}, target {q['duplicate_tgt']}"
        )
    return q


def render_markers(
    V_src,
    F_src,
    V_tgt,
    F_tgt,
    pairs,
    out_path="markers.png",
    view="front",
    size=500,
    offset_factor=1.35,
    label=True,
):
    from ..visualization import parse_view, render_mesh, save_image, sequence_bounds
    from ..visualization.renderer import _camera_basis

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    az, el = parse_view(view)
    right, up, fwd = _camera_basis(az, el)

    span = max(float(np.ptp(V_src @ right)), float(np.ptp(V_tgt @ right)))
    Vt = V_tgt - V_tgt.mean(0) + V_src.mean(0) + right * (offset_factor * max(span, 1e-9))

    bounds = sequence_bounds([V_src, Vt])
    img_s = render_mesh(V_src, F_src, az, el, size=size, bounds=bounds, color=(0.55, 0.65, 0.85))
    img_t = render_mesh(Vt, F_tgt, az, el, size=size, bounds=bounds, color=(0.90, 0.70, 0.50))
    img = np.minimum(img_s, img_t)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    def project(P):
        from ..visualization.renderer import _camera_basis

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
    ax.axis("off")
    for k in range(len(pairs)):
        ax.plot([xs[k], xt[k]], [ys[k], yt[k]], "-", color=colors[k], lw=0.6, alpha=0.35)
        ax.plot(xs[k], ys[k], "o", color=colors[k], ms=5, mec="k", mew=0.4)
        ax.plot(xt[k], yt[k], "o", color=colors[k], ms=5, mec="k", mew=0.4)
        if label:
            ax.text(xs[k], ys[k] - 8, str(k), fontsize=5, ha="center", color="black")
            ax.text(xt[k], yt[k] - 8, str(k), fontsize=5, ha="center", color="black")
    xa, _ = project(V_src.mean(0)[None])
    xb, _ = project(Vt.mean(0)[None])
    ax.text(float(xa[0]), img.shape[0] - 10, "source", fontsize=8, ha="center", color="#2b4c8c")
    ax.text(float(xb[0]), img.shape[0] - 10, "target", fontsize=8, ha="center", color="#a05a1e")
    ax.set_title(f"{len(pairs)} marker pairs", fontsize=9)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h, w, 4)[..., :3] / 255.0
    plt.close(fig)
    return save_image(out_path, buf)


def pick_markers(V_src, F_src, V_tgt, F_tgt, out_path="markers.txt", offset=None, initial=None):
    import polyscope as ps

    print("Select a source vertex, then its target match. Use Save to write the pairs.")
    if offset is None:
        offset = np.array([1.5 * np.ptp(V_src[:, 0]).max(), 0.0, 0.0])
    Vt_shift = V_tgt + offset

    ps.init()
    ps.set_up_dir("z_up")
    ms = ps.register_surface_mesh("source", V_src, F_src, color=(0.3, 0.5, 0.9))
    mt = ps.register_surface_mesh("target", Vt_shift, F_tgt, color=(0.9, 0.6, 0.2))

    for m in (ms, mt):
        if hasattr(m, "set_selection_mode"):
            m.set_selection_mode("vertices_only")

    init_pairs = []
    if initial is not None and len(initial):
        init_pairs = [(int(a), int(b)) for a, b in np.asarray(initial).reshape(-1, 2)]
        print(f"  Loaded {len(init_pairs)} marker pairs for editing")
    state = {"pairs": init_pairs, "pending": None}
    rad = 0.006 * float(np.linalg.norm(np.ptp(V_src, axis=0)))

    def redraw():
        p = state["pairs"]
        if p:
            ps.register_point_cloud(
                "markers_src", V_src[[x[0] for x in p]], radius=rad, color=(1, 0, 0)
            )
            ps.register_point_cloud(
                "markers_tgt", Vt_shift[[x[1] for x in p]], radius=rad, color=(1, 0, 0)
            )
        if state["pending"] is not None:
            ps.register_point_cloud(
                "pending", V_src[[state["pending"]]], radius=rad * 1.6, color=(0, 1, 0)
            )
        elif ps.has_point_cloud("pending"):
            ps.remove_point_cloud("pending")

    def read_pick():
        r = ps.get_selection()
        if r is None:
            return None, None
        if isinstance(r, tuple):
            return (r[0], int(r[1])) if r[0] else (None, None)
        if not getattr(r, "is_hit", False):  # 2.x
            return None, None
        name = r.structure_name
        return (name, int(r.local_index)) if name else (None, None)

    def callback():
        import polyscope.imgui as psim

        psim.TextUnformatted(f"{len(state['pairs'])} marker pairs")
        psim.TextUnformatted(
            "Select the matching target vertex (orange)"
            if state["pending"] is not None
            else "Select a source vertex (blue)"
        )
        if psim.Button("Undo last"):
            if state["pending"] is not None:
                state["pending"] = None
            elif state["pairs"]:
                state["pairs"].pop()
            redraw()
        psim.SameLine()
        if psim.Button("Save"):
            save_markers(
                out_path, state["pairs"], f"picked interactively, {len(state['pairs'])} pairs"
            )
            print(f"  Saved: {out_path} ({len(state['pairs'])} pairs)")

        name, idx = read_pick()
        if name is None:
            return

        if state.get("last") == (name, idx):
            return
        state["last"] = (name, idx)

        if name == "source":
            state["pending"] = idx
            redraw()
        elif name == "target" and state["pending"] is not None:
            state["pairs"].append((state["pending"], idx))
            state["pending"] = None
            ps.reset_selection()
            state["last"] = None
            redraw()

    redraw()
    ps.set_user_callback(callback)
    ps.show()
    return np.asarray(state["pairs"], dtype=np.int64).reshape(-1, 2)
