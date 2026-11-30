import numpy as np

from ..metrics import arap_energy, area_ratio, flipped_faces, singular_values


def evaluate(interp, F, V0, n):
    rows = []
    for t in np.linspace(0, 1, n):
        Xr = interp(t)
        svr = singular_values(V0, F, Xr)[:, :2]
        rows.append(
            dict(
                t=float(t),
                area_rot=area_ratio(F, Xr, V0),
                min_sv_rot=float(svr[:, 1].min()),
                arap_rot=arap_energy(V0, F, Xr),
                flip_rot=flipped_faces(V0, F, Xr),
            )
        )
    return rows


def ground_truth_error(interp, gt):
    T = len(gt) - 1
    out = []
    for k in range(1, T):
        t, ref = k / T, gt[k]
        X = interp(t)
        e = np.linalg.norm((X - X.mean(0)) - (ref - ref.mean(0)), axis=1)
        out.append((t, float(e.mean()), float(e.max())))
    return out


def plot(rows, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["t"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (key, title) in zip(
        ax,
        [
            ("area_rot", "Surface area ratio"),
            ("min_sv_rot", "Min singular value (compression)"),
            ("arap_rot", "ARAP energy"),
        ],
        strict=True,
    ):
        a.plot(t, [r[key] for r in rows], "o-", label="rotation interp.", lw=2)
        a.set_title(title)
        a.set_xlabel("t")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0].axhline(1.0, color="gray", ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
