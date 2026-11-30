import numpy as np


def make_icosphere(subdiv=3):
    t = (1.0 + 5.0**0.5) / 2.0
    V = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=np.float64,
    )
    F = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )

    for _ in range(subdiv):
        V, F = _subdivide(V, F)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, F


def _subdivide(V, F):
    cache, new_V = {}, list(V)

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            cache[key] = len(new_V)
            new_V.append((V[a] + V[b]) / 2.0)
        return cache[key]

    new_F = []
    for a, b, c in F:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_F += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return np.asarray(new_V, dtype=np.float64), np.asarray(new_F, dtype=np.int32)


def make_blob(subdiv=4, seed=0, amp=0.35, n_bumps=7):
    V, F = make_icosphere(subdiv)
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_bumps, 3))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    widths = rng.uniform(0.25, 0.6, n_bumps)
    amps = rng.uniform(0.5, 1.0, n_bumps) * amp
    r = np.ones(len(V))
    for c, w, a in zip(centers, widths, amps, strict=True):
        r += a * np.exp(-(((1.0 - V @ c) / w) ** 2))
    return V * r[:, None], F


def make_cylinder(n_theta=32, n_z=24, radius=0.25, height=2.0):
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(-height / 2, height / 2, n_z)
    V = np.array(
        [[radius * np.cos(t), radius * np.sin(t), z] for z in zs for t in th], dtype=np.float64
    )
    F = []
    for i in range(n_z - 1):
        for j in range(n_theta):
            a = i * n_theta + j
            b = i * n_theta + (j + 1) % n_theta
            F += [[a, b, a + n_theta], [b, b + n_theta, a + n_theta]]
    return V, np.asarray(F, dtype=np.int32)


def bend(V, curvature=1.2, axis=2, bend_axis=0):
    V = V.copy()
    r = 1.0 / curvature
    x, z = V[:, bend_axis].copy(), V[:, axis].copy()
    theta = z / r
    V[:, bend_axis] = r - (r - x) * np.cos(theta)
    V[:, axis] = (r - x) * np.sin(theta)
    return V


def twist(V, angle_per_unit=2.0, axis=2):
    V = V.copy()
    ax = [0, 1, 2]
    ax.remove(axis)
    i, j = ax
    th = angle_per_unit * V[:, axis]
    ci, si = np.cos(th), np.sin(th)
    vi, vj = V[:, i].copy(), V[:, j].copy()
    V[:, i] = ci * vi - si * vj
    V[:, j] = si * vi + ci * vj
    return V
