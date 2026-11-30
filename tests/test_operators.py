import numpy as np
import pytest

from meshinterp.datasets import make_cylinder, make_icosphere, twist
from meshinterp.interpolation.operators import gradient_operator, hat_gradients


def _meshes():
    rng = np.random.default_rng(7)
    V, F = make_icosphere(subdiv=2)
    yield V, F
    yield V + rng.normal(scale=0.02, size=V.shape), F
    V, F = make_cylinder()
    yield twist(V, angle_per_unit=0.8), F


@pytest.mark.parametrize("index", range(3))
def test_gradient_of_linear_field_is_tangential_projection(index):
    V, F = list(_meshes())[index]
    a = np.array([0.3, -1.2, 0.7])
    G, _, area = gradient_operator(V, F)
    grad = (G @ (V @ a)).reshape(3, len(F)).T
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    expected = a - (n @ a)[:, None] * n
    assert np.abs(grad - expected).max() < 1e-10
    assert np.allclose(area, 0.5 * np.linalg.norm(np.cross(*_edges(V, F)), axis=1))


def _edges(V, F):
    return V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]


def test_constant_field_has_zero_gradient_and_layout():
    V, F = make_icosphere(subdiv=2)
    G, D, area = gradient_operator(V, F)
    assert G.shape == (3 * len(F), len(V)) and D.shape == (3 * len(F), 3 * len(F))
    assert G.nnz == 9 * len(F)
    assert np.abs(G @ np.ones(len(V))).max() < 1e-12
    assert np.allclose(D.diagonal(), np.tile(area, 3))


def test_zero_area_triangle_is_rejected():
    V = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    with pytest.raises(ValueError, match="zero-area"):
        hat_gradients(V, np.array([[0, 1, 2]]))


def test_matches_libigl_when_installed():
    igl = pytest.importorskip("igl")
    for V, F in _meshes():
        V = np.ascontiguousarray(V, dtype=np.float64)
        F32 = np.ascontiguousarray(F, dtype=np.int32)
        G, _, area = gradient_operator(V, F)
        G_igl = igl.grad(V, F32).tocsr()
        scale = abs(G_igl).max()
        assert abs(G - G_igl).max() / scale < 1e-12
        assert np.abs(area - igl.doublearea(V, F32) / 2).max() / area.max() < 1e-12
