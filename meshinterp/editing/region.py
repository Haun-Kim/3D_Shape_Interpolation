import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


class RegionSelection:
    def __init__(self, pair, weights=None):
        self.pair = pair
        self.weights = np.array(
            np.zeros(len(pair.source)) if weights is None else weights,
            dtype=np.float64,
            copy=True,
        )
        if (
            self.weights.shape != (len(pair.source),)
            or not np.isfinite(self.weights).all()
            or np.any(self.weights < 0)
            or np.any(self.weights > 1)
        ):
            raise ValueError("Region weights must contain one finite value in [0, 1] per vertex")
        self.handles = {}
        self.history = []
        faces = pair.faces
        edges = np.unique(
            np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
            axis=0,
        )
        lengths = np.linalg.norm(pair.source[edges[:, 0]] - pair.source[edges[:, 1]], axis=1)
        self.graph = coo_matrix(
            (np.tile(lengths, 2), (edges.T.ravel(), edges[:, ::-1].T.ravel())),
            shape=(len(pair.source), len(pair.source)),
        ).tocsr()

    @classmethod
    def from_axis(cls, pair, axis, start=0.5, end=0.75):
        if axis not in ("x", "y", "z"):
            raise ValueError("Region axis must be x, y, or z")
        if not np.isfinite([start, end]).all() or not 0 <= start <= 1 or not 0 <= end <= 1:
            raise ValueError("Region range must contain two finite values in [0, 1]")
        if start == end:
            raise ValueError("Region range endpoints must differ to define a transition")
        coordinates = pair.source[:, "xyz".index(axis)]
        extent = np.ptp(coordinates)
        if extent == 0:
            raise ValueError("Source mesh has no extent along the region axis")
        normalized = (coordinates - coordinates.min()) / extent
        weights = np.clip((normalized - start) / (end - start), 0, 1)
        return cls(pair, weights**2 * (3 - 2 * weights))

    @property
    def handle_vertices(self):
        return np.array(sorted(self.handles), dtype=np.int64)

    @property
    def handle_targets(self):
        return np.array(
            [self.handles[index] for index in self.handle_vertices], dtype=np.float64
        ).reshape(-1, 3)

    def _remember(self):
        self.history.append(
            (self.weights.copy(), {index: target.copy() for index, target in self.handles.items()})
        )
        self.history = self.history[-20:]

    def paint(self, vertex, radius, weight=1.0, erase=False):
        if (
            not isinstance(vertex, (int, np.integer))
            or not 0 <= vertex < len(self.weights)
            or not np.isfinite(radius)
            or radius <= 0
        ):
            raise ValueError("Brush needs a valid vertex and positive finite radius")
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("Brush weight must be in [0, 1]")
        self._remember()
        distance = dijkstra(self.graph, directed=False, indices=vertex, limit=radius)
        influence = np.clip(1 - distance / radius, 0, 1)
        influence = influence**2 * (3 - 2 * influence)
        self.weights = (
            np.minimum(self.weights, 1 - influence)
            if erase
            else np.maximum(self.weights, weight * influence)
        )
        self.handles = {
            index: target for index, target in self.handles.items() if self.weights[index] > 0
        }

    def smooth(self):
        self._remember()
        adjacency = self.graph.copy()
        adjacency.data[:] = 1
        active = self.weights > 0
        average = adjacency @ self.weights / np.maximum(adjacency.sum(axis=1).A1, 1)
        self.weights[active] = 0.5 * (self.weights[active] + average[active])

    def set_handle(self, vertex, target=None):
        if (
            not isinstance(vertex, (int, np.integer))
            or not 0 <= vertex < len(self.weights)
            or self.weights[vertex] == 0
        ):
            raise ValueError("Select a handle inside the painted region")
        target = np.array(self.pair.target[vertex] if target is None else target, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Handle target must contain three finite coordinates")
        self._remember()
        self.handles[int(vertex)] = target.copy()

    def remove_handle(self, vertex):
        if vertex in self.handles:
            self._remember()
            del self.handles[vertex]

    def clear(self):
        self._remember()
        self.weights[:] = 0
        self.handles.clear()

    def undo(self):
        if self.history:
            self.weights, self.handles = self.history.pop()

    def _mesh_signature(self):
        digest = hashlib.sha256()
        for values, dtype in [
            (self.pair.source, "<f8"),
            (self.pair.target, "<f8"),
            (self.pair.faces, "<i8"),
        ]:
            digest.update(np.asarray(values, dtype=dtype).tobytes())
        return digest.hexdigest()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema": 1,
            "mesh_sha256": self._mesh_signature(),
            "weights": self.weights.tolist(),
            "handles": [
                {"vertex": int(index), "target": self.handles[index].tolist()}
                for index in self.handle_vertices
            ],
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_file(cls, path, pair):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("schema") != 1
            or "weights" not in data
            or not isinstance(data.get("handles", []), list)
        ):
            raise ValueError("Unsupported region selection format")
        selection = cls(pair, data.get("weights"))
        if selection._mesh_signature() != data.get("mesh_sha256"):
            raise ValueError(
                "Region selection does not match the source, target, or vertex ordering"
            )
        for handle in data.get("handles", []):
            if (
                not isinstance(handle, dict)
                or not isinstance(handle.get("vertex"), int)
                or "target" not in handle
            ):
                raise ValueError("Each handle needs an integer vertex and a target coordinate")
            if handle["vertex"] in selection.handles:
                raise ValueError("Handle vertices must be unique")
            selection.set_handle(handle["vertex"], handle["target"])
        selection.history.clear()
        return selection
