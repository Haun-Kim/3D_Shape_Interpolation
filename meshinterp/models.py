from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .alignment import RigidAlignment, align_target
from .io import load_mesh
from .validation import validate_mesh_pair
from .visualization.renderer import parse_view

if TYPE_CHECKING:
    from .interpolation import ShapeInterpolator


@dataclass(frozen=True)
class MeshPair:
    source: np.ndarray
    target: np.ndarray
    faces: np.ndarray
    description: str = "Global interpolation with provided vertex correspondence"
    ground_truth: np.ndarray | None = None
    source_path: Path | None = None
    target_path: Path | None = None
    alignment: RigidAlignment | None = None

    def aligned(self) -> "MeshPair":
        """Copy of the pair with the target rigidly moved onto the source."""
        target, alignment = align_target(self.source, self.target)
        return replace(self, target=target, alignment=alignment)

    @classmethod
    def from_files(cls, source: str | Path, target: str | Path) -> "MeshPair":
        source_path, target_path = Path(source).expanduser(), Path(target).expanduser()
        source_vertices, source_faces = load_mesh(source_path)
        target_vertices, target_faces = load_mesh(target_path)
        source_vertices, target_vertices, faces = validate_mesh_pair(
            source_vertices, source_faces, target_vertices, target_faces
        )
        return cls(
            source_vertices,
            target_vertices,
            faces,
            description=f"{source_path.name} → {target_path.name}",
            source_path=source_path,
            target_path=target_path,
        )


@dataclass(frozen=True)
class InterpolationConfig:
    frames: int = 21
    pin_vertex: int = 0
    region_weights: np.ndarray | None = None
    handle_vertices: np.ndarray | None = None
    handle_targets: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.frames, (int, np.integer)) or self.frames < 2:
            raise ValueError("Frame count must be an integer of at least 2")
        if self.region_weights is None and (
            self.handle_vertices is not None or self.handle_targets is not None
        ):
            raise ValueError("Handles require a local region")


@dataclass(frozen=True)
class OutputConfig:
    directory: Path = Path("out/interpolation")
    save_obj: bool = True
    save_gif: bool = True
    save_figure: bool = False
    gif_size: int = 400
    fps: int = 12
    view: str = "diag"
    up_axis: int = 2

    def __post_init__(self):
        if not isinstance(self.fps, (int, np.integer)) or not 1 <= self.fps <= 100:
            raise ValueError("GIF fps must be an integer between 1 and 100")
        if not isinstance(self.gif_size, (int, np.integer)) or self.gif_size < 1:
            raise ValueError("GIF size must be a positive integer")
        if self.up_axis not in (1, 2):
            raise ValueError("up_axis must be 1 (Y) or 2 (Z)")
        if self.save_gif or self.save_figure:
            parse_view(self.view)

    @property
    def path(self) -> Path:
        return Path(self.directory).expanduser()


@dataclass
class InterpolationResult:
    interpolator: "ShapeInterpolator"
    frames: list[np.ndarray]
    setup_seconds: float
    sequence_seconds: float
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def times(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, len(self.frames))
