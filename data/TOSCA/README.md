# TOSCA high-resolution meshes

Downloaded from the BeCoS paper's official repository:
https://github.com/fbernardpi/becos-code/tree/main/data/tosca-off

This mirror contains **76 meshes**. It includes all 8 Horse and 6 Centaur
meshes, but excludes the 4 Gorilla meshes in the 80-mesh TOSCA dataset.
The original URL used by PyTorch Geometric currently returns a broken redirect:
http://tosca.cs.technion.ac.il/data/toscahires-asci.zip

## Files

- `off/`: downloaded OFF files, unchanged; zero-based face indices.
- `raw/`: equivalent `.vert` and `.tri` files for the PyG TOSCA loader;
  `.tri` uses one-based indices, as expected by that loader. Vertex and face
  order are preserved.
- `download_manifest.json`: source URLs, Git blob hashes, and SHA-256 checksums.
- `validation_summary.json`: mesh counts, vertex counts, face counts, and
  connectivity checks by category.
- `SOURCE_DATA_DOWNLOAD.md`: data instructions from the source repository.

Horse has 19,248 vertices per mesh; Centaur has 15,768. Triangulations are
identical across all poses within each category when face order and winding
are ignored; the face arrays themselves may differ. The original dataset's
compatible vertex numbering supplies the correspondence `i -> i` within a
category. This does not establish correspondence between different categories.

## Load a pair using NumPy

Run from the project root:

```python
from pathlib import Path
import numpy as np

root = Path("data/TOSCA/raw")
Va = np.loadtxt(root / "horse0.vert")
Vb = np.loadtxt(root / "horse5.vert")
F = np.loadtxt(root / "horse0.tri", dtype=np.int64) - 1
assert Va.shape == Vb.shape == (19248, 3)
```

## Load with PyTorch Geometric

Requires an environment with `torch_geometric` installed:

```python
from torch_geometric.datasets import TOSCA

horse = TOSCA(root="data/TOSCA", categories=["Horse"])
centaur = TOSCA(root="data/TOSCA", categories=["Centaur"])
```

The raw data is already present, so the loader does not need the broken
download URL. NumPy loading and connectivity were validated locally;
the PyG loader was not executed because `torch_geometric` is not installed
in the current Python environment.
