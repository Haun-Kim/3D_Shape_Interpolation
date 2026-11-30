# Development style

Use small functions, explicit control flow, and one statement per line. Keep numerical
notation where it makes formulas easier to follow. Use descriptive names for paths,
settings, and application state.

- Format Python with Ruff: Python 3.12, 100 columns, double quotes, sorted imports.
- Omit module, class, and function docstrings. Keep only short English inline comments
  for numerical conventions that are not apparent from the code.
- Write CLI help, progress messages, errors, and viewer labels in English.
- Let library functions raise errors. Handle expected input failures at CLI boundaries.
- Catch `ImportError` only for the optional CHOLMOD solver. Required dependencies
  should fail normally rather than silently disable requested output.
- Load meshes through trimesh with processing disabled and vertex order maintained.
  Reject multiple geometries rather than concatenate and renumber their vertices.
- Keep computation, file output, and visualization separate.

```bash
python -m pip install '.[dev]'
ruff format meshinterp tests tools
ruff check meshinterp tests tools
python -m pytest -q
```

Style references:

- [Trimesh formatter configuration](https://github.com/mikedh/trimesh/blob/main/pyproject.toml)
- [Click CLI error handling](https://github.com/pallets/click/blob/main/src/click/exceptions.py)
- [SciPy sparse solver organization](https://github.com/scipy/scipy/blob/main/scipy/sparse/linalg/_dsolve/linsolve.py)
