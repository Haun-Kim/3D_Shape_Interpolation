# SCAPE registered poses for interpolation

Source: the SCAPE copy distributed with the BeCoS research repository:
https://github.com/fbernardpi/becos-code/tree/main/data/SCAPE/Meshes

There are 71 meshes, each with 12,500 vertices and 24,998 triangles. This is
within the project's 10,000–20,000 vertex evaluation range.

The SCAPE registration supplies the shared vertex indices. We do not estimate
correspondence or learn a model from these files.

## Original and prepared meshes

- `raw/`: downloaded OFF files, unchanged. Their face connectivity differs
  between poses, so they are not directly compatible with our interpolator.
- `off/`: prepared interpolation inputs. All files use the faces from
  `raw/mesh000.off`, while preserving every pose's vertex coordinates and order
  exactly. No vertices are added, removed, reordered, or resampled.
- `download_manifest.json`: source commit, URLs, Git blob hashes, and SHA-256.
- `validation_summary.json`: original and prepared file hashes, per-file
  coordinate preservation, and common-connectivity validation.

Using a common reference triangulation changes the mesh faces of the other
poses; it does not leave the downloaded triangulations unchanged. Describe this
preparation when reporting the experiment.

```bash
python tools/registration/download_scape.py
python tools/registration/prepare_scape.py
python -m meshinterp --source data/SCAPE/off/mesh000.off --target data/SCAPE/off/mesh001.off --out out/scape_demo --frames 21
```

The official SCAPE project describes 71 registered poses of one person and
research-only, non-commercial data use:
https://ai.stanford.edu/~drago/Projects/scape/scape.html

Reference: Anguelov et al., *SCAPE: Shape Completion and Animation of People*,
SIGGRAPH 2005. Original and prepared meshes are external research data and are
excluded from program-registration archives.
