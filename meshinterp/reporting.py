import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from ._version import __version__
from .interpolation import LocalShapeInterpolator
from .metrics import area_ratio
from .models import InterpolationResult, MeshPair, OutputConfig


def build_report(pair: MeshPair, result: InterpolationResult, options: OutputConfig) -> dict:
    interp = result.interpolator
    paths = {"source": pair.source_path, "target": pair.target_path}
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
        if path is not None
    }
    local = isinstance(interp, LocalShapeInterpolator)
    report = {
        "version": __version__,
        "mode": "local" if local else "global",
        "source": str(pair.source_path) if pair.source_path else None,
        "target": str(pair.target_path) if pair.target_path else None,
        "description": pair.description,
        "input_sha256": hashes,
        "vertices": len(pair.source),
        "triangles": len(pair.faces),
        "frames": len(result.frames),
        "correspondence": "Provided common vertex indexing; semantic correspondence is an input assumption",
        "alignment": None
        if pair.alignment is None
        else {
            "method": "Rigid least squares (Kabsch): target rotated and moved onto the source",
            "rotation_degrees": pair.alignment.angle_degrees,
            "rotation": pair.alignment.rotation.tolist(),
            "translation": pair.alignment.translation.tolist(),
            "note": "Target endpoint, exported target.obj and region handles use the aligned target",
        },
        "timings_seconds": {
            "load_and_validate": result.timings.get("load_and_validate", 0.0),
            "setup": result.setup_seconds,
            "sequence": result.sequence_seconds,
            "compute_total": result.setup_seconds + result.sequence_seconds,
            **{
                name: value for name, value in result.timings.items() if name != "load_and_validate"
            },
        },
        "solver": interp.recon.backend,
        "platform": platform.platform(),
        "endpoint_max_abs_error": {
            "source": float(np.max(np.abs(result.frames[0] - pair.source))),
        },
        "midpoint_area_ratio": {
            "rotation": area_ratio(pair.faces, interp(0.5), pair.source),
        },
        "outputs": {
            "gif": options.save_gif,
            "obj": options.save_obj,
            "figure": options.save_figure,
        },
    }
    target_difference = float(np.max(np.abs(result.frames[-1] - pair.target)))
    if local:
        fixed = interp.fixed_vertices
        report["local_interpolation"] = {
            "weights_sha256_float64": hashlib.sha256(
                np.asarray(interp.weights, dtype="<f8").tobytes()
            ).hexdigest(),
            "active_vertices": len(interp.active_vertices),
            "fixed_vertices": len(fixed),
            "transition_vertices": int(
                np.count_nonzero((interp.weights > 0) & (interp.weights < 1))
            ),
            "outside_max_abs_displacement": max(
                float(np.max(np.abs(vertices[fixed] - pair.source[fixed])))
                for vertices in result.frames
            ),
            "target_reference_max_abs_difference": target_difference,
            "target_is_required_endpoint": False,
            "boundary_condition": "Zero-weight vertices fixed to source positions",
            "face_weight_rule": "Mean of the three vertex weights",
            "handle_vertices": interp.handle_vertices.tolist(),
            "handle_targets": interp.handle_targets.tolist(),
            "handle_trajectory_max_abs_error": max(
                float(
                    np.max(
                        np.abs(
                            vertices[interp.handle_vertices]
                            - (
                                (1 - t) * pair.source[interp.handle_vertices]
                                + t * interp.handle_targets
                            )
                        )
                    )
                )
                for t, vertices in zip(result.times, result.frames, strict=True)
            )
            if len(interp.handle_vertices)
            else 0.0,
        }
        report["endpoint_reference"] = (
            "Local endpoint is constrained by the ROI and is not the full target mesh"
        )
    else:
        report["endpoint_max_abs_error"]["target"] = target_difference
    return report


def save_report(report: dict, directory):
    path = Path(directory) / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
