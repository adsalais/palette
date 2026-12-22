"""Shared paths and file operations for the geometry and texture stages."""

import json

import numpy as np

IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
LATENT = ".latent.npz"
OCTREE = ".svo.npz"


def inputs(paths, suffixes):
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(p for p in path.iterdir() if p.is_file() and p.name.lower().endswith(suffixes))
            )
        elif path.is_file() and path.name.lower().endswith(suffixes):
            files.append(path)
        else:
            raise ValueError(f"Missing file or unsupported extension: {path}")
    if not files:
        raise ValueError("No matching input files")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("Duplicate input stems would overwrite each other. Rename one or split the batch.")
    return files


def metadata(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


def needs_export(path, output):
    return not output.is_file() or output.stat().st_mtime_ns < path.stat().st_mtime_ns
