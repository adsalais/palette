"""Reproject the embedded Paint atlas directly onto LOD texels."""

import json
import struct
import sys
from io import BytesIO

import numpy as np
from PIL import Image

from . import storage
from .files import OCTREE
from .paint import face_index, nearest_uv
from .preview import bilinear
from .surface import chunks


def paint_source(path, mode):
    """Match the exact model, precision and Paint size recorded by the tree."""
    if mode not in ("auto", "paint"):
        return None
    name = path.name.removesuffix(OCTREE)
    with np.load(path, allow_pickle=False) as header:
        info = {}
        if "paint" in header:
            info = json.loads(str(header["paint"]))
        elif "payload" in header and any(
            p.name.startswith(name + ".paint-") and p.suffix == ".glb" for p in path.parent.iterdir()
        ):
            # Early compressed archives kept the paint settings in the payload.
            with storage.open_payload(header, str(header["compression"])) as data:
                if "paint" in data:
                    info = json.loads(str(data["paint"]))
    if size := info.get("size"):
        glb = path.with_name(f"{name}.paint-{int(size)}.glb")
        if glb.is_file():
            return glb
        if mode == "auto":
            print(f"Missing {glb}. Using vertex colors if available.", file=sys.stderr)
    if mode == "paint":
        raise ValueError(
            f"No matching Paint GLB for {path}. Keep the original .paint-<size>.glb beside it."
        )
    return None


def _read_paint(raw):
    """Read the single, embedded, untransformed mesh produced by the painter."""
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, length, kind) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("Invalid GLB header")
    doc = json.loads(raw[20 : 20 + size])
    length, kind = struct.unpack_from("<I4s", raw, 20 + size)
    binary = memoryview(raw)[28 + size :]
    if kind != b"BIN\0" or length != len(binary):
        raise ValueError("Expected an embedded GLB binary buffer")
    # The bones of an animated model may be anywhere.
    bones = {i for skin in doc.get("skins", ()) for i in (*skin["joints"], skin.get("skeleton"))}
    for node in (node for i, node in enumerate(doc["nodes"]) if i not in bones):
        if any(key in node for key in ("translation", "rotation", "scale")) or (
            "matrix" in node and not np.allclose(np.array(node["matrix"]).reshape(4, 4), np.eye(4))
        ):
            raise ValueError("Expected the original Paint mesh in octree coordinates")

    def view(index):
        info = doc["bufferViews"][index]
        start, size = info.get("byteOffset", 0), info["byteLength"]
        if info["buffer"] != 0 or start < 0 or size <= 0 or start + size > len(binary):
            raise ValueError("Invalid embedded GLB view")
        return binary[start : start + size]

    def array(index, kind, width):
        desc = doc["accessors"][index]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[desc["componentType"]])
        if desc["type"] != kind or "sparse" in desc or (dtype.kind == "f") != (width > 1):
            raise ValueError("Unsupported Paint vertex or index format")
        idx = desc["bufferView"]
        stride = doc["bufferViews"][idx].get("byteStride", width * dtype.itemsize)
        if stride < width * dtype.itemsize:
            raise ValueError("Invalid Paint attribute stride")
        return np.ndarray(
            (desc["count"], width),
            dtype,
            buffer=view(idx),
            offset=desc.get("byteOffset", 0),
            strides=(stride, dtype.itemsize),
        )

    (mesh,) = doc["meshes"]
    (prim,) = mesh["primitives"]
    if prim.get("mode", 4) != 4:
        raise ValueError("Expected a triangle mesh")
    positions = array(prim["attributes"]["POSITION"], "VEC3", 3)
    uv = array(prim["attributes"]["TEXCOORD_0"], "VEC2", 2)
    faces = array(prim["indices"], "SCALAR", 1).reshape(-1, 3)
    if (
        not len(faces)
        or len(uv) != len(positions)
        or faces.max() >= len(positions)
        or not np.isfinite(uv).all()
    ):
        raise ValueError("Invalid Paint mesh or UVs")
    pbr = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
    tex = pbr["baseColorTexture"]
    if tex.get("texCoord", 0) != 0 or "extensions" in tex:
        raise ValueError("Expected the original Paint UV layout")
    image = doc["images"][doc["textures"][tex["index"]]["source"]]
    with Image.open(BytesIO(view(image["bufferView"]))) as atlas:
        pixels = np.asarray(atlas.convert("RGB"))
    return positions[faces].astype(np.float64), uv[faces].astype(np.float64), pixels


def read_paint(path):
    try:
        return _read_paint(path.read_bytes())
    except (KeyError, TypeError, IndexError, ValueError, OSError, struct.error) as exc:
        raise ValueError(f"Cannot read the original Paint atlas from {path}: {exc}") from exc


class PaintAtlas:
    def __init__(self, path):
        self.triangles, self.uv, self.pixels = read_paint(path)
        a, b, c = self.triangles.transpose(1, 0, 2)
        self.directions = np.cross(b - a, c - a)
        try:
            self.groups = face_index(self.triangles)
        except ModuleNotFoundError as exc:
            raise RuntimeError("Paint atlas transfer requires SciPy. Install the lod extra.") from exc

    def sample(self, points, normals, radius):
        """GLB UVs have their origin at the top left. Sample at texel centers."""
        out = np.empty((len(points), 3), np.uint8)
        for part in chunks(len(points), 8192):
            uv = nearest_uv(
                points[part],
                self.triangles,
                self.uv,
                self.groups,
                facing=(normals[part], self.directions, radius**2),
            )
            out[part] = np.rint(bilinear(self.pixels, uv))
        return out
