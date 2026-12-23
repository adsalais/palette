"""Write a single indexed triangle mesh with an embedded tangent-space normal map, and read GLB files."""

import json
import struct

import numpy as np


DTYPES = {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    """A GLB in memory whose arrays can be read and extended."""

    def __init__(self, doc=None, binary=b""):
        self.doc = doc or dict(asset=dict(version="2.0", generator="palette"), scene=0, bufferViews=[], accessors=[])
        self.binary = bytearray(binary)

    @classmethod
    def read(cls, path):
        raw = path.read_bytes()
        magic, _, _, size, kind = struct.unpack_from("<4sIII4s", raw)
        if magic != b"glTF" or kind != b"JSON":
            raise ValueError(f"{path} is not a GLB file")
        length = struct.unpack_from("<I", raw, 20 + size)[0]
        return cls(json.loads(raw[20 : 20 + size]), raw[28 + size : 28 + size + length])

    def array(self, index):
        info = self.doc["accessors"][index]
        view = self.doc["bufferViews"][info["bufferView"]]
        kind, width = np.dtype(DTYPES[info["componentType"]]), WIDTHS[info["type"]]
        start = view.get("byteOffset", 0) + info.get("byteOffset", 0)
        step = view.get("byteStride") or kind.itemsize * width
        return np.ndarray((info["count"], width), kind, bytes(self.binary), start, (step, kind.itemsize)).copy()

    def add(self, values, kind, component=5126, limits=False):
        data = np.ascontiguousarray(values, DTYPES[component])
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.doc["bufferViews"].append(dict(buffer=0, byteOffset=len(self.binary), byteLength=data.nbytes))
        self.binary += data.tobytes()
        info = dict(bufferView=len(self.doc["bufferViews"]) - 1, componentType=component, count=len(data), type=kind)
        if limits:
            info |= dict(min=data.min(0).tolist(), max=data.max(0).tolist())
        self.doc["accessors"].append(info)
        return len(self.doc["accessors"]) - 1

    def write(self, path):
        self.binary += b"\0" * (-len(self.binary) % 4)
        save(path, self.doc, self.binary)


def write_glb(path, positions, normals, tangents, uv, faces, rgb, normal_png, albedo_png=None, orm_png=None):
    views, accessors = [], []
    binary = bytearray()

    def view(data):
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data)))
        binary.extend(data)
        binary.extend(b"\0" * (-len(binary) % 4))
        return len(views) - 1

    def attribute(array, kind, component=5126, **extra):
        data = np.asarray(array, dtype={5126: "<f4", 5123: "<u2", 5125: "<u4"}[component])
        accessors.append(
            dict(
                bufferView=view(data.tobytes()),
                componentType=component,
                count=len(data),
                type=kind,
                **extra,
            )
        )
        return len(accessors) - 1

    attrs = dict(
        POSITION=attribute(
            positions, "VEC3", min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist()
        ),
        NORMAL=attribute(normals, "VEC3"),
        TANGENT=attribute(tangents, "VEC4"),
        TEXCOORD_0=attribute(uv, "VEC2"),
    )
    if rgb is not None and albedo_png is None:
        # glTF vertex colors are linear, while the saved samples are sRGB.
        c = rgb.astype(np.float32) / 255
        attrs["COLOR_0"] = attribute(
            np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4), "VEC3"
        )
    index_type = 5123 if len(positions) <= 65535 else 5125
    primitive = dict(attributes=attrs, indices=attribute(faces.ravel(), "SCALAR", index_type), material=0)
    image = view(normal_png)
    scene = dict(
        asset=dict(version="2.0", generator="palette"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[primitive])],
        materials=[dict(normalTexture=dict(index=0), pbrMetallicRoughness=dict(metallicFactor=0.0))],
        textures=[dict(source=0, sampler=0)],
        # Linear sampling keeps adjacent UV charts separate.
        samplers=[dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071)],
        images=[dict(bufferView=image, mimeType="image/png")],
        bufferViews=views,
        accessors=accessors,
    )
    if albedo_png is not None:
        scene["images"].append(dict(bufferView=view(albedo_png), mimeType="image/png"))
        scene["textures"].append(dict(source=1, sampler=0))
        scene["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=1)
    if orm_png is not None:
        # Red is occlusion, green roughness and blue metalness, as glTF and the engines expect.
        number = len(scene["images"])
        scene["images"].append(dict(bufferView=view(orm_png), mimeType="image/png"))
        scene["textures"].append(dict(source=number, sampler=0))
        material = scene["materials"][0]
        material["occlusionTexture"] = dict(index=number)
        material["pbrMetallicRoughness"].update(
            metallicRoughnessTexture=dict(index=number), metallicFactor=1.0, roughnessFactor=1.0
        )
    save(path, scene, binary)


def save(path, scene, binary):
    scene["buffers"] = [dict(byteLength=len(binary))]
    header = json.dumps(scene, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)))
        stream.write(struct.pack("<I4s", len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
