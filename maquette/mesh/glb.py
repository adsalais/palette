"""Write a single indexed triangle mesh with an embedded tangent-space normal map."""

import json
import struct

import numpy as np


def write_glb(path, positions, normals, tangents, uv, faces, rgb, normal_png, albedo_png=None):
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
        asset=dict(version="2.0", generator="maquette"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[primitive])],
        materials=[dict(normalTexture=dict(index=0), pbrMetallicRoughness=dict(metallicFactor=0.0))],
        textures=[dict(source=0, sampler=0)],
        # Linear sampling keeps adjacent UV charts separate.
        samplers=[dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071)],
        images=[dict(bufferView=image, mimeType="image/png")],
        buffers=[dict(byteLength=len(binary))],
        bufferViews=views,
        accessors=accessors,
    )
    if albedo_png is not None:
        scene["images"].append(dict(bufferView=view(albedo_png), mimeType="image/png"))
        scene["textures"].append(dict(source=1, sampler=0))
        scene["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=1)
        scene["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(scene, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)))
        stream.write(struct.pack("<I4s", len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)
