"""Give the painted low-poly mesh the shading of the full-resolution octree.

The painter returns positions, UVs and colors. Without normals, glTF viewers must draw flat
facets. Smooth vertex normals and a normal map, both sampled from the octree, bring back the
surface that the reduction to a few thousand triangles removed.
"""

from io import BytesIO

import numpy as np
from PIL import Image

from .glb import write_glb
from .normalmap import NormalBaker, _orthogonal, _tangents, _unit
from .surface import chunks

NORMAL_MAP = 2048
# The reduced surface can leave the octree by a few cells. Accept samples up to this distance.
REACH = 0.03


def texels(uv, faces, size):
    """Yield (rows, columns), face ids and barycentric weights of the texel centers in each triangle."""
    tri = uv[faces] * size - 0.5
    lo = np.maximum(np.ceil(tri.min(1) - 1e-6).astype(np.int64), 0)
    hi = np.minimum(np.floor(tri.max(1) + 1e-6).astype(np.int64), size - 1)
    width, height = np.maximum(hi - lo + 1, 0).T
    ends = np.cumsum(width * height)
    for part in chunks(int(ends[-1]) if len(ends) else 0, 262144):
        index = np.arange(part.start, part.stop)
        f = np.searchsorted(ends, index, side="right")
        y, x = np.divmod(index - ends[f] + width[f] * height[f], width[f])
        x, y = x + lo[f, 0], y + lo[f, 1]
        a, b, c = tri[f].transpose(1, 0, 2)
        u, v = b - a, c - a
        dx, dy = x - a[:, 0], y - a[:, 1]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (dx * v[:, 1] - dy * v[:, 0]) / det
            t = (dy * u[:, 0] - dx * u[:, 1]) / det
        inside = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1.00001)
        yield (y[inside], x[inside]), f[inside], np.column_stack((1 - s - t, s, t))[inside]


def smooth_normals(positions, faces):
    """Area-weighted normals, shared by the vertices that a UV seam splits."""
    _, shared = np.unique(positions, axis=0, return_inverse=True)
    corners = shared.ravel()[faces]
    a, b, c = positions[faces].transpose(1, 0, 2)
    flat = np.cross(b - a, c - a)
    total = np.column_stack([np.bincount(corners.ravel(), np.repeat(axis, 3)) for axis in flat.T])
    return _unit(total[shared.ravel()])


def save_painted(path, tree, positions, faces, uv, image, size=NORMAL_MAP):
    """Write the textured GLB. `uv` has its origin at the top left, as in glTF."""
    from scipy.ndimage import distance_transform_edt

    positions, uv = np.asarray(positions, np.float32), np.asarray(uv, np.float32)
    faces = np.asarray(faces, np.int64)
    baker = NormalBaker.from_surface(tree)
    normals = baker._sample(positions, smooth_normals(positions, faces), REACH)[0].astype(np.float32)
    tangents = _tangents(positions, normals, uv, faces).astype(np.float32)
    pixels = np.empty((size, size, 3), np.uint8)
    pixels[:] = (128, 128, 255)
    empty = np.ones((size, size), bool)
    for spot, f, w in texels(uv, faces, size):
        corners = faces[f]
        point = np.einsum("ij,ijk->ik", w, positions[corners])
        normal = _unit(np.einsum("ij,ijk->ik", w, normals[corners]))
        tangent = _orthogonal(np.einsum("ij,ijk->ik", w, tangents[corners]), normal)
        fine, _ = baker._sample(point, normal, REACH)
        basis = np.stack((tangent, np.cross(normal, tangent), normal), axis=1)
        pixels[spot] = np.rint(127.5 * (1 + np.einsum("ijk,ik->ij", basis, fine))).clip(0, 255)
        empty[spot] = False
    if not empty.all():
        # Extend every chart into its margin, so filtering never mixes in the background.
        pixels = pixels[tuple(distance_transform_edt(empty, return_distances=False, return_indices=True))]

    def png(picture):
        stream = BytesIO()
        picture.convert("RGB").save(stream, "PNG")
        return stream.getvalue()

    handed = np.column_stack((tangents, np.ones(len(tangents), np.float32)))
    write_glb(path, positions, normals, handed, uv, faces, None, png(Image.fromarray(pixels)), png(image))
