"""Give the painted low-poly mesh the shading of the full-resolution surface.

The painter returns positions, UVs and colors. Without normals, glTF viewers must draw flat
facets. Smooth vertex normals and a normal map, both sampled from the cleaned octree, bring back the
surface that the reduction to a few thousand triangles removed.
"""

from io import BytesIO

import numpy as np
from PIL import Image

from .glb import write_glb
from .normalmap import NormalBaker, _orthogonal, _tangents, _unit
from .surface import chunks

NORMAL_MAP = 2048
# Occlusion, roughness and metalness.
ORM_MAP = 1024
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


def fill_unpainted(image, painted, points, faces, uv):
    """Color the surface that no view reached, from the painted surface around it.

    `image` is float RGB and `uv` is top left, both as in the final GLB. Colors spread along
    the mesh, so nothing bleeds between charts that are neighbors only in the picture.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix

    size = len(image)
    points = np.asarray(points, np.float64)
    # A UV seam splits a vertex into copies. Spread through their shared position.
    _, first, shared = np.unique(points, axis=0, return_index=True, return_inverse=True)
    corners, places = shared.ravel()[faces], points[first]
    color, weight = np.zeros((len(places), 3)), np.zeros(len(places))
    used = np.zeros((size, size), bool)
    holes = []
    for (y, x), f, w in texels(uv, faces, size):
        used[y, x] = True
        seen = painted[y, x]
        for k in range(3):
            ids, share = corners[f[seen], k], w[seen, k] ** 2
            weight += np.bincount(ids, share, len(places))
            for c in range(3):
                color[:, c] += np.bincount(ids, share * image[y[seen], x[seen], c], len(places))
        holes.append((y[~seen], x[~seen], f[~seen], w[~seen]))
    known = weight > 1e-6
    color[known] /= weight[known, None]
    a, b = corners.ravel(), np.roll(corners, -1, axis=1).ravel()
    near = 1 / np.maximum(((places[a] - places[b]) ** 2).sum(1), 1e-12)
    links = coo_matrix((near, (a, b)), (len(places),) * 2).tocsr()
    links = links + links.T
    fixed = known.copy()
    while not known.all():
        total = links @ known.astype(np.float64)
        reached = (total > 0) & ~known
        if not reached.any():
            break  # a separate piece that no view saw
        color[reached] = (links @ (color * known[:, None]))[reached] / total[reached, None]
        known |= reached
    if known.any():
        color[~known] = np.median(color[known], axis=0)
    # Even out the fronts that met in the middle.
    free = np.flatnonzero(~fixed)
    total = np.maximum(np.asarray(links.sum(1)).ravel(), 1e-12)[free, None]
    rows = links[free]
    for _ in range(100):
        color[free] = (rows @ color) / total
    result = image.copy()
    for y, x, f, w in holes:
        result[y, x] = np.einsum("ij,ijk->ik", w, color[corners[f]])
    if used.any() and not used.all():
        result = result[tuple(distance_transform_edt(~used, return_distances=False, return_indices=True))]
    return result


def pad(image, faces, uv):
    """Repeat the colors at the edge of each chart around it, so that no seam shows."""
    from scipy.ndimage import distance_transform_edt

    used = np.zeros(image.shape[:2], bool)
    for at, _, _ in texels(uv, faces, len(image)):
        used[at] = True
    return image[tuple(distance_transform_edt(~used, return_distances=False, return_indices=True))]


def smooth_normals(positions, faces):
    """Area-weighted normals, shared by the vertices that a UV seam splits."""
    _, shared = np.unique(positions, axis=0, return_inverse=True)
    corners = shared.ravel()[faces]
    a, b, c = positions[faces].transpose(1, 0, 2)
    flat = np.cross(b - a, c - a)
    total = np.column_stack([np.bincount(corners.ravel(), np.repeat(axis, 3)) for axis in flat.T])
    return _unit(total[shared.ravel()])


def _slopes(height, positions, faces, uv, normals, tangents):
    """How much a height map leans along the tangent and the bitangent, per texel."""
    size = len(height)
    down, right = np.gradient(height)
    a, b, c = positions[faces].transpose(1, 0, 2).astype(np.float64)
    ua, ub, uc = (uv[faces] * size).transpose(1, 0, 2).astype(np.float64)
    e, f, p, q = b - a, c - a, ub - ua, uc - ua
    det = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)[:, None]
    along_u = (e * q[:, 1:] - f * p[:, 1:]) / det
    along_v = (f * p[:, :1] - e * q[:, :1]) / det
    normal, tangent = normals[faces].mean(1), tangents[faces].mean(1)
    side = np.sign(np.einsum("ij,ij->i", along_v, np.cross(normal, tangent)))
    steps = np.linalg.norm(along_u, axis=1), np.linalg.norm(along_v, axis=1) * np.where(side == 0, 1, side)

    def lean(spot, f):
        return np.column_stack((right[spot] / steps[0][f], down[spot] / steps[1][f])).clip(-1.2, 1.2)

    return lean


def save_painted(path, surface, positions, faces, uv, image, size=NORMAL_MAP, orm=None, height=None):
    """Write the textured GLB. `uv` has its origin at the top left, as in glTF.

    `orm` and `height` replace the maps made from the surface: see `Texture.finish`.
    """
    from scipy.ndimage import distance_transform_edt

    from .occlusion import spread

    positions, uv = np.asarray(positions, np.float32), np.asarray(uv, np.float32)
    faces = np.asarray(faces, np.int64)
    baker = NormalBaker.from_points(surface.points, surface.normals)
    normals = baker._sample(positions, smooth_normals(positions, faces), REACH)[0].astype(np.float32)
    tangents = _tangents(positions, normals, uv, faces).astype(np.float32)
    pixels = np.empty((size, size, 3), np.uint8)
    pixels[:] = (128, 128, 255)
    empty = np.ones((size, size), bool)
    lean = None if height is None else _slopes(height, positions, faces, uv, normals, tangents)
    for spot, f, w in texels(uv, faces, size):
        corners = faces[f]
        point = np.einsum("ij,ijk->ik", w, positions[corners])
        normal = _unit(np.einsum("ij,ijk->ik", w, normals[corners]))
        tangent = _orthogonal(np.einsum("ij,ijk->ik", w, tangents[corners]), normal)
        fine, _ = baker._sample(point, normal, REACH)
        basis = np.stack((tangent, np.cross(normal, tangent), normal), axis=1)
        fine = np.einsum("ijk,ik->ij", basis, fine)
        if lean is not None:
            fine[:, :2] -= lean(spot, f) * fine[:, 2:]
            fine = _unit(fine)
        pixels[spot] = np.rint(127.5 * (1 + fine)).clip(0, 255)
        empty[spot] = False
    if not empty.all():
        # Extend every chart into its margin, so filtering never mixes in the background.
        pixels = pixels[tuple(distance_transform_edt(empty, return_distances=False, return_indices=True))]

    def png(picture):
        stream = BytesIO()
        picture.convert("RGB").save(stream, "PNG")
        return stream.getvalue()

    if orm is None:
        orm = spread(surface.orm(), surface.points, positions, faces, uv, ORM_MAP)
    orm = Image.fromarray(np.rint(orm.clip(0, 1) * 255).astype(np.uint8))
    handed = np.column_stack((tangents, np.ones(len(tangents), np.float32)))
    maps = png(Image.fromarray(pixels)), png(image), png(orm)
    write_glb(path, positions, normals, handed, uv, faces, None, *maps)
