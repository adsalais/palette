"""Bake finest-leaf normals onto UV charts of a coarser surface-net mesh."""

import numpy as np
from PIL import Image

from .glb import write_glb
from .preview import render
from .surface import BOUND, chunks, oct_decode, oct_encode, unmorton, xyz
from .thin import ClusterMesh


class AtlasFull(ValueError):
    """The mesh needs a larger map."""


def _rectangles(grid, quads):
    """Merge contiguous quads on the same oriented grid plane into UV rectangles."""
    origin, right, _, down = grid[quads].transpose(1, 0, 2)
    u, v = right - origin, down - origin
    axis = np.cross(u, v)
    keys = np.column_stack(
        (
            axis @ [1, 2, 3],
            (origin * axis).sum(1),
            (origin * v).sum(1),
            (origin * u).sum(1),
        )
    )
    cells = {tuple(key): i for i, key in enumerate(keys.tolist())}
    charts, order = [], []
    for key in sorted(cells):
        if key not in cells:
            continue
        direction, depth, y, x = key
        width = 1
        while (direction, depth, y, x + width) in cells:
            width += 1
        start = len(order)
        height = 0
        while True:
            row = [(direction, depth, y + height, x + j) for j in range(width)]
            if not all(cell in cells for cell in row):
                break
            order.extend(cells.pop(cell) for cell in row)
            height += 1
        charts.append((width, height, start))
    return sorted(charts, key=lambda chart: -chart[1]), np.asarray(order)


def _atlas(mesh, quads, size):
    if len(quads) > size * size:
        raise AtlasFull(f"Too many faces for {size}px. Increase --normal-map or choose a coarser grid.")
    charts, order = _rectangles(xyz(mesh.ids, mesh.n), quads)
    # Pack tallest first, reserving a gutter on every side of each chart.
    for scale in range(int(size / np.sqrt(len(quads))), 0, -1):
        placements = []
        x = y = height = 0
        for w, h, start in charts:
            width, rows = w * scale + 2, h * scale + 2
            if x + width > size:
                x, y, height = 0, y + height, 0
            if width > size or y + rows > size:
                break
            placements.append((x + 1, y + 1, w, h, start))
            x += width
            height = max(height, rows)
        else:
            break
    else:
        raise AtlasFull(
            f"UV charts do not fit at {size}px. Increase --normal-map or choose a coarser grid."
        )
    origins = np.empty((len(quads), 2), np.int32)
    for x, y, w, h, start in placements:
        block = origins[start : start + w * h].reshape(h, w, 2)
        block[:, :, 0] = x + np.arange(w) * scale
        block[:, :, 1] = y + np.arange(h)[:, None] * scale
    return quads[order], origins, scale, placements


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def _orthogonal(tangent, normal):
    tangent = tangent - normal * (tangent * normal).sum(axis=1, keepdims=True)
    bad = np.linalg.norm(tangent, axis=1) < 1e-6
    if bad.any():
        axes = np.eye(3, dtype=np.float32)[np.argmin(np.abs(normal[bad]), axis=1)]
        tangent[bad] = np.cross(normal[bad], axes)
    return _unit(tangent)


def _parameterize(mesh, quads, origins, scale, size):
    # Preserve vertex sharing inside each chart. Split vertices only at seams.
    uv = origins[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.int32) * scale
    keys = (quads.astype(np.int64) * (size + 1) + uv[:, :, 0]) * (size + 1) + uv[:, :, 1]
    _, first, remap = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    ids = quads.ravel()[first]
    uv = uv.reshape(-1, 2)[first].astype(np.float32) / size
    faces = remap.reshape(-1, 4)
    return _attributes(mesh, ids, uv, faces)


def _attributes(mesh, ids, uv, faces):
    p = mesh.vertices()[ids]
    n = oct_decode(mesh.normals[ids])
    rgb = mesh.rgb[ids] if mesh.rgb is not None else None
    # The two right triangles have U edges 0→1 and 3→2, respectively.
    t = np.zeros_like(p)
    for a, b, c in ((0, 1, 2), (3, 2, 0)):
        delta = p[faces[:, b]] - p[faces[:, a]]
        for corner in (a, b, c):
            np.add.at(t, faces[:, corner], delta)
    return p, n, _orthogonal(t, n), uv, faces, rgb


def _pair_triangles(points, faces):
    """Share a tile and two UV vertices across a long diagonal where possible."""
    # Each directed edge is stored as (C, A, B) for triangle ABC.
    edges = faces[:, [0, 1, 2, 1, 2, 0, 2, 0, 1]].reshape(-1, 3)
    c, a, b = edges.T
    key = np.minimum(a, c).astype(np.int64) * len(points) + np.maximum(a, c)
    order = np.argsort(key, kind="stable")
    keys = key[order]
    pairs = np.flatnonzero(keys[1:] == keys[:-1])
    i, j = order[pairs], order[pairs + 1]
    opposite = (c[i] == a[j]) & (a[i] == c[j]) & (b[i] != b[j])
    i, j = i[opposite], j[opposite]
    length = ((points[a[i]] - points[c[i]]) ** 2).sum(axis=1)
    used = np.zeros(len(faces), bool)
    chosen = []
    for k in np.argsort(-length, kind="stable"):
        first, second = i[k] // 3, j[k] // 3
        if not (used[first] or used[second]):
            used[first] = used[second] = True
            chosen.append(k)
    left, right = i[chosen], j[chosen]
    paired = np.column_stack((a[left], b[left], c[left], b[right]))
    single = faces[~used][:, [0, 1, 2, 2]]
    return np.concatenate((paired, single)), len(paired)


def _triangle_atlas(mesh, size):
    """Clustered meshes have arbitrary triangles. Pair neighbors before baking."""
    tiles, paired = _pair_triangles(mesh.vertices(), mesh.faces)
    count = len(tiles)
    side = int(np.ceil(np.sqrt(count)))
    scale = size // side
    if scale < 2:
        raise AtlasFull(f"Too many triangles for {size}px. Increase --normal-map or use a coarser grid.")
    y, x = np.divmod(np.arange(count), side)
    origins = np.column_stack((x, y)) * scale
    # Keep UV endpoints at texel centers so bilinear filtering stays in the tile.
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    uv = (origins[:, None, :] + 0.5 + corners * (scale - 1)) / size
    keep = np.ones(tiles.shape, bool)
    keep[paired:, 3] = False
    faces = (np.cumsum(keep) - 1).reshape(-1, 4)
    return origins, scale, *_attributes(mesh, tiles[keep], uv[keep].astype(np.float32), faces)


def _tiles(faces, scale, origins, clustered):
    for part in chunks(len(faces) * scale**2, 32768):
        pixels = np.arange(part.start, part.stop)
        q, local = np.divmod(pixels, scale**2)
        y, x = np.divmod(local, scale)
        if clustered:
            # Extend the diagonal into unused texels on the other half of the tile.
            u, v = x.astype(np.float32) / (scale - 1), y.astype(np.float32) / (scale - 1)
            outside = (v > u) & (faces[q, 2] == faces[q, 3])
            u[outside] = v[outside] = (u[outside] + v[outside]) * 0.5
        else:
            u, v = (x.astype(np.float32) + 0.5) / scale, (y.astype(np.float32) + 0.5) / scale
        w = np.column_stack(
            (1 - np.maximum(u, v), np.maximum(u - v, 0), np.minimum(u, v), np.maximum(v - u, 0))
        )
        yield (origins[q, 1] + y, origins[q, 0] + x), faces[q], w


def _tangents(p, n, uv, faces):
    a, b, c = p[faces].transpose(1, 0, 2)
    v0, v1, v2 = uv[faces, 1].T
    along = _unit((b - a) * (v2 - v0)[:, None] - (c - a) * (v1 - v0)[:, None])
    t = np.zeros_like(p)
    for ids in faces.T:
        np.add.at(t, ids, along)
    return _orthogonal(t, n)


class NormalBaker:
    """One spatial index per source, shared by every requested grid."""

    def __init__(self, source):
        # cKDTree keeps a contiguous float64 buffer. Populate it in place
        # rather than making separate full float32 and float64 position arrays.
        points = np.empty((len(source.codes), 3), np.float64)
        self.normals = np.empty(points.shape, np.float32)
        for part in chunks(len(points), 65536):
            points[part] = unmorton(source.codes[part]) + source.positions(part) / 255
            points[part] *= 2 * BOUND / source.n
            points[part] -= BOUND
            self.normals[part] = oct_decode(source.normals[part])
        self._index(points)

    @classmethod
    def from_surface(cls, tree):
        baker = cls.__new__(cls)
        baker.normals = oct_decode(tree.normals)
        baker._index(np.asarray(tree.vertices(), np.float64))
        return baker

    def _index(self, points):
        try:
            from scipy.spatial import cKDTree
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Normal maps require SciPy. Install the lod extra or set --normal-map 0."
            ) from exc
        self.index = cKDTree(points)

    def _sample(self, points, normal, radius):
        # Reject the back side of thin shells and distant, unrelated surfaces.
        distance, idx = self.index.query(points, k=min(4, self.index.n))
        idx = idx.reshape(len(points), -1)
        fine = self.normals[idx]
        agreement = np.einsum("ijk,ik->ij", fine, normal)
        d = distance.reshape(idx.shape).astype(np.float32)
        weight = np.where((d <= radius) & (agreement > 0), agreement / np.maximum(d, 1e-8), 0)
        result = np.einsum("ij,ijk->ik", weight, fine)
        missing = ~weight.any(axis=1)
        result[missing] = normal[missing]
        return _unit(result), int(missing.sum())

    def export(self, mesh, folder, name, size, *, atlas=None, optimize_uv=False, preview_albedo=False):
        layout = None
        stats = dict(normal_map=size)
        if optimize_uv:
            from .atlas import projected, rasterize

            layout = projected(mesh, size)
        if layout is not None:
            ids, uv, indices, origin, boxes, first = layout
            p = mesh.vertices()[ids]
            n = oct_decode(mesh.normals[ids])
            t = _tangents(p, n, uv, indices)
            rgb = mesh.rgb[ids] if mesh.rgb is not None else None
            samples = rasterize(uv, indices, size, origin, boxes, first)
            stats.update(uv_layout="projected", uv_charts=len(boxes))
        else:
            clustered = isinstance(mesh, ClusterMesh)
            if clustered:
                origins, scale, p, n, t, uv, faces, rgb = _triangle_atlas(mesh, size)
                placements = []
            else:
                quads = np.concatenate(list(mesh.triangles())).reshape(-1, 6)[:, [0, 1, 2, 5]]
                quads, origins, scale, placements = _atlas(mesh, quads, size)
                p, n, t, uv, faces, rgb = _parameterize(mesh, quads, origins, scale, size)
            samples = _tiles(faces, scale, origins, clustered)
            indices = faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            if clustered:
                indices = indices[indices[:, 1] != indices[:, 2]]
            stats.update(uv_layout="pairs" if clustered else "rectangles", texels_per_tile=scale**2)

        image = np.empty((size, size, 3), np.uint8)
        image[:] = (128, 128, 255)
        albedo = np.zeros_like(image) if atlas else None
        maps = [image, albedo] if atlas else [image]
        radius = 2 * BOUND / mesh.n
        fallback = 0
        for pixels, corners, w in samples:
            if corners is None:
                for texture in maps:
                    texture[pixels] = texture[w]
                continue
            point = np.einsum("ij,ijk->ik", w, p[corners])
            normal = _unit(np.einsum("ij,ijk->ik", w, n[corners]))
            tangent = _orthogonal(np.einsum("ij,ijk->ik", w, t[corners]), normal)
            fine, missing = self._sample(point, normal, radius)
            fallback += missing
            basis = np.stack((tangent, np.cross(normal, tangent), normal), axis=1)
            local = np.einsum("ijk,ik->ij", basis, fine)
            image[pixels] = np.rint(127.5 * (1 + local)).clip(0, 255)
            if atlas:
                albedo[pixels] = atlas.sample(point, normal, radius)
        if layout is None:
            for x, y, width, height, _ in placements:
                right, bottom = x + width * scale, y + height * scale
                for texture in maps:
                    texture[y:bottom, x - 1] = texture[y:bottom, x]
                    texture[y:bottom, right] = texture[y:bottom, right - 1]
                    texture[y - 1, x - 1 : right + 1] = texture[y, x - 1 : right + 1]
                    texture[bottom, x - 1 : right + 1] = texture[bottom - 1, x - 1 : right + 1]
        png = folder / (name + ".normal.png")
        Image.fromarray(image).save(png)
        albedo_png = None
        if atlas:
            color_path = folder / (name + ".albedo.png")
            Image.fromarray(albedo).save(color_path)
            albedo_png = color_path.read_bytes()
            if preview_albedo:
                # Rasterize the same UV splits and atlas that go into the GLB.
                textured = ClusterMesh(mesh.n, p, oct_encode(n), indices, None, 0, 0, 0)
                render(textured, folder / (name + ".png"), texture=(uv, albedo))
        tangents = np.column_stack((t, np.ones(len(t), np.float32)))
        write_glb(folder / (name + ".glb"), p, n, tangents, uv, indices, rgb, png.read_bytes(), albedo_png)
        stats.update(glb_vertices=len(p), fallback_texels=fallback)
        return stats
