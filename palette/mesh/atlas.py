"""Planar UV charts for indexed triangles. Only used when baking with SciPy."""

import numpy as np

from .surface import chunks


def _overlap(xy, edges):
    """Test projected chart boundaries for crossings beyond shared endpoints."""
    if len(edges) < 4:
        return False
    ends = xy[edges]
    low, high = ends.min(1), ends.max(1)
    order = np.argsort(low[:, 0])
    low, high = low[order], high[order]
    stop = np.searchsorted(low[:, 0], high[:, 0], side="right")
    for part in chunks(len(order), 128):
        i = np.arange(part.start, part.stop)
        lengths = stop[i] - i - 1
        i = np.repeat(i, lengths)
        j = i + 1 + np.arange(len(i)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        possible = (low[j, 1] <= high[i, 1]) & (high[j, 1] >= low[i, 1])
        i, j = order[i[possible]], order[j[possible]]
        separate = ~(edges[i, :, None] == edges[j, None, :]).any(axis=(1, 2))
        a, b = ends[i[separate]].transpose(1, 0, 2)
        c, d = ends[j[separate]].transpose(1, 0, 2)

        def side(a, b, p):
            v, w = b - a, p - a
            return v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]

        if ((side(a, b, c) * side(a, b, d) <= 0) & (side(c, d, a) * side(c, d, b) <= 0)).any():
            return True
    return False


def _charts(points, faces):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b, c = points[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    axis = np.argmax(abs(cross), axis=1)
    side = cross[np.arange(len(axis)), axis] < 0
    direction = axis + 3 * side
    # Merge only across a shared manifold edge with the same signed projection.
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    keys = edges.min(1).astype(np.int64) * len(points) + edges.max(1)
    order = np.argsort(keys)
    starts = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0, True])
    pairs = starts[:-1][np.diff(starts) == 2]
    i, j = order[pairs], order[pairs + 1]
    same = (direction[i // 3] == direction[j // 3]) & (edges[i, 0] == edges[j, 1])
    i, j = i[same], j[same]
    graph = coo_matrix((np.ones(len(i), bool), (i // 3, j // 3)), shape=(len(faces), len(faces)))
    count, labels = connected_components(graph, directed=False)
    boundary = np.ones(len(edges), bool)
    boundary[i] = boundary[j] = False
    ids = np.flatnonzero(boundary)
    ids = ids[np.argsort(labels[ids // 3])]
    cuts = np.r_[0, np.cumsum(np.bincount(labels[ids // 3], minlength=count))]
    # A spiral can face one direction yet wrap over itself. Split folded charts
    # before packing so two surfaces cannot share a texel by accident.
    projections = [points[:, [(k + 1) % 3, (k + 2) % 3]] for k in range(3)]
    split = np.zeros(count, bool)
    for k in np.flatnonzero(np.diff(cuts) > 3):
        part = ids[cuts[k] : cuts[k + 1]]
        split[k] = _overlap(projections[axis[part[0] // 3]], edges[part])
    if split.any():
        subset = split[labels]
        labels[subset] = count + np.arange(subset.sum())
        _, labels = np.unique(labels, return_inverse=True)
    return labels, axis, side


def _pack(extent, size):
    """Find a common texel density with a one-pixel gutter on all sides."""
    best = None
    lo, hi = 0.0, size / np.sqrt(max(1e-12, extent.prod(1).sum()))
    for step in range(14):
        scale = (lo + hi) / 2 if step else 0
        boxes = np.maximum(2, np.ceil(extent * scale).astype(int)) + 2
        origin = np.empty_like(boxes)
        x = y = height = 0
        for k in np.argsort(-boxes[:, 1], kind="stable"):
            w, h = boxes[k]
            if x + w > size:
                x, y, height = 0, y + height, 0
            if w > size or y + h > size:
                break
            origin[k] = x, y
            x += w
            height = max(height, h)
        else:
            best = origin, boxes
            lo = scale
            continue
        if not step:
            return None
        hi = scale
    return best


def projected(mesh, size):
    points = mesh.vertices()
    faces = np.concatenate(list(mesh.triangles()))
    labels, axis, negative = _charts(points, faces)
    count = int(labels.max()) + 1
    # Split a vertex only where its incident faces have different charts.
    keys = labels.astype(np.int64)[:, None] * len(points) + faces
    keys, first, remap = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    charts, ids = np.divmod(keys, len(points))
    axes = axis[first // 3]
    coords = np.column_stack((points[ids, (axes + 1) % 3], points[ids, (axes + 2) % 3]))
    coords[negative[first // 3], 1] *= -1
    starts = np.r_[0, np.flatnonzero(np.diff(charts)) + 1]
    coords -= np.minimum.reduceat(coords, starts, axis=0)[charts]
    extent = np.maximum.reduceat(coords, starts, axis=0)
    packed = _pack(extent, size)
    if packed is None:
        return None
    origin, boxes = packed
    uv = (origin[charts] + 1 + coords / np.maximum(extent[charts], 1e-12) * (boxes[charts] - 2)) / size
    first_face = np.full(count, len(faces))
    np.minimum.at(first_face, labels, np.arange(len(labels)))
    return ids, uv.astype(np.float32), remap.reshape(-1, 3).astype(np.int32), origin, boxes, first_face


def rasterize(uv, faces, size, origin, boxes, first_face):
    """Rasterize texel centers in bounded batches. Fill gaps inside each chart separately."""
    from scipy.ndimage import distance_transform_edt

    tri = uv[faces] * size - 0.5
    lo = np.ceil(tri.min(1)).astype(int)
    width, height = (np.floor(tri.max(1)).astype(int) - lo + 1).T
    ends = np.cumsum(width * height)
    owner = np.full((size, size), -1, np.int32)
    weights = np.empty((size, size, 3), np.float32)
    for part in chunks(int(ends[-1]), 65536):
        index = np.arange(part.start, part.stop)
        f = np.searchsorted(ends, index, side="right")
        y, x = np.divmod(index - ends[f] + width[f] * height[f], width[f])
        x += lo[f, 0]
        y += lo[f, 1]
        a, b, c = tri[f].transpose(1, 0, 2)
        dx, dy = x - a[:, 0], y - a[:, 1]
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (dx * v[:, 1] - dy * v[:, 0]) / det
            t = (dy * u[:, 0] - dx * u[:, 1]) / det
        inside = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
        ij = y[inside], x[inside]
        owner[ij] = f[inside]
        weights[ij] = np.column_stack((1 - s - t, s, t))[inside]

    # Sample each covered texel only once. Small islands with no pixel center
    # inside still need a sample for bilinear filtering.
    for (x, y), (w, h), seed in zip(origin, boxes, first_face, strict=True):
        tile = owner[y : y + h, x : x + w]
        if tile.max() < 0:
            tile[1, 1] = seed
            weights[y + 1, x + 1] = 1 / 3
    for rows in chunks(size, 64):
        y, x = np.where(owner[rows] >= 0)
        y += rows.start
        for part in chunks(len(y), 32768):
            ij = y[part], x[part]
            yield ij, faces[owner[ij]], weights[ij]
    del weights
    # Copy both normal and albedo texels one chart at a time after sampling.
    for (x, y), (w, h) in zip(origin, boxes, strict=True):
        tile = owner[y : y + h, x : x + w]
        empty = tile < 0
        fill = distance_transform_edt(empty, return_distances=False, return_indices=True)
        dst = np.nonzero(empty)
        src = fill[:, empty]
        yield (dst[0] + y, dst[1] + x), None, (src[0] + y, src[1] + x)
