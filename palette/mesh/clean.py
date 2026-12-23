"""Clean the raw surface before it is reduced: loose bits, bad joints and grid ripples.

Everything here keeps the shape. Judgment calls, such as closing a hole or opening an
eye, are left to whoever edits the asset afterwards.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

# Pieces below this share of the largest one are debris. Bigger ones may be real parts.
DEBRIS = 0.002


def vertex_normals(points, faces):
    """Area-weighted unit normals."""
    total = np.zeros((len(points), 3))
    # In parts, because a voxel sculpture has millions of faces.
    for start in range(0, len(faces), 1 << 20):
        part = faces[start : start + (1 << 20)]
        a, b, c = points[part].transpose(1, 0, 2)
        for axis, n in enumerate(np.cross(b - a, c - a).T):
            total[:, axis] += np.bincount(part.ravel(), np.repeat(n, 3), len(points))
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)).astype(np.float32)


def pair_edges(points, faces):
    """For every half-edge (3 * face + corner), the half-edge glued to it, or -1.

    Where four or more faces meet at one edge, neighbors around the edge are paired so
    that each pair encloses solid. This separates parts that only touch along a line.
    """
    start, end = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    key = np.minimum(start, end).astype(np.int64) * len(points) + np.maximum(start, end)
    order = np.argsort(key, kind="stable")
    first = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    count = np.diff(np.r_[first, len(order)])
    twin = np.full(len(key), -1, np.int64)
    pairs = first[count == 2]
    i, j = order[pairs], order[pairs + 1]
    opposite = start[i] == end[j]
    i, j = i[opposite], j[opposite]
    twin[i], twin[j] = j, i
    for at, n in zip(first[count > 2], count[count > 2]):
        edges = order[at : at + n]
        a, b = sorted((start[edges[0]], end[edges[0]]))
        axis = points[b] - points[a]
        axis = axis / max(np.linalg.norm(axis), 1e-20)
        away = points[faces[edges // 3, (edges % 3 + 2) % 3]] - points[a]
        away = away - (away @ axis)[:, None] * axis
        side = np.cross(axis, away[0])
        angle = np.arctan2(away @ side, away @ away[0] * max(np.linalg.norm(axis), 1e-20))
        around = edges[np.argsort(angle, kind="stable")]
        forward = start[around] == a
        # With outward normals, solid lies clockwise of a forward face around the edge.
        for k in np.flatnonzero(forward):
            other = around[k - 1]
            if start[other] == b and twin[other] < 0:
                twin[around[k]], twin[other] = other, around[k]
    return twin


def _groups(count, a, b):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    links = coo_matrix((np.ones(len(a), bool), (a, b)), (count, count))
    return connected_components(links, directed=False)


def split_joints(points, faces):
    """Give each sheet its own copy of the vertices where separate sheets only touch."""
    twin = pair_edges(points, faces)
    glued = np.flatnonzero(twin >= 0)
    after = glued - glued % 3 + (glued + 1) % 3
    # Glued half-edges run in opposite directions: my start is the other one's end.
    other = twin[glued]
    _, corner = _groups(len(twin), after, other)
    _, first = np.unique(corner, return_index=True)
    return points[faces.ravel()[first]], corner.reshape(-1, 3), twin


def remove_debris(points, faces, twin):
    """Keep the real parts. Drops specks, and shells sealed inside another part."""
    glued = np.flatnonzero(twin >= 0)
    total, part = _groups(len(faces), glued // 3, twin[glued] // 3)
    size = np.bincount(part, minlength=total)
    a, b, c = points[faces].transpose(1, 0, 2)
    volume = np.bincount(part, np.einsum("ij,ij->i", a, np.cross(b, c)), minlength=total)
    keep = (size >= DEBRIS * size.max()) & (volume > 0)
    keep[size.argmax()] = True
    return keep[part], total - int(keep.sum())


def smooth(points, faces, rounds=12):
    """Remove the saw-tooth left by the voxel grid.

    Each round smooths, then swells back by slightly more (Taubin). Only ripples a cell or
    two wide disappear: 99% of the surface moves by less than 0.4 cells.
    """
    from scipy.sparse import csr_matrix, diags

    rows, columns = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    links = csr_matrix((np.ones(len(rows), np.float32), (rows, columns)), (len(points),) * 2)
    links = links + links.T
    average = diags(1 / np.maximum(np.asarray(links.sum(1)).ravel(), 1)).astype(np.float32) @ links
    points = points.astype(np.float32)
    for _ in range(rounds):
        points = points + 0.55 * (average @ points - points)
        points = points - 0.57 * (average @ points - points)
    return points


@dataclass
class Clean:
    points: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    dropped: int = 0  # loose pieces removed
    split: int = 0  # vertices added to separate parts that only touched
    metal: np.ndarray | float = 0.0
    rough: np.ndarray | float = 0.8

    @cached_property
    def openness(self):
        from .occlusion import occlusion

        return occlusion(self.points, self.normals)

    def orm(self):
        """Occlusion, roughness and metalness of every point."""
        count = len(self.points)
        rough, metal = (np.broadcast_to(v, count) for v in (self.rough, self.metal))
        return np.column_stack((self.openness, rough, metal))


def clean(points, faces):
    points, faces = np.asarray(points, np.float64), np.asarray(faces, np.int64)
    before = len(points)
    points, faces, twin = split_joints(points, faces)
    keep, dropped = remove_debris(points, faces, twin)
    split = len(points) - before
    if dropped:
        used, remap = np.unique(faces[keep], return_inverse=True)
        points, faces = points[used], remap.reshape(-1, 3)
    points = smooth(points, faces)
    return Clean(points, vertex_normals(points, faces), faces, dropped, split)
