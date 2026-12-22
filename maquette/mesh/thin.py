"""Preserve separate sheets when a coarse voxel needs more than one vertex."""

from dataclasses import dataclass

import numpy as np

from .surface import Mesh, oct_decode, oct_encode, stride, xyz


@dataclass
class ClusterMesh(Mesh):
    n: int
    points: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    rgb: np.ndarray | None
    ambiguous_cells: int
    problem_edges: int
    flipped_faces: int

    def vertices(self):
        return self.points

    def triangles(self):
        yield self.faces


def _clusters(fine, faces, normal):
    # Join only actual grid edges. A diagonal across a quad could shortcut a fold.
    quads = faces.reshape(-1, 6)[:, [0, 1, 2, 5]]
    left = quads.ravel()
    right = quads[:, [1, 2, 3, 0]].ravel()
    parent = (xyz(fine.ids, fine.n) // 2) @ stride(fine.n // 2)
    same = parent[left] == parent[right]
    left, right = left[same], right[same]
    aligned = np.einsum("ij,ij->i", normal[left], normal[right]) > 0.8
    left, right = left[aligned], right[aligned]
    labels = np.arange(len(parent), dtype=np.int32)
    # At most eight children in any one parent.
    for _ in range(7):
        if np.array_equal(labels[left], labels[right]):
            break
        np.minimum.at(labels, left, labels[right])
        np.minimum.at(labels, right, labels[left])
        labels = labels[labels]
    return labels


def defects(points, normals, faces):
    """Find non-manifold edges, open boundaries and faces turned against the field."""
    a, b, c = points[faces].transpose(1, 0, 2)
    inverted = (np.cross(b - a, c - a) * normals[faces].sum(axis=1)).sum(axis=1) <= 0
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges.sort(axis=1)
    keys = edges[:, 0].astype(np.int64) * len(points) + edges[:, 1]
    keys, counts = np.unique(keys, return_counts=True)
    bad = keys[counts != 2]
    vertices = np.concatenate((*np.divmod(bad, len(points)), faces[inverted].ravel()))
    return vertices, len(bad), int(inverted.sum())


def cluster(fine, ambiguous):
    """Cluster the next finer grid, undoing local merges that create defects."""
    parts = list(fine.triangles())
    if not parts:
        return None
    original = np.concatenate(parts)
    points = fine.vertices()
    normals = oct_decode(fine.normals)
    labels = _clusters(fine, original, normals)
    for attempt in range(4):
        _, remap, count = np.unique(labels, return_inverse=True, return_counts=True)

        def average(array):
            sums = np.column_stack([np.bincount(remap, weights=v) for v in array.T])
            return (sums / count[:, None]).astype(np.float32)

        faces = remap[original].astype(np.int32)
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)]
        if not len(faces):
            return None
        p = average(points)
        normal = average(normals)
        encoded = oct_encode(normal)
        bad, problem_edges, flipped = defects(p, oct_decode(encoded), faces)
        if not len(bad) or attempt == 3:
            break
        # Undo a problematic merge instead of filling the hole with new geometry.
        split = np.flatnonzero(np.isin(remap, bad) & (count[remap] > 1))
        if not len(split):
            break
        labels[split] = split
    rgb = np.rint(average(fine.rgb)).astype(np.uint8) if fine.rgb is not None else None
    return ClusterMesh(fine.n // 2, p, encoded, faces, rgb, ambiguous, problem_edges, flipped)
