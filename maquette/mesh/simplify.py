"""Optional CPU quadric-error edge collapses on an already reduced LOD."""

import numpy as np

from .lod import ambiguous_cells
from .surface import chunks, oct_decode, oct_encode
from .thin import ClusterMesh, defects


def _cross(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _quadrics(points, faces):
    # Each plane adds the squared perpendicular distance to the original surface.
    result = np.zeros((len(points), 4, 4), np.float64)
    for part in chunks(len(faces)):
        tri = faces[part]
        normal = _cross(points, tri)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-14)
        plane = np.column_stack((normal, -(normal * points[tri[:, 0]]).sum(axis=1)))
        q = plane[:, :, None] * plane[:, None, :]
        for column in tri.T:
            np.add.at(result, column, q)
    return result


def _placement(q, p, d):
    """Regularize toward the midpoint. Keep the edge solution for distant fits."""
    matrix = q[:, :3, :3]
    mid = p[:, :3] + 0.5 * d[:, :3]
    weight = np.maximum(1e-3 * np.trace(matrix, axis1=1, axis2=2), 1e-14)
    lhs = matrix + weight[:, None, None] * np.eye(3)
    rhs = weight[:, None] * mid - q[:, :3, 3]
    fit = np.linalg.solve(lhs, rhs[:, :, None])[:, :, 0]
    valid = ((fit - mid) ** 2).sum(1) <= 0.25 * (d * d).sum(1)
    return fit, valid


def _candidates(points, normals, faces, quadrics, locked, budget, optimal, features, colors, optimize):
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges.sort(axis=1)
    keys, counts = np.unique(edges[:, 0].astype(np.int64) * len(points) + edges[:, 1], return_counts=True)
    left, right = np.divmod(keys, len(points))
    # Freeze open boundaries and intersections. Do not join opposed surfaces.
    locked[left[counts != 2]] = True
    locked[right[counts != 2]] = True
    valid = ~(locked[left] | locked[right])
    valid &= np.einsum("ij,ij->i", normals[left], normals[right]) > 0.6
    left, right = left[valid], right[valid]
    cost = np.empty(len(left))
    fraction = np.empty(len(left))
    destination = np.empty((len(left), 3))
    for part in chunks(len(left)):
        a, b = left[part], right[part]
        q = quadrics[a] + quadrics[b]
        p = np.column_stack((points[a], np.ones(len(a))))
        d = np.column_stack((points[b] - points[a], np.zeros(len(a))))
        # Minimize on the original edge. A tiny length penalty favors short
        # collapses on planar patches where many edges have identical error.
        dq = np.einsum("ij,ijk->ik", d, q)
        curvature = (dq * d).sum(1)
        t = np.divide(-(dq * p).sum(1), curvature, out=np.full(len(a), 0.5), where=curvature > 1e-12)
        t = t.clip(0, 1)
        merged = p + t[:, None] * d
        length2 = (d * d).sum(1)
        if optimal:
            fit, valid = _placement(q, p, d)
            merged[valid, :3] = fit[valid]
            # Interpolate attributes at the projection of the fitted point.
            along = ((merged - p) * d).sum(1)
            t = np.divide(along, length2, out=t, where=length2 > 0).clip(0, 1)
        fraction[part] = t
        destination[part] = merged[:, :3]
        # Scale the length cost with the number of accumulated face planes so
        # it still discourages long, skinny triangles late in a reduction.
        penalty = 0.1 + 0.005 * np.trace(q[:, :3, :3], axis1=1, axis2=2) if optimize else 1e-3
        if features:
            # Prefer merging within a smooth patch or color region.
            penalty += 0.5 * ((normals[a] - normals[b]) ** 2).sum(1)
            if colors is not None:
                penalty += (((colors[a] - colors[b]) / 255) ** 2).sum(1)
        cost[part] = np.einsum("ij,ijk,ik->i", merged, q, merged) + penalty * length2
    # Mutually cheapest edges are vertex-disjoint. Check the combined result
    # before committing the batch, since adjacent collapses can still interact.
    order = np.argsort(cost, kind="stable")
    rank = np.arange(len(order))
    best = np.full(len(points), len(order))
    np.minimum.at(best, left[order], rank)
    np.minimum.at(best, right[order], rank)
    pick = order[(best[left[order]] == rank) & (best[right[order]] == rank)][:budget]
    return left[pick], right[pick], fraction[pick, None], destination[pick]


def _quality(points, faces):
    """Sine of the smallest angle, zero for degenerate triangles."""
    tri = points[faces]
    lengths = np.linalg.norm(np.roll(tri, 1, axis=1) - tri, axis=2)
    lengths.sort(axis=1)
    return np.linalg.norm(_cross(points, faces), axis=1) / np.maximum(lengths[:, 1] * lengths[:, 2], 1e-20)


def _improve_triangles(points, normals, faces):
    """Flip diagonals on nearly flat patches when both new triangles are well oriented."""
    quality = _quality(points, faces)
    if not (quality < 0.35).any():
        return
    edges = faces[:, [0, 1, 2, 1, 2, 0, 2, 0, 1]].reshape(-1, 3)
    a, b, _ = edges.T
    keys = np.minimum(a, b).astype(np.int64) * len(points) + np.maximum(a, b)
    order = np.argsort(keys)
    keys = keys[order]
    start = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
    pairs = start[:-1][np.diff(start) == 2]
    i, j = order[pairs], order[pairs + 1]
    take = (a[i] == b[j]) & (b[i] == a[j]) & (np.minimum(quality[i // 3], quality[j // 3]) < 0.35)
    i, j = i[take], j[take]
    a, b, c = edges[i].T
    d = edges[j, 2]
    i, j = i // 3, j // 3
    first = np.column_stack((c, d, b))
    second = np.column_stack((d, c, a))
    new_key = np.minimum(c, d).astype(np.int64) * len(points) + np.maximum(c, d)
    gain = np.minimum(_quality(points, first), _quality(points, second)) - np.minimum(
        quality[i], quality[j]
    )
    ok = (gain > 0.02) & ~np.isin(new_key, keys, kind="sort")
    reference = _cross(points, faces[i])
    reference /= np.maximum(np.linalg.norm(reference, axis=1, keepdims=True), 1e-20)
    for tri in (faces[j], first, second):
        cross = _cross(points, tri)
        ok &= (cross * reference).sum(1) > 0.985 * np.linalg.norm(cross, axis=1)
        ok &= (cross * normals[tri].sum(1)).sum(1) > 0
    # Disjoint patches cannot introduce a duplicate diagonal or share a face.
    busy = np.zeros(len(points), bool)
    for k in np.argsort(-gain, kind="stable"):
        if ok[k] and not (busy[a[k]] or busy[b[k]] or busy[c[k]] or busy[d[k]]):
            faces[i[k]], faces[j[k]] = first[k], second[k]
            busy[a[k]] = busy[b[k]] = busy[c[k]] = busy[d[k]] = True


def _relax_slivers(points, normals, faces, locked):
    """Make small tangential moves around triangles with an angle below about 10 degrees."""
    quality = _quality(points, faces)
    active = np.zeros(len(points), bool)
    active[faces[quality < 0.18]] = True
    active[locked] = False
    if not active.any():
        return
    affected = active[faces].any(1)
    tri = faces[affected]
    # Each outgoing edge occurs once around a consistently wound interior vertex.
    a, b = tri.ravel(), tri[:, [1, 2, 0]].ravel()
    delta = points[b] - points[a]
    move = np.zeros_like(points)
    np.add.at(move, a, delta)
    move[active] /= np.bincount(a, minlength=len(points))[active, None]
    move -= (normals * move).sum(1)[:, None] * normals
    shortest = np.full(len(points), np.inf)
    np.minimum.at(shortest, a, np.linalg.norm(delta, axis=1))
    step = np.minimum(0.35, 0.2 * shortest / np.maximum(np.linalg.norm(move, axis=1), 1e-10))
    candidate = points.copy()
    candidate[active] += move[active] * step[active, None]
    # An undo can change the quality of another incident triangle. Recheck
    # after each rollback and discard the pass if the set hasn't stabilized.
    before = _cross(points, tri)
    reference = normals[tri].sum(1)
    for _ in range(6):
        cross = _cross(candidate, tri)
        safe = _quality(candidate, tri) >= np.minimum(0.18, quality[affected])
        safe &= (cross * before).sum(1) > 0
        safe &= (cross * reference).sum(1) > 0
        if safe.all():
            points[active] = candidate[active]
            return
        candidate[tri[~safe]] = points[tri[~safe]]


def simplify(mesh, fraction, *, vertex_placement="edge", protect_features=False, optimize_triangles=False):
    """Keep roughly this fraction of triangles, stopping early if merges are unsafe."""
    if not 0 < fraction <= 1:
        raise ValueError("Simplification fraction must be in (0, 1]")
    if vertex_placement not in ("edge", "optimal"):
        raise ValueError("Expected edge or optimal vertex placement")
    if fraction == 1:
        return mesh
    parts = list(mesh.triangles())
    if not parts:
        return mesh
    faces = np.concatenate(parts)
    target = max(4, round(len(faces) * fraction))
    if len(faces) <= target:
        return mesh
    points = mesh.vertices().astype(np.float64)
    normals = oct_decode(mesh.normals).astype(np.float64)
    colors = mesh.rgb.astype(np.float32) if mesh.rgb is not None else None
    quadrics = _quadrics(points, faces)
    locked = np.zeros(len(points), bool)
    # Keep indices stable through the passes. Compact all vertex attributes once.
    for _ in range(40):
        budget = (len(faces) - target) // 2
        if budget < 1:
            break
        left, right, t, dest = _candidates(
            points,
            normals,
            faces,
            quadrics,
            locked,
            budget,
            vertex_placement == "optimal",
            protect_features,
            colors,
            optimize_triangles,
        )
        if not len(left):
            break
        while len(left):
            remap = np.arange(len(points), dtype=np.int32)
            remap[right] = left
            proposed = remap[faces]
            a, b, c = proposed.T
            keep = (a != b) & (b != c) & (a != c)
            proposed = proposed[keep]
            new_p, new_n = points.copy(), normals.copy()
            new_p[left] = dest
            new_n[left] += t * (normals[right] - normals[left])
            new_n[left] /= np.linalg.norm(new_n[left], axis=1, keepdims=True)
            # Test the precision actually exported. Normal quantization alone
            # can flip the sign of a very oblique triangle's alignment.
            defects_at, _, _ = defects(new_p.astype(np.float32), oct_decode(oct_encode(new_n)), proposed)
            # A face may turn over even if interpolated vertex normals turn too.
            flipped = (_cross(points, faces[keep]) * _cross(new_p, proposed)).sum(1) <= 0
            unsafe = np.zeros(len(points), bool)
            unsafe[defects_at] = True
            unsafe[proposed[flipped]] = True
            reject = unsafe[left]
            if reject.any():
                locked[left[reject]] = True
                left, right, t, dest = left[~reject], right[~reject], t[~reject], dest[~reject]
                continue
            if len(faces) - len(proposed) != 2 * len(left):
                raise ValueError("Unexpected topology change during simplification")
            points, normals, faces = new_p, new_n, proposed
            quadrics[left] += quadrics[right]
            if colors is not None:
                colors[left] += t * (colors[right] - colors[left])
            break
    ids, remap = np.unique(faces.ravel(), return_inverse=True)
    faces = remap.reshape(-1, 3).astype(np.int32)
    points = points[ids].astype(np.float32)
    encoded = oct_encode(normals[ids])
    rgb = np.rint(colors[ids]).clip(0, 255).astype(np.uint8) if colors is not None else None
    normals = oct_decode(encoded)
    if optimize_triangles:
        _improve_triangles(points, normals, faces)
        for _ in range(2):
            _relax_slivers(points, normals, faces, locked[ids])
    _, problem_edges, flipped = defects(points, normals, faces)
    ambiguous = mesh.ambiguous_cells if isinstance(mesh, ClusterMesh) else ambiguous_cells(mesh.masks)
    return ClusterMesh(mesh.n, points, encoded, faces, rgb, ambiguous, problem_edges, flipped)
