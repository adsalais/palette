"""Reconstruct local surface-net vertices from corner signs and outward normals."""

import numpy as np

# Corner bits 0,1,2 select the upper x,y,z coordinate respectively.
CORNERS = (np.arange(8, dtype=np.int32)[:, None] >> np.arange(3, dtype=np.int32)) & 1
FACE_BITS = [(0x55, 0xAA), (0x33, 0xCC), (0x0F, 0xF0)]


def _neighbors(n, ids, masks):
    """Match adjacent leaves only across a face crossed by the surface."""
    for axis, (low, high) in enumerate(FACE_BITS):
        step = n**axis
        shared = masks & high
        left = np.flatnonzero((shared != 0) & (shared != high) & ((ids // step) % n < n - 1))
        keys = ids[left] + step
        right = np.searchsorted(ids, keys).clip(max=len(ids) - 1)
        same = (ids[right] == keys) & ((masks[right] & low) == (shared[left] >> (1 << axis)))
        yield left[same], right[same]


def _bounds(masks, normal, origin):
    # The tangent plane in local cell coordinates is normal dot (x - .5) = d.
    # Inside corners give lower bounds on d, outside corners give upper bounds.
    lo = np.full(len(masks), -1, np.float32)
    hi = np.full(len(masks), 1, np.float32)
    for i, corner in enumerate(CORNERS):
        p = -origin
        for axis in np.flatnonzero(corner):
            p += normal[axis]
        inside = (masks & (1 << i)) != 0
        np.maximum(lo, p, where=inside, out=lo)
        np.minimum(hi, p, where=~inside, out=hi)
    return lo, hi


def _fit(normal, neighbors, lo, hi, valid):
    # Between adjacent cell centers, estimate the signed distance change by
    # averaging the two normal components along that axis. Never fit a plane
    # across a crease or a cell whose signs cannot be separated by its normal.
    links = []
    for axis, (i, j) in enumerate(neighbors):
        similarity = sum(v[i] * v[j] for v in normal)
        good = valid[i] & valid[j] & (similarity > 0.8)
        a, b = i[good], j[good]
        delta = (normal[axis, a] + normal[axis, b]) * 0.5
        # Allow for quantized normals and increase tolerance with curvature.
        tolerance = 0.008 + 0.35 * (1 - similarity[good])
        links.append((a, b, delta, tolerance))

    # Propagate narrow brackets into neighboring cells with few constraints.
    # Keep the old bracket where the local plane estimates disagree.
    lower, upper = lo, hi
    for _ in range(8):
        new_lo, new_hi = lower.copy(), upper.copy()
        for i, j, delta, tol in links:
            new_lo[i] = np.maximum(new_lo[i], lower[j] + delta - tol)
            new_lo[j] = np.maximum(new_lo[j], lower[i] - delta - tol)
            new_hi[i] = np.minimum(new_hi[i], upper[j] + delta + tol)
            new_hi[j] = np.minimum(new_hi[j], upper[i] - delta + tol)
        ok = new_lo < new_hi
        lower = np.where(ok, new_lo, lower)
        upper = np.where(ok, new_hi, upper)

    # Relax the neighboring distance differences together. A light anchor
    # prevents drift on broad flat patches. Clamp to the original sign bounds.
    d = (lower + upper) * 0.5
    anchor = 0.02
    rhs = anchor * d
    divisor = np.full_like(d, 1 + anchor)
    for i, j, delta, _ in links:
        divisor[i] += 1
        divisor[j] += 1
        rhs[i] += delta
        rhs[j] -= delta
    margin = 0.01 * (hi - lo)
    for _ in range(8):
        total = rhs + d
        for i, j, _, _ in links:
            total[i] += d[j]
            total[j] += d[i]
        d = np.clip(total / divisor, lo + margin, hi - margin)
    return d


def _crossings(axis, normal, distance, valid, neighbors):
    """Share each edge crossing among up to four cells, even across a crease."""
    estimates = {}
    for i in np.flatnonzero(CORNERS[:, axis] == 0):
        along = distance.copy()
        for k in np.flatnonzero(CORNERS[i]):
            along -= normal[k]
        weight = valid & (normal[axis] != 0)
        along[~weight] = 0
        np.divide(along, normal[axis], out=along, where=weight)
        estimates[i] = (along.clip(0, 1), weight.astype(np.float32))

    # Pair across the two perpendicular axes in turn. Each endpoint pair
    # gets the same accumulated sum and count. Boundary edges need fewer votes.
    for direction, (left, right) in enumerate(neighbors):
        if direction == axis:
            continue
        bit = 1 << direction
        for i in estimates:
            if i & bit:
                continue
            for high, low in zip(estimates[i | bit], estimates[i]):
                high[left] = low[right] = high[left] + low[right]
    for i, (total, count) in estimates.items():
        # No feasible plane touched this edge. Fall back to its midpoint.
        yield i, np.divide(total, count, out=np.full_like(total, 0.5), where=count > 0)


def guided_offsets(n, ids, masks, normals):
    """Estimate uint8 offsets from sparse leaf data, independent of stored positions."""
    if not len(ids):
        return np.empty((0, 3), np.uint8)
    normal = np.ascontiguousarray(normals.T, dtype=np.float32)
    origin = normal.sum(axis=0) * 0.5
    lo, hi = _bounds(masks, normal, origin)
    valid = hi - lo > 1e-4
    neighbors = list(_neighbors(n, ids, masks))
    distance = _fit(normal, neighbors, lo, hi, valid) + origin
    pos = np.zeros_like(normal)
    count = np.zeros(len(ids), np.float32)
    for axis in range(3):
        for i, t in _crossings(axis, normal, distance, valid, neighbors):
            j = i | (1 << axis)
            cut = ((masks >> int(i)) ^ (masks >> int(j))) & 1
            for k in np.flatnonzero(CORNERS[i]):
                pos[k] += cut
            pos[axis] += cut * t
            count += cut
    # Match the saved 8-bit convention. Stay strictly inside each source cell.
    return np.rint(255 * pos.T / count[:, None]).clip(1, 254).astype(np.uint8)
