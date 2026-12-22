"""Coarsen a saved solid octree without evaluating its field or meshing its leaves."""

import numpy as np

from .reconstruction import CORNERS, guided_offsets
from .storage import MIDPOINTS
from .surface import (
    FACE_BITS,
    MortonLeaves,
    Surface,
    attributes,
    chunks,
    empty_tree,
    morton,
    oct_decode,
    oct_encode,
    stride,
    unmorton,
    xyz,
)
from .thin import cluster


def lod_resolutions(n, requested=None):
    """Only exact halvings have corners aligned with the original sampling grid."""
    available = []
    width = n
    while width % 2 == 0 and width >= 16:
        width //= 2
        available.append(width)
    if not available:
        raise ValueError(f"No aligned coarser grid of at least 8 cells for resolution {n}")
    if requested is None:
        return [r for r in available if r <= 128][:3] or available[-1:]
    targets = sorted(set(requested), reverse=True)
    if not targets or not set(targets).issubset(available):
        raise ValueError(f"LOD resolutions for a {n} grid must be chosen from {available}")
    return targets


def ambiguous_cells(masks):
    """Count cells with at least one checkerboard face (ambiguous connectivity)."""
    corners = ((np.arange(256)[:, None] >> np.arange(8)) & 1).reshape(256, 2, 2, 2)
    ambiguous = np.zeros(256, bool)
    for axis in (1, 2, 3):
        faces = np.moveaxis(corners, axis, 1).reshape(256, 2, 4)
        diagonal = faces[:, :, 0] + faces[:, :, 3] - faces[:, :, 1] - faces[:, :, 2]
        ambiguous |= (np.abs(diagonal) == 2).any(axis=1)
    return int(ambiguous[masks].sum())


def _hidden_sheet(codes, masks, parents, coarse):
    """A complete inner face opposite all eight outer corners can hide a wall or cavity."""
    if not ((coarse != 0) & (coarse != 255)).any():
        return bool(((masks != 0) & (masks != 255)).any())
    # Check only cells with uniform outer signs. Ordinary tangencies can flip a
    # single midpoint on a curved surface, so require a whole child face.
    for part in chunks(len(codes), 65536):
        children = codes[part]
        outer = coarse[np.searchsorted(parents, children >> 3)]
        uniform = (outer == 0) | (outer == 255)
        changed = masks[part][uniform] ^ outer[uniform]
        slots = children[uniform] & 7
        for axis, (low, high) in enumerate(FACE_BITS):
            inner = np.where(slots & (1 << axis), low, high)
            if ((changed & inner) == inner).any():
                return True
    return False


def _ordered(tree):
    """Use archive order directly when reading from disk."""
    if isinstance(tree, MortonLeaves):
        return tree
    if not isinstance(tree, Surface):
        return MortonLeaves.load(tree)
    codes = morton(xyz(tree.ids, tree.n))
    order = np.argsort(codes, kind="stable")
    return MortonLeaves(
        tree.n,
        codes[order],
        tree.masks[order],
        tree.offsets[order],
        tree.normals[order],
        tree.root_full,
        tree.levels,
        tree.rgb[order] if tree.rgb is not None else None,
        tree.paint,
        tree.offset_bits,
        tree.compression,
        tree.rgb565,
    )


def _parent(codes, masks, values, full, source):
    """Process whole sibling groups together in bounded batches.

    Carry a count, normal sum, local position sum and optional color sum.
    The first pass decodes only one block of fine attributes at a time.
    """
    starts = np.flatnonzero(np.r_[True, (codes[1:] ^ codes[:-1]) >= 8, True])
    outer = np.empty_like(full)
    sums = np.empty((len(full), 7 if source.rgb is None else 10), np.float32)
    for part in chunks(len(full)):
        begin, end = starts[part.start], starts[part.stop]
        idx = slice(begin, end)
        first = starts[part] - begin
        slots = (codes[idx] & 7).astype(np.uint8)
        # Child i contributes corner i. Uniform siblings contribute their full bits.
        outer[part] = np.bitwise_or.reduceat(masks[idx] & (np.uint8(1) << slots), first) | full[part]
        if values is None:
            block = np.empty((end - begin, sums.shape[1]), np.float32)
            block[:, 0] = 1
            block[:, 1:4] = oct_decode(source.normals[idx])
            block[:, 4:7] = source.positions(idx).astype(np.float32) / 255
            if source.rgb is not None:
                block[:, 7:] = source.rgb[idx]
        else:
            block = values[idx].copy()
        block[:, 4:7] += CORNERS[slots] * block[:, :1]
        np.add.reduceat(block, first, axis=0, out=sums[part])
    sums[:, 4:7] *= 0.5
    return outer, sums


def _surface(n, codes, masks, values, reconstruction):
    # A thin feature can be entirely inside a parent whose outer signs agree.
    # Keep it in the reduction, but it has no crossing at this sampling scale.
    active = np.flatnonzero((masks != 0) & (masks != 255))
    if not len(active):
        return empty_tree(n, bool(masks[0] & 1))
    ids = unmorton(codes[active]) @ stride(n)
    order = np.argsort(ids, kind="stable")
    ids, active = ids[order], active[order]
    masks, mean = masks[active], values[active]
    mean[:, 1:] /= mean[:, :1]
    normals = mean[:, 1:4]
    # Nearby opposing sheets can cancel or reverse the mean. Use an outward
    # direction from the coarse corner signs when the votes are unreliable.
    signs = (np.arange(1, 255)[:, None] >> np.arange(8)) & 1
    _, table = attributes(signs.astype(np.float32) - 0.5)
    reference = oct_decode(table[masks - 1])
    alignment = (normals * reference).sum(axis=1)
    normals[alignment < 0.25] = reference[alignment < 0.25]
    encoded = oct_encode(normals)
    if reconstruction == "midpoint":
        offsets = MIDPOINTS[masks]
    else:
        normal = oct_decode(encoded)
        offsets = guided_offsets(n, ids, masks, normal)
        # Preserve subcell detail lost when sampling a coarser grid, e.g. the
        # depth of a flat wall. On curves and creases keep the guided fit.
        planar = (normals * normals).sum(axis=1) > 0.95
        use = planar & (alignment >= 0.25)
        p = offsets[use].astype(np.float32) / 255
        direction = normal[use]
        shift = ((mean[use, 4:7] - p) * direction).sum(axis=1, keepdims=True)
        p += direction * shift
        offsets[use] = np.rint(p * 255).clip(1, 254).astype(np.uint8)
    rgb = np.rint(mean[:, 7:]).clip(0, 255).astype(np.uint8) if mean.shape[1] == 10 else None
    return Surface(n, ids, masks, offsets, encoded, rgb=rgb)


def lods(tree, resolutions=None, *, reconstruction="guided", protect_thin=False):
    """Yield coarser meshes, finest first, in a single bottom-up pass.

    The default selects up to three exact halvings starting at or below 128.
    Pass a path to reduce in archive order, or an already loaded Surface.
    By default every result is a Surface. With protect_thin, ambiguous levels
    may yield a ClusterMesh with multiple vertices per cell.
    """
    tree = _ordered(tree)
    targets = lod_resolutions(tree.n, resolutions)
    if reconstruction not in ("guided", "midpoint"):
        raise ValueError(f"Unknown reconstruction method: {reconstruction}")
    if not len(tree.codes):
        for n in targets:
            yield empty_tree(n, tree.root_full)
        return
    codes, masks, values = tree.codes, tree.masks, None
    n = tree.n
    for parents, full in tree.levels:
        n //= 2
        coarse, sums = _parent(codes, masks, values, full, tree)
        if n in targets:
            mesh = None
            # Only triangulate an intermediate grid, never the full source.
            if (
                protect_thin
                and values is not None
                and ((ambiguous := ambiguous_cells(coarse)) or _hidden_sheet(codes, masks, parents, coarse))
            ):
                fine = _surface(n * 2, codes, masks, values, reconstruction)
                mesh = cluster(fine, ambiguous)
                del fine
            yield mesh if mesh is not None else _surface(n, parents, coarse, sums, reconstruction)
        if n == targets[-1]:
            return
        codes, masks, values = parents, coarse, sums
