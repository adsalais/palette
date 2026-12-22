"""Adaptive zero-set sampling and a compressed solid linear octree."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import storage
from .reconstruction import CORNERS, FACE_BITS, guided_offsets

BOUND = 1.01
VERSION = 3
EMPTY, FULL, SURFACE = 0, 1, 2
BLOCK = 16_384


def save_npz(path, *, compress=True, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            writer = np.savez_compressed if compress else np.savez
            writer(f, **arrays)
            f.close()
            Path(f.name).replace(path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def chunks(n, size=BLOCK):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def stride(n):
    return np.array([1, n, n * n], np.int32)


def xyz(ids, n):
    return (ids[:, None] // stride(n)) % n


def morton(points):
    """Interleave 10 bits per coordinate (up to 1024 cells per axis)."""
    x = points.astype(np.uint32)
    for shift, mask in [(16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249)]:
        x = (x | (x << shift)) & mask
    return x[:, 0] | x[:, 1] << 1 | x[:, 2] << 2


def unmorton(ids):
    x = (ids[:, None] >> np.arange(3, dtype=np.uint32)) & 0x09249249
    for shift, mask in [(2, 0x030C30C3), (4, 0x0300F00F), (8, 0x030000FF), (16, 0x3FF)]:
        x = (x | (x >> shift)) & mask
    return x.astype(np.int32)


def oct_encode(normals):
    # Octahedral unit-vector encoding, 16 bits per normal.
    p = normals / np.maximum(np.abs(normals).sum(axis=1, keepdims=True), 1e-20)
    uv = p[:, :2]
    folded = (1 - abs(uv[:, ::-1])) * np.where(uv < 0, -1, 1)
    return np.rint(127 * np.where(p[:, 2:] < 0, folded, uv)).astype(np.int8)


def oct_decode(uv):
    xy = uv.astype(np.float32) / 127
    z = 1 - abs(xy).sum(axis=1, keepdims=True)
    xy -= np.where(xy < 0, -1, 1) * np.maximum(-z, 0)
    v = np.column_stack((xy, z))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def attributes(values):
    """One surface-net vertex per leaf, mean of interpolated edge crossings."""
    val = np.ascontiguousarray(values.T)
    offset = np.zeros((3, len(values)), np.float32)
    count = np.zeros(len(values), np.int32)
    gradient = np.zeros_like(offset)
    for axis in range(3):
        for i in np.flatnonzero(CORNERS[:, axis] == 0):
            a, b = val[i], val[i | (1 << axis)]
            diff = a - b
            gradient[axis] += diff
            cut = (a > 0) != (b > 0)
            for k in np.flatnonzero(CORNERS[i]):
                offset[k] += cut
            offset[axis] += np.divide(a, diff, where=cut, out=np.zeros_like(a))
            count += cut
    pos = np.rint(255 * offset / count).clip(1, 254).T.astype(np.uint8)
    # Only ambiguous cells need the direction of their last crossing.
    weak = np.flatnonzero(np.abs(gradient).sum(axis=0) < 1e-12)
    if len(weak):
        for axis in range(3):
            for i in np.flatnonzero(CORNERS[:, axis] == 0):
                a, b = val[i, weak], val[i | (1 << axis), weak]
                cut = (a > 0) != (b > 0)
                gradient[:, weak[cut]] = 0
                gradient[axis, weak[cut]] = np.sign(a[cut] - b[cut])
    return pos, oct_encode(gradient.T)


def evaluate(field, coords, n):
    points = coords.astype(np.float32) * (2 * BOUND / n) - BOUND
    samples = np.asarray(field(points), dtype=np.float32).reshape(-1)
    if len(samples) != len(coords) or not np.isfinite(samples).all():
        raise ValueError("Invalid decoder output (check weights, precision and input)")
    return samples


class CornerCache:
    """Lazy 8³ tiles per level. Coarser grids own their shared samples."""

    def __init__(self, field, n, parent=None):
        self.field, self.n, self.parent = field, n, parent
        width = n // 8 + 1
        self.pitch = stride(width)
        self.index = np.full(width**3, -1, np.int32)
        # At most 256 MiB at 1024, plus 1/4 as much per preceding level.
        # Touch only allocated tiles. Excess samples bypass the cache.
        self.tiles = np.empty((min(width**3, max(4913, n * n // 8)), 512), np.float32)
        self.used = 0

    def lookup(self, coords):
        tile = (coords >> 3) @ self.pitch
        new = np.unique(tile[self.index[tile] < 0])[: len(self.tiles) - self.used]
        end = self.used + len(new)
        self.index[new] = np.arange(self.used, end, dtype=np.int32)
        self.tiles[self.used : end].fill(np.nan)
        self.used = end
        page = self.index[tile]
        slot = (coords & 7) @ stride(8)
        values = self.tiles[page, slot]
        missing = np.isnan(values) | (page < 0)
        if missing.any():
            if self.parent is not None:
                shared = missing & ((coords & 1).sum(axis=1) == 0)
                if shared.any():
                    values[shared] = self.parent.lookup(coords[shared] >> 1)
                fresh = missing & ~shared
            else:
                fresh = missing
            if fresh.any():
                values[fresh] = evaluate(self.field, coords[fresh], self.n)
            store = missing & (page >= 0)
            self.tiles[page[store], slot[store]] = values[store]
        return values


def sample(field, cells, n, step, cache=None):
    """Sample shared corners. A refined parent needs 3^3 points."""
    grid = n + 1
    stencil = np.arange((step + 1) ** 3, dtype=np.int32)
    base = (cells * step) @ stride(grid)
    keys = base[:, None] + xyz(stencil, step + 1) @ stride(grid)
    unique, inverse = np.unique(keys.ravel(), return_inverse=True)
    coords = xyz(unique, grid)
    samples = cache.lookup(coords) if cache else evaluate(field, coords, n)
    values = samples[inverse].reshape(keys.shape)
    if step == 2:
        c = CORNERS @ stride(3)
        values = values[:, c[:, None] + c].reshape(-1, 8)
        cells = (2 * cells[:, None] + CORNERS).reshape(-1, 3)
    masks = np.packbits(values > 0, axis=1, bitorder="little").ravel()
    return cells, masks, values


def neighbors(cells, masks, n):
    """Follow cuts across parent boundaries, including overhangs missed at coarse scale."""
    p = cells // 2
    ids = p @ stride(n // 2)
    for axis, pair in enumerate(FACE_BITS):
        for side, bits in enumerate(pair):
            on_edge = (cells[:, axis] & 1) == side
            inside = p[:, axis] != (n // 2 - 1 if side else 0)
            mixed = masks & bits
            take = on_edge & inside & (mixed != 0) & (mixed != bits)
            yield ids[take] + (2 * side - 1) * stride(n // 2)[axis]


def seed_size(resolution, seed_grid):
    if not 8 <= resolution <= 1024 or not 8 <= seed_grid <= 128:
        raise ValueError("Expected resolution 8..1024 and seed grid 8..128")
    n = resolution
    while n % 2 == 0 and n // 2 >= seed_grid:
        n //= 2
    if n > 128:
        raise ValueError("Resolution must reduce by halving to a seed grid <=128 (e.g. 380, 512, 1024)")
    return n


class Refiner:
    """Advance compatible resolutions of one field in ascending order."""

    def __init__(self, field, seed_grid=64, cache=True):
        self.field, self.seed_grid, self.cache = field, seed_grid, cache
        self.n, self.active, self.samples = 0, None, None
        self.uniform = None

    def resume(self, tree):
        self.n, self.active, self.samples = tree.n, tree.ids, None
        self.uniform = None if len(tree.ids) else tree.root_full

    def extract(self, resolution):
        seed = seed_size(resolution, self.seed_grid)
        if self.n and (self.n >= resolution or seed_size(self.n, self.seed_grid) != seed):
            self.n, self.active, self.samples, self.uniform = 0, None, None, None
        n = self.n * 2 if self.n else seed
        while n <= resolution:
            if self.uniform is not None:
                return empty_tree(resolution, self.uniform)
            if self.cache:
                self.samples = CornerCache(self.field, n, self.samples)
            result = self._level(n, n == resolution)
            self.n = n
            if self.uniform is not None:
                return empty_tree(resolution, self.uniform)
            if result is not None:
                return result
            n *= 2

    def _level(self, n, target):
        active = self.active
        step = 1 if active is None else 2
        pending = np.arange(n**3, dtype=np.int32) if step == 1 else active
        visited = pending
        found, signs, positions, normals = [], [], [], []
        uniform = None
        while len(pending):
            adjacent = []
            for part in chunks(len(pending)):
                cells, masks, values = sample(
                    self.field, xyz(pending[part], n // step), n, step, self.samples
                )
                crossed = (masks != 0) & (masks != 255)
                if not crossed.any():
                    if step == 1 and not found and np.any(values):
                        uniform = bool(masks[0])
                    continue
                cells, masks, values = cells[crossed], masks[crossed], values[crossed]
                found.append(cells @ stride(n))
                if step == 2:
                    adjacent.extend(neighbors(cells, masks, n))
                if target:
                    pos, uv = attributes(values)
                    positions.append(pos)
                    normals.append(uv)
                    signs.append(masks)
            if not adjacent:
                break
            candidates = np.unique(np.concatenate(adjacent))
            pending = np.setdiff1d(candidates, visited, assume_unique=True)
            visited = np.union1d(visited, pending)
        if not found:
            if uniform is not None:
                self.uniform = uniform
                return None
            raise ValueError(f"No surface at {n}. Try increasing --seed-grid or check the input.")
        active = np.concatenate(found)
        print(f"  {n:4}   {len(active):,} surface cells", flush=True)
        if target:
            order = np.argsort(active)
            self.active = active[order]
            return Surface(
                n,
                self.active,
                np.concatenate(signs)[order],
                np.concatenate(positions)[order],
                np.concatenate(normals)[order],
            )
        active.sort()
        self.active = active
        return None


def empty_tree(resolution, full):
    return Surface(
        resolution,
        np.empty(0, np.int32),
        np.empty(0, np.uint8),
        np.empty((0, 3), np.uint8),
        np.empty((0, 2), np.int8),
        root_full=full,
    )


def extract(field, resolution, seed_grid=64):
    """Refine only surface parents. Never allocate a full target volume."""
    return Refiner(field, seed_grid).extract(resolution)


# When a grid has odd width, its last parent along an axis has only a low
# child. That child supplies both outer corner signs along the clipped axis.
_OCTANTS = np.arange(8, dtype=np.uint8)
_BITS = np.uint8(1) << _OCTANTS
_VALID = np.array([sum(1 << i for i in range(8) if not i & clip) for clip in range(8)], np.uint8)
_OUTER = np.array(
    [[sum(1 << j for j in range(8) if (j & ~clip) == i) for i in range(8)] for clip in range(8)],
    np.uint8,
)


def solid_levels(n, codes, signs, stored=None, packed=False):
    """Return mixed parent prefixes and full child masks, finest level first.

    All children of a parent share a corner at its center. Any child without
    a surface is uniform, so that one sign classifies every such sibling.
    Keep propagating outer signs even when a mixed node has eight equal corners.
    """
    levels = []
    cursor = 0
    while n > 1 and len(codes):
        prefix = codes >> 3
        first = np.flatnonzero(np.r_[True, prefix[1:] != prefix[:-1]])
        parents = prefix[first]
        child = (codes & 7).astype(np.uint8)
        occupied = np.bitwise_or.reduceat(_BITS[child], first)
        clip = np.zeros(len(parents), np.uint8)
        if n % 2:
            clip = (unmorton(parents) == n // 2) @ np.array([1, 2, 4], np.uint8)
        uniform = _VALID[clip] & ~occupied
        if stored is None:
            center = (signs[first] >> (7 - child[first])) & 1
            full = uniform * center
            # Propagate the eight outer corners to the next coarser scale.
            selection = _BITS[child]
            if n % 2:
                selection = _OUTER[np.repeat(clip, np.diff(np.r_[first, len(codes)])), child]
            outer = np.bitwise_or.reduceat(signs & selection, first)
            covered = np.bitwise_or.reduceat(selection, first)
            signs = outer | (~covered * center)
        else:
            full = stored[cursor : cursor + len(parents)]
            if len(full) != len(parents):
                raise ValueError("Missing full child masks")
            if packed:
                full = uniform * full
            elif np.any((full != 0) & (full != uniform)):
                raise ValueError("Invalid full child masks")
            cursor += len(parents)
        levels.append((parents, full))
        codes, n = parents, (n + 1) // 2
    if stored is not None and cursor != len(stored):
        raise ValueError("Invalid full child mask count")
    return levels


@dataclass
class MortonLeaves:
    """Archive order, before any vertex fitting or sorting into flat grid order."""

    n: int
    codes: np.ndarray
    masks: np.ndarray
    offsets: np.ndarray | None
    normals: np.ndarray
    root_full: bool
    levels: list
    rgb: np.ndarray | None
    paint: dict
    offset_bits: int
    compression: str
    rgb565: bool

    def positions(self, part):
        if self.offsets is None:
            return storage.MIDPOINTS[self.masks[part]]
        return self.offsets[part]

    @classmethod
    def load(cls, path, *, load_rgb=True):
        with np.load(path, allow_pickle=False) as header:
            n = int(header["resolution"])
            version = int(header["version"])
            if version not in (1, 2, VERSION) or not 8 <= n <= 1024:
                raise ValueError("Invalid octree header")
            bits = int(header["offset_bits"]) if version >= 3 else 8
            compression = str(header["compression"]) if version >= 3 else "deflate"
            root_full = version >= 2 and bool(header["root_full"])
            with storage.open_payload(header, compression) as data:
                masks = data["mask"]
                if masks.ndim != 1 or masks.dtype != np.uint8 or np.any((masks == 0) | (masks == 255)):
                    raise ValueError("Invalid leaf signs")
                if version >= 3:
                    codes, stored = storage.read_branches(n, data["mixed"], data["full"], len(masks))
                else:
                    codes = np.cumsum(data["delta"], dtype=np.uint32)
                    stored = data["full"] if version == 2 else None
                    if stored is not None and (stored.ndim != 1 or stored.dtype != np.uint8):
                        raise ValueError("Invalid full child mask array")
                if len(codes) != len(masks) or (codes >= 1 << 30).any() or (codes[1:] <= codes[:-1]).any():
                    raise ValueError("Invalid Morton ordering")
                if root_full and len(masks):
                    raise ValueError("A full root cannot contain surface cells")
                # Morton codes are unique above. For powers of two the complete
                # coordinate range fits exactly inside n**3 codes.
                if n & (n - 1):
                    if any((unmorton(codes[part]) >= n).any() for part in chunks(len(codes), 65536)):
                        raise ValueError("Invalid octree leaves")
                elif len(codes) and codes[-1] >= n**3:
                    raise ValueError("Invalid octree leaves")
                levels = solid_levels(n, codes, masks, stored, packed=version >= 3)
                rgb = storage.read_rgb(data, len(masks)) if load_rgb else None
                normals = data["normal"]
                if normals.dtype != np.int8 or normals.shape != (len(masks), 2):
                    raise ValueError("Invalid surface normals")
                # Compressed archives made before atlas-only painting kept
                # their settings inside the compressed payload.
                settings = header if "paint" in header else data
                return cls(
                    n,
                    codes,
                    masks,
                    storage.read_offsets(data, masks, bits) if bits else None,
                    normals,
                    root_full,
                    levels,
                    rgb,
                    json.loads(str(settings["paint"])) if "paint" in settings else {},
                    bits,
                    compression,
                    "rgb565" in data,
                )


class Mesh:
    """Common streaming PLY writer for uniform and multi-vertex grids."""

    def ply(self, path):
        """Write under a temporary name, so an interrupted export never looks finished."""
        partial = path.with_name(path.name + ".partial")
        try:
            count = self._ply(partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        return count

    def _ply(self, path):
        vertices = self.vertices()
        normals = oct_decode(self.normals)
        # Stream faces so a high resolution export doesn't need a full index buffer.
        with path.open("wb") as f:
            f.write(
                (
                    "ply\nformat binary_little_endian 1.0\n"
                    f"element vertex {len(vertices)}\n"
                    + "".join(f"property float {a}\n" for a in "x y z nx ny nz".split())
                    + (
                        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                        if self.rgb is not None
                        else ""
                    )
                    + "element face "
                ).encode()
            )
            mark = f.tell()
            f.write(b"0000000000\nproperty list uchar int vertex_indices\nend_header\n")
            for part in chunks(len(vertices)):
                block = np.column_stack((vertices[part], normals[part])).astype("<f4").view(np.uint8)
                if self.rgb is not None:
                    block = np.column_stack((block, self.rgb[part]))
                f.write(block.tobytes())
            count = 0
            for tri in self.triangles():
                faces = np.empty(len(tri), dtype=[("n", "u1"), ("v", "<i4", 3)])
                faces["n"], faces["v"] = 3, tri
                f.write(faces.tobytes())
                count += len(tri)
            f.seek(mark)
            f.write(f"{count:10d}".encode())
        return count


@dataclass
class Surface(Mesh):
    n: int
    ids: np.ndarray
    masks: np.ndarray
    offsets: np.ndarray
    normals: np.ndarray
    root_full: bool = False
    levels: list = field(default_factory=list, repr=False)
    rgb: np.ndarray | None = None
    paint: dict = field(default_factory=dict)
    offset_bits: int = 8
    compression: str = "deflate"
    rgb565: bool = False

    def __post_init__(self):
        if len(self.ids) and self.root_full:
            raise ValueError("A full root cannot contain surface cells")
        if len(self.ids) and not self.levels:
            codes = morton(xyz(self.ids, self.n))
            order = np.argsort(codes)
            self.levels = solid_levels(self.n, codes[order], self.masks[order])

    def save(self, path, metadata):
        codes = morton(xyz(self.ids, self.n))
        order = np.argsort(codes)
        arrays = storage.branches(codes[order], self.levels)
        arrays.update(mask=self.masks[order], normal=self.normals[order])
        if self.offset_bits:
            arrays.update(storage.pack_offsets(self.offsets[order], self.offset_bits))
        if self.rgb is not None:
            if self.rgb.shape != (len(self.ids), 3) or self.rgb.dtype != np.uint8:
                raise ValueError("Expected one uint8 RGB triplet per surface leaf")
            arrays.update(storage.pack_rgb(self.rgb[order], self.rgb565))
        save_npz(
            path,
            version=VERSION,
            root_full=self.root_full,
            resolution=self.n,
            bound=BOUND,
            meta=json.dumps(metadata),
            offset_bits=self.offset_bits,
            compression=self.compression,
            compress=self.compression == "deflate",
            **({"paint": json.dumps(self.paint)} if self.paint else {}),
            **storage.payload(arrays, self.compression),
        )

    def reconstruct(self, method="guided"):
        """Place vertices for an offset-free tree. Stored positions always take priority."""
        if method not in ("midpoint", "guided"):
            raise ValueError(f"Unknown reconstruction method: {method}")
        if self.offset_bits:
            return
        if method == "guided":
            self.offsets = guided_offsets(self.n, self.ids, self.masks, oct_decode(self.normals))
        else:
            self.offsets = storage.MIDPOINTS[self.masks]

    @classmethod
    def load(cls, path, *, reconstruction="guided"):
        raw = MortonLeaves.load(path)
        ids = unmorton(raw.codes) @ stride(raw.n)
        order = np.argsort(ids, kind="stable")
        tree = cls(
            raw.n,
            ids[order],
            raw.masks[order],
            raw.offsets[order] if raw.offset_bits else np.empty((0, 3), np.uint8),
            raw.normals[order],
            root_full=raw.root_full,
            levels=raw.levels,
            rgb=raw.rgb[order] if raw.rgb is not None else None,
            paint=raw.paint,
            offset_bits=raw.offset_bits,
            compression=raw.compression,
            rgb565=raw.rgb565,
        )
        del raw, ids, order
        tree.reconstruct(reconstruction)
        return tree

    def classify(self, cells):
        """Classify integer (..., 3) voxel indices as EMPTY, FULL or SURFACE."""
        p = np.asarray(cells)
        if p.shape[-1:] != (3,) or not np.issubdtype(p.dtype, np.integer):
            raise ValueError("Expected integer (x, y, z) voxel indices")
        points = p.reshape(-1, 3)
        active = np.flatnonzero(((points >= 0) & (points < self.n)).all(axis=1))
        result = np.full(len(points), EMPTY, np.uint8)
        if self.root_full:
            result[active] = FULL
        elif len(self.ids):
            inside = points[active].astype(np.int32)
            ids = inside @ stride(self.n)
            idx = np.searchsorted(self.ids, ids).clip(max=len(self.ids) - 1)
            mixed = self.ids[idx] == ids
            result[active[mixed]] = SURFACE
            active = active[~mixed]
            codes = morton(inside[~mixed])
            # The first mixed ancestor of a uniform cell records its state.
            for parents, full in self.levels:
                if not len(active):
                    break
                prefix = codes >> 3
                idx = np.searchsorted(parents, prefix).clip(max=len(parents) - 1)
                hit = parents[idx] == prefix
                result[active[hit]] = (full[idx[hit]] >> (codes[hit] & 7)) & 1
                active, codes = active[~hit], prefix[~hit]
        return result.reshape(p.shape[:-1])

    def contains(self, points):
        """Test model-space points, approximating each surface cell by its tangent plane."""
        p = np.asarray(points, dtype=np.float64)
        if p.shape[-1:] != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected finite (x, y, z) points")
        grid = (p.reshape(-1, 3).clip(-2 * BOUND, 2 * BOUND) + BOUND) * (self.n / (2 * BOUND))
        cells = np.floor(grid).astype(np.int32)
        state = self.classify(cells)
        inside = state == FULL
        mixed = state == SURFACE
        if mixed.any():
            idx = np.searchsorted(self.ids, cells[mixed] @ stride(self.n))
            local = grid[mixed] - cells[mixed] - self.offsets[idx] / 255
            inside[mixed] = (local * oct_decode(self.normals[idx])).sum(axis=1) <= 0
        return inside.reshape(p.shape[:-1])

    def vertices(self):
        points = xyz(self.ids, self.n).astype(np.float32)
        points += self.offsets.astype(np.float32) / 255
        return points * (2 * BOUND / self.n) - BOUND

    def triangles(self):
        """Join four neighboring leaves around each sign-changing grid edge."""
        for part in chunks(len(self.ids), 65536):
            ids = self.ids[part]
            cells = xyz(ids, self.n)
            mask = self.masks[part]
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                cut = ((mask ^ (mask >> (1 << a))) & 1).astype(bool)
                cut &= (cells[:, b] > 0) & (cells[:, c] > 0)
                if not cut.any():
                    continue
                u, v = stride(self.n)[[b, c]]
                keys = ids[cut, None] - np.array([0, u, u + v, v], np.int32)
                quad = np.searchsorted(self.ids, keys).astype(np.int32)
                if not np.array_equal(self.ids[quad], keys):
                    raise ValueError("Inconsistent surface crossings between neighboring cells")
                reverse = (mask[cut] & 1) == 0
                quad[reverse] = quad[reverse, ::-1]
                yield quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
