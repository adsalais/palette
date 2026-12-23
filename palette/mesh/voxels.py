"""Sculpt shape, color and material together in a sparse octree of voxels.

The space is cut in 64^3 boxes. A box near the surface holds a brick of 8^3 cells, or eight smaller
boxes, and so on: level 0 is a grid of 512, level 3 one of 4096. Everything else is one number,
inside or outside, so memory follows the area and the detail of the surface, not the volume.

A brick stores 9^3 samples: the distance to the surface (negative inside), a relief, a color, how much
of the color was painted here, metalness and roughness. Shapes come from `shapes.py`.

The relief decides what goes where. The mesh is made from the distance alone. The normal and occlusion
maps are baked from distance and relief, so engravings, hair and pores cost no triangles.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .surface import BOUND

TOP = 64  # boxes along an axis
LEVELS = 4
FINE = TOP * 8 << (LEVELS - 1)  # smallest cells along an axis
UNIT = 2 * BOUND / FINE
FAR = 0.04
OUTSIDE, INSIDE, SPLIT = -1, -2, -3
CORNER = np.array(np.meshgrid(*[np.arange(9)] * 3, indexing="ij"), np.int32).reshape(3, -1).T
OCTANT = np.array([[i & 1, i >> 1 & 1, i >> 2 & 1] for i in range(8)], np.int32)
STEPS = np.array([81, 9, 1])
GRID = np.array(np.meshgrid(*[np.arange(-1, 10)] * 3, indexing="ij"), np.int32).reshape(3, -1).T
RIM = ((GRID < 0) | (GRID > 8)).any(1)


def cell_size(level):
    return UNIT * (1 << (LEVELS - 1 - level))


class Samples:
    """What a region or color function sees: one row per voxel sample."""

    def __init__(self, voxels, slots):
        self._voxels, self._slots = voxels, slots
        self.pos = voxels.positions(slots).reshape(-1, 3)
        self.x, self.y, self.z = self.pos.T
        self.side = np.abs(self.x)

    @property
    def rgb(self):
        """Current colors, 0-1."""
        return self._voxels.rgb[self._slots].reshape(-1, 3).astype(np.float32) / 255

    @property
    def distance(self):
        return self._voxels.dist[self._slots].ravel()

    @property
    def metal(self):
        return self._voxels.metal[self._slots].ravel() / np.float32(255)

    @property
    def normal(self):
        slope = np.stack(np.gradient(self._voxels.dist[self._slots], axis=(1, 2, 3)), -1).reshape(-1, 3)
        return slope / np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), 1e-9)


class Voxels:
    # name: type, values per sample
    LAYERS = dict(
        dist=(np.float32, ()), relief=(np.float16, ()), rgb=(np.uint8, (3,)),
        edit=(np.uint8, ()), metal=(np.uint8, ()), rough=(np.uint8, ()),
    )

    def __init__(self):
        # First the 64^3 boxes, then groups of eight children. A value is a slot, OUTSIDE, INSIDE, or
        # SPLIT minus the place of the first child.
        self.nodes = np.full(TOP**3, OUTSIDE, np.int32)
        self.at, self.level = np.zeros((0, 3), np.int32), np.zeros(0, np.int8)
        self.alive = np.zeros(0, bool)
        for name, (kind, shape) in self.LAYERS.items():
            setattr(self, name, np.zeros((0, 9, 9, 9, *shape), kind))

    # Storage

    def compact(self):
        """Give the memory of unused slots back."""
        keep = np.flatnonzero(self.alive)
        slot = np.zeros(len(self.alive) + 1, np.int32)
        slot[keep] = np.arange(len(keep))
        self.nodes = np.where(self.nodes >= 0, slot[self.nodes.clip(0)], self.nodes).astype(np.int32)
        for name in ("at", "level", "alive", *self.LAYERS):
            setattr(self, name, getattr(self, name)[keep])

    def save(self, path):
        self.compact()
        np.savez(path, **{name: getattr(self, name) for name in ("nodes", "at", "level", *self.LAYERS)})

    @classmethod
    def load(cls, path):
        v = cls()
        with np.load(path) as data:
            for name in ("nodes", "at", "level", *cls.LAYERS):
                setattr(v, name, data[name])
        v.alive = np.ones(len(v.at), bool)
        return v

    def memory(self):
        return sum(getattr(self, name).nbytes for name in self.LAYERS) + self.nodes.nbytes

    def _allocate(self, at, level):
        """Slots for new bricks. Reuses the slots of bricks that were split."""
        count = len(at)
        free = np.flatnonzero(~self.alive)[:count]
        if len(free) < count:
            old = len(self.alive)
            more = max(count - len(free), old // 4)
            for name in ("at", "level", "alive", *self.LAYERS):
                a = getattr(self, name)
                bigger = np.zeros((old + more, *a.shape[1:]), a.dtype)
                bigger[:old] = a
                setattr(self, name, bigger)
            free = np.concatenate((free, np.arange(old, old + count - len(free))))
        self.at[free], self.level[free], self.alive[free] = at, level, True
        self.rgb[free], self.edit[free], self.metal[free], self.rough[free], self.relief[free] = 0, 0, 0, 204, 0
        return free.astype(np.int32)

    # Places

    def positions(self, slots):
        level = self.level[slots].astype(np.int32)
        first = self.at[slots] * (8 << (LEVELS - 1 - level))[:, None]
        q = first[:, None] + CORNER * (1 << (LEVELS - 1 - level))[:, None, None]
        return (q * UNIT - BOUND).astype(np.float32).reshape(-1, 9, 9, 9, 3)

    def locate(self, q):
        """Node, its value and its level for each smallest cell q."""
        q = np.asarray(q, np.int32).clip(0, FINE - 1)
        top = q >> (LEVELS + 2)
        node = (top[:, 0] * TOP + top[:, 1]) * TOP + top[:, 2]
        value, level = self.nodes[node], np.zeros(len(q), np.int8)
        for depth in range(LEVELS - 1):
            below = np.flatnonzero(value <= SPLIT)
            if not len(below):
                break
            octant = (q[below] >> (LEVELS + 1 - depth) & 1) @ [1, 2, 4]
            node[below] = SPLIT - value[below] + octant
            value[below] = self.nodes[node[below]]
            level[below] += 1
        return node, value, level

    def _corners(self, points):
        """For trilinear sampling: slots, uniform values, flat corner numbers and weights."""
        q = (np.asarray(points, np.float64) + BOUND) / UNIT
        q = q.clip(0, FINE - 1e-6)
        _, value, level = self.locate(np.floor(q))
        slot = np.maximum(value, 0)
        scale = (1 << (LEVELS - 1 - level.astype(np.int32)))[:, None]
        local = (q - self.at[slot] * 8 * scale) / scale if len(self.at) else q * 0
        low = np.floor(local).clip(0, 7).astype(np.int32)
        f = (local - low).clip(0, 1).astype(np.float32)
        corner = (low[:, None] + OCTANT) @ STEPS
        weight = np.where(OCTANT, f[:, None], 1 - f[:, None]).prod(2)
        return value, slot, corner, weight

    def sample(self, points, *names):
        """Interpolated layers at model points. Colors and materials are 0-1."""
        value, slot, corner, weight = self._corners(points)
        result = []
        for name in names:
            layer = getattr(self, name)
            layer = layer.reshape(len(layer), 729, -1)
            v = np.einsum("ij,ijk->ik", weight, layer[slot[:, None], corner].astype(np.float32))
            if name == "dist":
                v[value == OUTSIDE], v[value == INSIDE] = FAR, -FAR
            else:
                v[value < 0] = 0
                if name != "relief":
                    v /= 255
            result.append(v if v.shape[1] > 1 else v[:, 0])
        return result if len(names) > 1 else result[0]

    def distance(self, points):
        return self.sample(points, "dist")

    def hit(self, start, way, reach=2.5):
        """The first surface point from `start` along `way`."""
        way = np.asarray(way, float) / np.linalg.norm(way)
        t = np.arange(0, reach, cell_size(0) / 4)
        d = self.distance(np.asarray(start, float) + t[:, None] * way)
        inside = np.flatnonzero(d < 0)
        if not len(inside):
            raise ValueError(f"No surface from {start} along {way}")
        i = max(inside[0], 1)
        return start + way * (t[i - 1] + (t[i] - t[i - 1]) * d[i - 1] / max(d[i - 1] - d[i], 1e-9))

    def front(self, x, y):
        """The frontmost surface point at (x, y)."""
        return self.hit(np.array([x, y, 1.0]), (0, 0, -1))

    def along(self, points, lift=0.0, way=(0, 0, -1)):
        """Lay the (x, y) points of a path on the front of the model, `lift` above the surface."""
        way = np.asarray(way, float)
        return [self.front(*p[:2]) - way * (lift if len(p) < 3 else p[2]) for p in points]

    # Detail

    def _children(self, nodes, at):
        """Numbers and places of the children of split nodes."""
        first = SPLIT - self.nodes[nodes]
        return (first[:, None] + np.arange(8)).ravel(), (at[:, None] * 2 + OCTANT).reshape(-1, 3)

    def _split(self, nodes, at, level):
        """Replace boxes of `level` by eight halves. Bricks are interpolated."""
        value = self.nodes[nodes].copy()
        first = len(self.nodes) + 8 * np.arange(len(nodes))
        self.nodes = np.concatenate((self.nodes, np.repeat(np.where(value < 0, value, OUTSIDE), 8).astype(np.int32)))
        self.nodes[nodes] = SPLIT - first
        for part in np.array_split(np.flatnonzero(value >= 0), max(1, (value >= 0).sum() // 512)):
            if not len(part):
                continue
            old = value[part]
            data = {name: self._halve(getattr(self, name)[old], old if name == "dist" else None) for name in self.LAYERS}
            # Children that the surface does not come near are one number.
            d = data["dist"].reshape(len(data["dist"]), -1)
            near = (np.abs(d).min(1) < 5 * cell_size(level + 1)) | ((d < 0).any(1) & (d >= 0).any(1))
            places = (first[part][:, None] + np.arange(8)).ravel()
            self.nodes[places] = np.where(d[:, 0] < 0, INSIDE, OUTSIDE)
            self.alive[old] = False
            slots = self._allocate((at[part][:, None] * 2 + OCTANT).reshape(-1, 3)[near], level + 1)
            for name, values in data.items():
                getattr(self, name)[slots] = values[near]
            self.nodes[places[near]] = slots

    def _halve(self, a, slots):
        """Bricks at twice the resolution, eight for each. Distances use a cubic, so no facets show."""
        fine = a.astype(np.float32)
        if slots is not None:
            fine = self._with_border(slots, a)
        for axis in (1, 2, 3):
            fine = np.moveaxis(fine, axis, 1)
            if slots is not None:
                own = fine[:, 1:-1]
                mid = (9 * (fine[:, 1:-2] + fine[:, 2:-1]) - fine[:, :-3] - fine[:, 3:]) / 16
            else:
                own, mid = fine, (fine[:, 1:] + fine[:, :-1]) / 2
            longer = np.empty((len(fine), 17, *fine.shape[2:]), np.float32)
            longer[:, ::2], longer[:, 1::2] = own, mid
            fine = np.moveaxis(longer, 1, axis)
        parts = [fine[:, 8 * x : 8 * x + 9, 8 * y : 8 * y + 9, 8 * z : 8 * z + 9] for x, y, z in OCTANT]
        result = np.stack(parts, 1).reshape(-1, *parts[0].shape[1:])
        return result.astype(a.dtype) if a.dtype.kind == "f" else np.rint(result).astype(a.dtype)

    def _rim(self, slots):
        """Where to read the samples just outside bricks."""
        level = self.level[slots].astype(np.int32)
        q = (self.at[slots][:, None] * 8 + GRID[RIM]) * (1 << (LEVELS - 1 - level))[:, None, None]
        value, slot, corner, weight = self._corners(q.reshape(-1, 3) * UNIT - BOUND)
        return value < 0, slot[:, None].astype(np.int64) * 729 + corner, weight

    def _with_border(self, slots, own, rim=None):
        """The distances of bricks with one more sample on every side."""
        empty, corner, weight = rim or self._rim(slots)
        own = own.reshape(len(slots), -1)
        full = np.empty((len(slots), 1331), np.float32)
        full[:, ~RIM] = own
        v = (self.dist.reshape(-1)[corner] * weight).sum(1).reshape(len(slots), -1)
        # Beyond the stored band, repeat the last value instead of jumping to a constant.
        full[:, RIM] = np.where(empty.reshape(v.shape), own[:, GRID[RIM].clip(0, 8) @ STEPS], v)
        return full.reshape(-1, 11, 11, 11)

    def ensure(self, shape, level, fill=None):
        """Give the border of `shape` bricks of at least `level`. `fill` is for the boxes deep inside it."""
        size = 2 * BOUND / TOP
        low = np.floor((np.asarray(shape.low) + BOUND) / size - 0.5).clip(0, TOP - 1).astype(int)
        high = np.floor((np.asarray(shape.high) + BOUND) / size + 0.5).clip(0, TOP - 1).astype(int)
        at = np.stack(np.meshgrid(*[np.arange(a, b + 1) for a, b in zip(low, high)], indexing="ij"), -1)
        at = at.reshape(-1, 3).astype(np.int32)
        nodes = (at[:, 0] * TOP + at[:, 1]) * TOP + at[:, 2]
        for depth in range(LEVELS):
            width = size / (1 << depth)
            d = shape((at + 0.5) * width - BOUND)[0]
            radius = width * 0.87
            near = np.abs(d) < radius * 1.3 + 3 * width / 8
            if fill is not None:
                # Not the ones near the border: they get bricks, which must keep the true distance.
                deep = (d < -radius) & ~near & (self.nodes[nodes] == (OUTSIDE if fill == INSIDE else INSIDE))
                self.nodes[nodes[deep]] = fill
            if fill is not None:  # empty boxes may hide in one that was split
                near |= (d < 0) & (self.nodes[nodes] <= SPLIT)
            if fill is None:  # refine what is there
                near = d < radius * 1.1
            nodes, at = nodes[near], at[near]
            value = self.nodes[nodes]
            if fill is None:
                keep = value != OUTSIDE
                keep &= value != INSIDE
                nodes, at, value = nodes[keep], at[keep], value[keep]
            if fill is not None:
                # Deep boxes only had to be opened. Do not refine them.
                keep = (np.abs(d[near]) < radius * 1.3 + 3 * width / 8) | (value <= SPLIT)
                nodes, at, value = nodes[keep], at[keep], value[keep]
            whole = value > SPLIT
            if depth < level and whole.any():
                self._split(nodes[whole], at[whole], depth)
            elif depth >= level:
                # Finer boxes may exist already: go on until all of them have bricks.
                new = whole & (value < 0)
                slots = self._allocate(at[new], depth)
                self.dist[slots] = np.where(value[new] == INSIDE, -FAR, FAR)[:, None, None, None]
                self.nodes[nodes[new]] = slots
                nodes, at = nodes[~whole], at[~whole]
            if not len(nodes):
                return
            nodes, at = self._children(nodes, at)

    def refine(self, shape, level=1):
        """Halve the cells of the surface inside `shape` until they are at `level`."""
        self.ensure(shape, level)

    def _reached(self, low, high):
        width = (2 * BOUND / TOP / (1 << self.level.astype(np.int32)))[:, None]
        start = self.at * width - BOUND
        return np.flatnonzero(self.alive & (start < high).all(1) & (start + width > low).all(1))

    def _each(self, slots, work, size=256):
        """Run `work` on a few bricks at a time, on several cores. NumPy lets them run together.

        Shapes and regions must not multiply float matrices with `@` here, see `shapes._turned`.
        """
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(work, [slots[i : i + size] for i in range(0, len(slots), size)]))

    # Brushes

    def add(self, shape, rgb, metal=0.0, rough=0.8, blend=0.0, level=1, mirror=False, dark=None):
        """Join a solid to the model, with its own color (0-255) and material.

        `blend` is the width of a soft transition: 0 for gear, 0.01 to 0.03 for flesh. `dark` is the
        color in the grooves of the shape. `rgb` may be a function of the samples.
        """
        for shape in (shape, shape.mirrored()) if mirror else (shape,):
            self.ensure(shape, level, INSIDE)
            self._combine(shape, rgb, metal, rough, blend, dark, 1)

    def cut(self, shape, rgb=None, metal=0.0, rough=0.8, blend=0.0, level=1, mirror=False):
        """Remove a solid from the model. `rgb` colors the new surface."""
        for shape in (shape, shape.mirrored()) if mirror else (shape,):
            self.ensure(shape, level, OUTSIDE)
            self._combine(shape, rgb, metal, rough, blend, None, -1)

    def _combine(self, shape, rgb, metal, rough, blend, dark, sign):
        margin = blend + 4 * cell_size(0)
        slots = self._reached(np.asarray(shape.low) - margin, np.asarray(shape.high) + margin)
        width = 2 * BOUND / TOP / (1 << self.level[slots].astype(np.int32))
        away = shape((self.at[slots] + 0.5) * width[:, None] - BOUND)[0]
        slots = slots[away < width * 1.2 + margin]

        def work(slots):
            p = Samples(self, slots)
            d, shade = shape(p.pos)
            old, new = p.distance * sign, d.astype(np.float32)
            if blend:
                h = np.clip(0.5 + 0.5 * (old - new) / blend, 0, 1)
                result = old + h * (new - old) - blend * h * (1 - h)
            else:
                width = np.repeat(cell_size(self.level[slots].astype(np.int32)), 729)
                h = np.clip(0.5 + (old - new) / width, 0, 1)
                result = np.minimum(old, new)
            self.dist[slots] = (result * sign).clip(-FAR, FAR).reshape(-1, 9, 9, 9)
            # A new solid starts smooth.
            self.relief[slots] *= 1 - h.reshape(-1, 9, 9, 9)
            if rgb is not None:
                color = np.asarray(rgb(p) if callable(rgb) else rgb, np.float32)
                if dark is not None:
                    color = color + np.asarray(shade, np.float32)[:, None] * (np.asarray(dark, np.float32) - color)
                self._cover(slots, h, color, metal, rough)

        self._each(slots, work)

    def _cover(self, slots, share, rgb=None, metal=None, rough=None):
        share = np.asarray(share, np.float32).reshape(-1, 9, 9, 9)

        def mix(name, value):
            layer = getattr(self, name)
            old = layer[slots].astype(np.float32)
            s = share[..., None] if old.ndim == 5 else share
            value = np.asarray(value, np.float32)
            value = value.reshape(old.shape) if value.ndim == old.ndim - 3 and value.ndim else value
            layer[slots] = np.rint(old + s * (value - old)).clip(0, 255)

        if rgb is not None:
            rgb = np.asarray(rgb, np.float32)
            mix("rgb", rgb.reshape(-1, 9, 9, 9, 3) if rgb.ndim == 2 else rgb)
            mix("edit", 255.0)
        if metal is not None:
            mix("metal", 255.0 * metal)
        if rough is not None:
            mix("rough", 255.0 * rough)

    def paint(self, region, rgb=None, metal=None, rough=None, inside=None):
        """Change color or material. `region` is a function of the samples that returns 0 to 1.

        `inside` is a shape that limits it, with a soft border. This is also much faster.
        """

        def work(slots):
            p = Samples(self, slots)
            share = self._within(inside, p, region(p))
            if share.any():
                self._cover(slots, share, rgb(p) if callable(rgb) else rgb, metal, rough)

        self._each(self._reached(*self._box(inside)), work)

    def swell(self, region, height, inside=None, relief=False):
        """Raise the surface by `height` where `region` is 1. Negative carves. At most 0.02.

        With `relief` it goes to the normal map and not to the mesh. Use it for anything flatter than
        about 0.003 that does not show in the outline.
        """
        if abs(height) > 0.02:
            raise ValueError("Use add or cut for more than 0.02")

        def work(slots):
            p = Samples(self, slots)
            share = self._within(inside, p, region(p)).reshape(-1, 9, 9, 9)
            if relief:
                self.relief[slots] += (height * share).astype(np.float16)
            else:
                self.dist[slots] -= height * share

        self._each(self._reached(*self._box(inside)), work)

    @staticmethod
    def _within(shape, p, share):
        """Fade a region out toward the border of a shape."""
        share = np.broadcast_to(np.asarray(share, np.float32), len(p.pos))
        return share if shape is None else share * np.clip(-shape(p.pos)[0] / 0.006, 0, 1)

    @staticmethod
    def _box(shape):
        return (-np.full(3, BOUND), np.full(3, BOUND)) if shape is None else (shape.low, shape.high)

    def smooth(self, region, rounds=10, inside=None):
        """Even out the surface where `region` is 1."""
        slots = self._reached(*(np.asarray(e, float) for e in self._box(inside)))
        d = np.abs(self.dist[slots]).reshape(len(slots), -1).min(1)
        slots = slots[d < 2 * cell_size(0)]
        share = np.concatenate(
            [self._within(inside, p, region(p)) for p in (Samples(self, s) for s in np.array_split(slots, len(slots) // 512 + 1))]
        ).reshape(-1, 9, 9, 9)
        slots, share = slots[share.any((1, 2, 3))], share[share.any((1, 2, 3))]
        parts = np.array_split(np.arange(len(slots)), len(slots) // 2048 + 1)
        ties = self._ties(slots)
        rims = [self._rim(slots[part]) for part in parts]
        for _ in range(rounds):
            for part, rim in zip(parts, rims):
                w = self._with_border(slots[part], self.dist[slots[part]], rim)
                c = w[:, 1:-1, 1:-1, 1:-1]
                mean = w[:, 2:, 1:-1, 1:-1] + w[:, :-2, 1:-1, 1:-1] + w[:, 1:-1, 2:, 1:-1]
                mean = mean + w[:, 1:-1, :-2, 1:-1] + w[:, 1:-1, 1:-1, 2:] + w[:, 1:-1, 1:-1, :-2]
                self.dist[slots[part]] = c + share[part] * 0.8 * (mean / 6 - c)
            self._tie(ties)

    def join(self):
        """Make the samples that bricks share equal. The finest brick decides."""
        self._tie(self._ties(np.flatnonzero(self.alive)))
        # Where a coarse brick touches a fine one, the extra samples follow the coarse one: no steps.
        rim = np.flatnonzero(((CORNER == 0) | (CORNER == 8)).any(1))
        for level in range(1, LEVELS):
            slots = np.flatnonzero(self.alive & (self.level == level))
            if not len(slots):
                continue
            scale = 1 << (LEVELS - 1 - level)
            q = ((self.at[slots][:, None] * 8 + CORNER[rim]) * scale).reshape(-1, 3)
            low, found = np.full(len(q), level, np.int8), np.zeros((len(q), 3), np.int32)
            for step in OCTANT - 1:
                _, value, deep = self.locate(q + step)
                better = (value >= 0) & (deep < low)
                low[better], found[better] = deep[better], (q + step)[better]
            hang = np.flatnonzero(low < level)
            # Just inside the coarse brick, so that its own samples are read.
            points = np.clip(q[hang], found[hang] + 1e-4, found[hang] + 1 - 1e-4) * UNIT - BOUND
            place = (slots[:, None].astype(np.int64) * 729 + rim).ravel()[hang]
            for name in ("dist", "relief") if self.relief.shape == self.dist.shape else ("dist",):
                getattr(self, name).reshape(-1)[place] = self.sample(points, name)

    def _ties(self, slots):
        """Shared samples, as flat numbers: which one to copy, and where to."""
        rim = np.flatnonzero(((CORNER == 0) | (CORNER == 8)).any(1))
        level = self.level[slots].astype(np.int32)
        q = (self.at[slots][:, None] * 8 + CORNER[rim]) << (LEVELS - 1 - level)[:, None, None]
        q = q.reshape(-1, 3).astype(np.int64)
        key = ((q[:, 0] * (FINE + 1) + q[:, 1]) * (FINE + 1) + q[:, 2]) * LEVELS + LEVELS - 1 - np.repeat(level, len(rim))
        order = np.argsort(key)
        key = key[order] // LEVELS
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        place = (slots[:, None].astype(np.int64) * 729 + rim).ravel()[order]
        return np.repeat(place[first], np.diff(np.r_[first, len(order)])), place

    def _tie(self, ties):
        source, place = ties
        for layer in (self.dist, self.relief) if self.relief.shape == self.dist.shape else (self.dist,):
            flat = layer.reshape(-1)
            flat[place] = flat[source]

    def prune(self):
        """Forget the bricks that new solids have buried."""
        places = np.flatnonzero(self.nodes >= 0)
        slots = self.nodes[places]
        d = self.dist[slots].reshape(len(slots), -1)
        width = cell_size(self.level[slots].astype(np.int32))
        buried = np.abs(d).min(1) > np.maximum(3 * width, 0.004)
        buried &= (d < 0).all(1) | (d >= 0).all(1)
        self.nodes[places[buried]] = np.where(d[buried, 0] < 0, INSIDE, OUTSIDE)
        self.alive[slots[buried]] = False

    def simplified(self, tolerance):
        """The same shape in the coarsest cells that keep it within `tolerance`. Only for `mesh`.

        This is what decides between mesh and texture: a form that coarse cells cannot follow keeps
        its fine cells, and so its triangles. Anything flatter is left to the baked maps.
        """
        v = Voxels()
        v.nodes, v.at, v.level, v.alive = self.nodes.copy(), self.at.copy(), self.level.copy(), self.alive.copy()
        v.dist = self.dist.copy()
        v.relief = np.zeros((len(v.dist), 1, 1, 1), np.float16)
        # Split boxes of each level.
        at = np.stack(np.unravel_index(np.arange(TOP**3), (TOP,) * 3), -1).astype(np.int32)
        levels, nodes = [], np.arange(TOP**3)
        for _ in range(LEVELS - 1):
            split = v.nodes[nodes] <= SPLIT
            nodes, at = nodes[split], at[split]
            levels.append((nodes, at))
            nodes, at = v._children(nodes, at)
        for level in range(LEVELS - 2, -1, -1):
            nodes, at = levels[level]
            for part in np.array_split(np.arange(len(nodes)), len(nodes) // 256 + 1):
                kids = (SPLIT - v.nodes[nodes[part]])[:, None] + np.arange(8)
                value = v.nodes[kids]
                ready = (value > SPLIT).all(1)
                part, value = part[ready], value[ready]
                fine = np.empty((len(part), 17, 17, 17), np.float32)
                # Uniform boxes first: on a shared face, the brick knows the distance.
                for bricks in (False, True):
                    for o, (x, y, z) in enumerate(OCTANT * 8):
                        rows = np.flatnonzero((value[:, o] >= 0) == bricks)
                        kid = value[rows, o]
                        d = v.dist[kid] if bricks else np.where(kid == INSIDE, -FAR, FAR)[:, None, None, None]
                        fine[rows, x : x + 9, y : y + 9, z : z + 9] = d
                coarse = guess = fine[:, ::2, ::2, ::2]
                for axis in (1, 2, 3):
                    g = np.moveaxis(guess, axis, 1)
                    longer = np.empty((len(g), 17, *g.shape[2:]), np.float32)
                    longer[:, ::2], longer[:, 1::2] = g, (g[:, 1:] + g[:, :-1]) / 2
                    guess = np.moveaxis(longer, 1, axis)
                wrong = (np.abs(guess - fine) > tolerance) & (np.abs(fine) < 1.5 * cell_size(level))
                good = np.flatnonzero(~wrong.any((1, 2, 3)))
                old = value[good].ravel()
                v.alive[old[old >= 0]] = False
                # The first brick of each group of eight takes the new one.
                has = (value[good] >= 0).any(1)
                first = value[good][np.arange(len(good)), (value[good] >= 0).argmax(1)]
                v.dist[first[has]] = coarse[good][has]
                v.at[first[has]], v.level[first[has]], v.alive[first[has]] = at[part[good]][has], level, True
                v.nodes[nodes[part[good]]] = np.where(has, first, value[good][:, 0])
        return v

    # Mesh

    def mesh(self, relief=False):
        """A closed triangle mesh, also where bricks of different levels meet.

        Every edge that crosses the surface gives a polygon of the three or four cells around it.
        """
        self.join()
        slots = np.flatnonzero(self.alive)
        field = self.dist - self.relief if relief else self.dist
        flat = (field < 0).reshape(len(field), -1)
        slots = slots[flat[slots].any(1) & ~flat[slots].all(1)]
        ring = np.zeros((3, 4, 3), np.int32)
        for a in range(3):
            ring[a, [1, 2], (a + 1) % 3] = -1
            ring[a, [2, 3], (a + 2) % 3] = -1
        found = []
        for axis in range(3):
            others = [o for o in range(3) if o != axis]
            for part in np.array_split(slots, len(slots) // 4096 + 1):
                d = np.moveaxis(field[part], axis + 1, 1)
                a, b = d[:, :-1], d[:, 1:]
                s, i, j, k = np.nonzero((a < 0) != (b < 0))
                start = np.empty((len(s), 3), np.int32)
                start[:, axis], start[:, others[0]], start[:, others[1]] = i, j, k
                level = self.level[part[s]].astype(np.int32)
                a, b = a[s, i, j, k], b[s, i, j, k]
                q = (self.at[part[s]] * 8 + start) << (LEVELS - 1 - level)[:, None]
                around = q[:, None] + ring[axis]
                _, value, deep = (v.reshape(-1, 4) for v in self.locate(around.reshape(-1, 3)))
                # Where a finer brick touches the edge, that brick has the same edge in halves.
                keep = ~((value >= 0) & (deep > level[:, None])).any(1)
                q, level, a, b, around, value, deep = (e[keep] for e in (q, level, a, b, around, value, deep))
                deep = deep.astype(np.int64)
                cell = around.clip(0, FINE - 1) >> np.where(value >= 0, LEVELS - 1 - deep, LEVELS + 2 - deep)[..., None]
                kind = np.where(value >= 0, deep, LEVELS + deep)
                ids = ((kind * FINE + cell[..., 0]) * FINE + cell[..., 1]) * FINE + cell[..., 2]
                long = q.astype(np.int64)
                key = (((long[:, 0] * (FINE + 1) + long[:, 1]) * (FINE + 1) + long[:, 2]) * 3 + axis) * LEVELS + level
                cross = q.astype(np.float32)
                cross[:, axis] += a / (a - b) * (1 << (LEVELS - 1 - level))
                found.append((key, ids, cross, a < 0))
        key, ids, cross, out = (np.concatenate([f[k] for f in found]) for k in range(4))
        del found, field
        once = np.unique(key, return_index=True)[1]
        ids, cross, out = ids[once], cross[once], out[once]
        names, quad = np.unique(ids, return_inverse=True)
        quad = quad.reshape(-1, 4)
        del ids, key
        # A cell can appear twice around one edge. Count the edge once for it.
        new = np.ones(quad.shape, bool)
        for k in range(1, 4):
            new[:, k] = (quad[:, k : k + 1] != quad[:, :k]).all(1)
        who, count = quad[new], np.repeat(np.arange(len(quad)), new.sum(1))
        total = np.bincount(who, minlength=len(names))
        points = np.column_stack([np.bincount(who, cross[count, c], len(names)) for c in range(3)]) / total[:, None]
        quad[~out] = quad[~out, ::-1]
        faces = np.concatenate((quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]))
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (a != c)]
        return points * UNIT - BOUND, faces


def from_surface(tree, surface, colors=None):
    """Voxels of a clean surface. `tree` is the octree it came from, which knows inside from outside.

    `colors(points)` gives their paint, 0-1.
    """
    from scipy.spatial import cKDTree

    v = Voxels()
    size, cell = 2 * BOUND / TOP, cell_size(0)
    reach = np.array(np.meshgrid(*[[-6, 0, 6]] * 3)).reshape(3, -1).T * cell
    at = np.unique(np.concatenate([np.unique(((surface.points + r + BOUND) // size).astype(np.int32), axis=0) for r in reach]), axis=0)
    at = at[((at >= 0) & (at < TOP)).all(1)]
    centers = np.stack(np.meshgrid(*[np.arange(TOP)] * 3, indexing="ij"), -1).reshape(-1, 3)
    v.nodes[tree.classify(centers * 8 + 4) == 1] = INSIDE
    slots = v._allocate(at, 0)
    v.nodes[(at[:, 0] * TOP + at[:, 1]) * TOP + at[:, 2]] = slots
    q = (at[:, None] * 8 + CORNER).reshape(-1, 3)
    key = (q[:, 0] * 513 + q[:, 1]) * 513 + q[:, 2]
    _, first, same = np.unique(key, return_index=True, return_inverse=True)
    q = q[first]
    p = q * cell - BOUND
    far, near = cKDTree(surface.points).query(p, k=4, workers=-1)
    normals = surface.normals[near]
    away = np.einsum("ijk,ijk->ij", p[:, None] - surface.points[near], normals)
    weight = (np.einsum("ijk,ik->ij", normals, normals[:, 0]) > 0.3) / (far**2 + (cell / 4) ** 2)
    d = (away * weight).sum(1) / weight.sum(1)
    state = tree.classify(np.minimum(q, 511))
    sure = (far[:, 0] > 1.6 * cell) & (state != 2)
    d = np.where(sure, np.where(state == 1, -1, 1) * far[:, 0], d)
    v.dist[slots] = d.clip(-FAR, FAR)[same.ravel()].reshape(-1, 9, 9, 9)
    if colors is not None:
        rgb = np.zeros((len(p), 3), np.uint8)
        close = far[:, 0] < 4 * cell
        rgb[close] = np.rint(colors(p[close]) * 255)
        v.rgb[slots] = rgb[same.ravel()].reshape(-1, 9, 9, 9, 3)
    return v
