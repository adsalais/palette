"""Sculpt shape, color and material together in a sparse octree of voxels.

The space is cut in 64^3 boxes. A box near the surface holds a brick of 8^3 cells, or eight smaller
boxes, and so on: level 0 is a grid of 512, level 3 one of 4096. Everything else is one number,
inside or outside, so memory follows the area and the detail of the surface, not the volume.

A brick stores 9^3 samples: the distance to the surface (negative inside), a relief, a color, how much
of the color was painted here, metalness and roughness. A layer that is the same everywhere in a brick
takes one value. Shapes come from `shapes.py`.

The mesh of a game model is made from the distance alone. What it loses when triangles are saved goes to its
textures, which are read from the voxels again. The relief never costs triangles: it is only in the textures.

The work is done in Rust, in `native/`. Only the functions that a recipe gives, for colors and
regions, run in Python, a few bricks at a time.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import numpy as np

from ._native import Octree, pieces
from .surface import BOUND, oct_decode, xyz

TOP = 64  # boxes along an axis
LEVELS = 4
FINE = TOP * 8 << (LEVELS - 1)  # smallest cells along an axis
UNIT = 2 * BOUND / FINE


def cell_size(level):
    return UNIT * (1 << (LEVELS - 1 - level))


def _rows(points):
    return np.ascontiguousarray(np.asarray(points, np.float32).reshape(-1, 3))


class Samples:
    """What a region or color function sees: one row per voxel sample."""

    def __init__(self, tree, slots):
        self._tree, self._slots = tree, slots

    @cached_property
    def pos(self):
        return self._tree.positions(self._slots)

    x = property(lambda self: self.pos[:, 0])
    y = property(lambda self: self.pos[:, 1])
    z = property(lambda self: self.pos[:, 2])
    side = property(lambda self: np.abs(self.pos[:, 0]))

    @cached_property
    def rgb(self):
        """Current colors, 0-1."""
        return self._tree.layer(self._slots, "rgb")

    @cached_property
    def distance(self):
        return self._tree.layer(self._slots, "distance")

    @cached_property
    def metal(self):
        return self._tree.layer(self._slots, "metal")

    @cached_property
    def normal(self):
        return self._tree.normals(self._slots)


class Voxels:
    def __init__(self, tree=None):
        self.tree = tree or Octree()

    # Storage

    def save(self, path):
        self.tree.save(str(path))

    @classmethod
    def load(cls, path):
        return cls(Octree.load(str(path)))

    def memory(self):
        """Bytes in use."""
        return self.tree.memory()

    def levels(self):
        """The number of bricks at each level."""
        return self.tree.levels()

    # Places

    def distance(self, points):
        return self.tree.distance(_rows(points))

    def hit(self, start, way, reach=2.5):
        """The first surface point from `start` along `way`."""
        start, way = np.asarray(start, float), np.asarray(way, float) / np.linalg.norm(way)
        far = self.tree.rays(_rows(start), _rows(way), reach)[0]
        if not np.isfinite(far):
            raise ValueError(f"No surface from {start} along {way}")
        return start + way * far

    def front(self, x, y):
        """The frontmost surface point at (x, y)."""
        return self.hit(np.array([x, y, 1.0]), (0, 0, -1))

    def along(self, points, lift=0.0, way=(0, 0, -1)):
        """Lay the (x, y) points of a path on the front of the model, `lift` above the surface."""
        way = np.asarray(way, float)
        return [self.front(*p[:2]) - way * (lift if len(p) < 3 else p[2]) for p in points]

    def dress(self, paint, fresh=False):
        """Show a paint where nothing was painted here. With `fresh` the voxels also start from its colors."""
        self.tree.dress(paint, fresh)

    def colors(self, points):
        """Color 0-1, metalness and roughness at places."""
        return self.tree.colors(_rows(points))

    # Brushes

    def refine(self, shape, level=1):
        """Halve the cells of the surface inside `shape` until they are at `level`."""
        self.tree.ensure(shape, level)

    def add(self, shape, rgb, metal=0.0, rough=0.8, blend=0.0, level=1, mirror=False, dark=None):
        """Join a solid to the model, with its own color (0-255) and material.

        `blend` is the width of a soft transition: 0 for gear, 0.01 to 0.03 for flesh. `dark` is the
        color in the grooves of the shape. `rgb` may be a function of the samples, or None to keep the
        colors that are there.
        """
        for one in (shape, shape.mirrored()) if mirror else (shape,):
            self._combine(one, rgb, metal, rough, blend, level, dark, 1)

    def cut(self, shape, rgb=None, metal=0.0, rough=0.8, blend=0.0, level=1, mirror=False):
        """Remove a solid from the model. `rgb` colors the new surface."""
        for one in (shape, shape.mirrored()) if mirror else (shape,):
            self._combine(one, rgb, metal, rough, blend, level, None, -1)

    def _combine(self, shape, rgb, metal, rough, blend, level, dark, sign):
        plain = rgb is not None and not callable(rgb)
        color = tuple(map(float, rgb)) if plain else None
        shadow = None if dark is None else tuple(map(float, dark))
        slots, share, shade = self.tree.combine(
            shape, level, blend, sign, color, shadow if plain else None, metal, rough, callable(rgb)
        )
        if not callable(rgb):
            return
        share, shade = share.reshape(-1, 729), shade.reshape(-1, 729)

        def work(part):
            chosen, h = slots[part], share[part].ravel()
            if not h.any():
                return
            colors = np.asarray(rgb(Samples(self.tree, chosen)), np.float32)
            colors = np.broadcast_to(colors, (len(h), 3))
            if dark is not None:
                colors = colors + shade[part].reshape(-1, 1) * (np.asarray(dark, np.float32) - colors)
            self.tree.cover(chosen, h, np.ascontiguousarray(colors, np.float32).ravel(), metal, rough)

        self._each(len(slots), work)

    @staticmethod
    def _each(count, work, size=128):
        """Run `work` on a few bricks at a time, on several cores: NumPy lets them run together.

        Regions must not multiply float matrices with `@`: OpenBLAS 0.3.29 gives wrong products when
        several threads use it. Use np.einsum.
        """
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(work, [np.arange(i, min(i + size, count)) for i in range(0, count, size)]))

    def _region(self, region, inside, work, near=None):
        """Give `work` some bricks and how much of the region each of their samples is in."""
        low, high = (-np.full(3, BOUND), np.full(3, BOUND)) if inside is None else (inside.low, inside.high)
        slots = self.tree.reached(tuple(map(float, low)), tuple(map(float, high)), near)

        def one(part):
            chosen = slots[part]
            fade = None if inside is None else self.tree.within(chosen, inside)
            if fade is not None and not fade.any():
                return
            p = Samples(self.tree, chosen)
            share = np.broadcast_to(np.asarray(region(p), np.float32), 729 * len(chosen))
            share = np.ascontiguousarray(share if fade is None else share * fade)
            if share.any():
                work(chosen, share, p)

        self._each(len(slots), one)

    def paint(self, region, rgb=None, metal=None, rough=None, inside=None):
        """Change color or material. `region` is a function of the samples that returns 0 to 1.

        `inside` is a shape that limits it, with a soft border. This is also much faster.
        """

        def work(slots, share, p):
            colors = rgb(p) if callable(rgb) else rgb
            if colors is not None:
                colors = np.asarray(colors, np.float32)
                if colors.ndim > 1:
                    colors = np.broadcast_to(colors, (len(share), 3))
                colors = np.ascontiguousarray(colors).ravel()
            self.tree.cover(slots, share, colors, metal, rough)

        self._region(region, inside, work)

    def swell(self, region, height, inside=None, relief=False):
        """Raise the surface by `height` where `region` is 1. Negative carves. At most 0.02.

        With `relief` it goes to the normal map and not to the mesh. Use it for anything flatter than
        about 0.003 that does not show in the outline.
        """
        if abs(height) > 0.02:
            raise ValueError("Use add or cut for more than 0.02")

        def work(slots, share, p):
            self.tree.swell(slots, share * np.float32(height), relief)

        self._region(region, inside, work)

    def smooth(self, region, rounds=10, inside=None):
        """Even out the surface where `region` is 1."""
        found = []
        self._region(region, inside, lambda slots, share, p: found.append((slots, share)), 2 * cell_size(0))
        if found:
            slots, share = (np.concatenate(part) for part in zip(*found))
            self.tree.smooth(slots, share, rounds)

    def join(self):
        """Make the samples that bricks share equal. The finest brick decides."""
        self.tree.join()

    def prune(self):
        """Forget the bricks that new solids have buried."""
        self.tree.prune()

    # Results

    def picture(self, view, size=600, clay=False):
        """Draw the voxels themselves. No mesh is made."""
        from PIL import Image

        from .views import rulers

        yaw, pitch, center, span = view
        a, e = np.radians(yaw), np.radians(pitch)
        right = np.array([np.cos(a), 0, -np.sin(a)])
        toward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        axes = np.stack((right, np.cross(toward, right), toward))
        image = self.tree.picture(tuple(map(float, center)), axes.tolist(), span, size, clay)
        result = Image.fromarray(image)
        rulers(result, view)
        return result

    def mesh(self, relief=False):
        """A closed triangle mesh, also where bricks of different levels meet."""
        points, _, faces = self.tree.mesh(relief)
        return points, faces


def from_octree(tree, debris=0.002):
    """The first voxels, straight from a generated octree. Beyond 512 cells per axis its detail is lost.

    Loose pieces smaller than `debris` of the largest one are left out.
    """
    n = tree.n
    keep = pieces(xyz(tree.ids, n), debris)
    points, normals = tree.vertices()[keep], oct_decode(tree.normals[keep])
    # The samples near the surface get bricks. Everywhere else only the middle of a box counts.
    size, margin = 2 * BOUND / TOP, 6 * cell_size(0)
    sides = 2 * np.array(list(np.ndindex(2, 2, 2))) - 1
    corners = [((points + BOUND + margin * side) // size).astype(np.int64) for side in sides]
    boxes = np.unique(np.concatenate([np.unique(c.clip(0, TOP - 1) @ (TOP * TOP, TOP, 1)) for c in corners]))
    grid = np.stack(np.unravel_index(np.arange(TOP**3), (TOP,) * 3), -1)
    local = np.stack(np.unravel_index(np.arange(729), (9,) * 3), -1)
    centers = tree.contains((grid + 0.5) * size - BOUND)

    def inside(part):
        return tree.contains(((grid[part, None] * 8 + local) * cell_size(0) - BOUND).reshape(-1, 3))

    parts = [boxes[i : i + 256] for i in range(0, len(boxes), 256)]
    with ThreadPoolExecutor(8) as pool:
        solid = np.concatenate(list(pool.map(inside, parts))) if parts else np.zeros(0, bool)
    cell = max(2 * BOUND / n, cell_size(0))
    return Voxels(Octree.fill(points, normals, boxes.astype(np.uint32), solid, centers, cell))
