"""Brushes for shaping a dense mesh from a script.

Coordinates: Y is up and the subject faces +Z, so +X is on the right of a front view (the
subject's own left). The whole model fits in about -1..1. A brush works on a region: one weight
from 0 to 1 per vertex. Regions are plain arrays, so combine them with *, 1 - r, np.maximum.
"""

import numpy as np

from .clean import vertex_normals


def ramp(low, high, value):
    t = np.clip((value - low) / max(high - low, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def _curve(path, count=40):
    """A smooth curve through the given points."""
    from scipy.interpolate import CubicSpline

    if len(path) < 3:
        return path
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return CubicSpline(at, path)(np.linspace(0, at[-1], count))


class Regions:
    """Ways to select a part of the model. Each returns a weight from 0 to 1 per point."""

    def ball(self, center, radii, soft=0.3):
        """1 inside an ellipsoid, fading to 0 at its border. `soft` is the share that fades."""
        q = (self.points - np.asarray(center, float)) / (np.ones(3) * radii)
        return 1 - ramp(1 - soft, 1, np.linalg.norm(q, axis=1))

    def between(self, axis, low, high, fade=0.03):
        """1 between two heights along "x", "y" or "z"."""
        value = self.points[:, "xyz".index(axis)]
        return ramp(low - fade, low, value) * (1 - ramp(high, high + fade, value))

    def facing(self, direction, limit=0.2):
        """1 where the surface looks toward `direction`, to keep a brush off the back side."""
        d = np.asarray(direction, float)
        return ramp(limit - 0.2, limit + 0.2, self.normals @ (d / np.linalg.norm(d)))

    def front(self, x, y, reach=0.008):
        """The frontmost surface point at (x, y)."""
        away = np.maximum(np.abs(self.points[:, 0] - x), np.abs(self.points[:, 1] - y))
        # Coarse meshes have no point that close. Look a little further before giving up.
        near = away < max(reach, away.min() * 1.5)
        if away.min() > 5 * reach:
            raise ValueError(f"No surface at x={x}, y={y}")
        return np.array([x, y, self.points[near, 2].max()])

    def like(self, rgb, tolerance=0.12):
        """1 where the original paint has this color (0-255), in light or in shadow.

        Multiply it by a `ball` or `between`: the same color may appear elsewhere.
        """
        wanted, paint = np.asarray(rgb, float) / 255, self._smooth_paint()
        tint = paint / (paint.sum(1, keepdims=True) + 0.05) - wanted / (wanted.sum() + 0.05)
        light = np.abs(paint.max(1) - wanted.max())
        return 1 - ramp(tolerance * 0.7, tolerance * 1.3, np.hypot(np.linalg.norm(tint, axis=1), light * 0.2))

    def _smooth_paint(self):
        return self.paint

    def material(self, region, metal=0.0, rough=0.5):
        """Change how a region reflects light without changing its shape: buckles, gems, studs."""
        region = np.asarray(region, float)
        self.metal += region * (metal - self.metal)
        self.rough += region * (rough - self.rough)


# How rough skin, hair and everything else without a material of its own is.
SKIN = 0.8


class Sculpt(Regions):
    # Values stored per vertex. `refine` interpolates them.
    LAYERS = "density", "metal", "rough", "paint", "marked"

    def __init__(self, points, faces, paint=None):
        self.points = np.array(points, np.float64)
        count = len(self.points)
        self.density, self.metal, self.rough = np.zeros(count), np.zeros(count), np.full(count, SKIN)
        self.marked = np.zeros(count)
        # The colors of the original asset, 0-1.
        self.paint = np.full((count, 3), 0.5) if paint is None else np.array(paint, np.float64)
        self.closeups, self.strokes = [], []
        self._connect(faces)

    def _connect(self, faces):
        from scipy.sparse import csr_matrix, diags

        self.faces = np.asarray(faces, np.int64)
        rows, columns = self.faces.ravel(), np.roll(self.faces, -1, axis=1).ravel()
        links = csr_matrix((np.ones(len(rows)), (rows, columns)), (len(self.points),) * 2)
        links = links + links.T
        self._average = (diags(1 / np.maximum(np.asarray(links.sum(1)).ravel(), 1)) @ links).tocsr()

    def refine(self, region, times=1, keep=None):
        """Halve the point spacing where `region` is above 0.5, `times` times.

        The raw surface has a point every 0.004. An eye or a toenail needs two rounds. Regions
        made before this call no longer fit the mesh, so refine first, or pass one as `keep` to
        get it back for the new mesh.
        """
        for _ in range(times):
            faces, count = self.faces, len(self.points)
            split = (region[faces] > 0.5).any(1)
            start, end = faces, np.roll(faces, -1, axis=1)
            key = np.minimum(start, end) * count + np.maximum(start, end)
            edges = np.unique(key[split])
            if not len(edges):
                raise ValueError("The region to refine is empty")
            at = np.searchsorted(edges, key).clip(max=len(edges) - 1)
            cut = edges[at] == key
            middle = count + at
            a, b = edges // count, edges % count
            # Turn each triangle so that its pattern of cut edges matches one of four cases.
            number = cut.sum(1)
            first = np.where(number == 2, (np.argmin(cut, axis=1) + 1) % 3, np.argmax(cut, axis=1))
            turn = (first[:, None] + np.arange(3)) % 3
            v, m = np.take_along_axis(faces, turn, 1), np.take_along_axis(middle, turn, 1)
            v0, v1, v2, m0, m1, m2 = *v.T, *m.T
            patterns = {
                0: ((v0, v1, v2),),
                1: ((v0, m0, v2), (m0, v1, v2)),
                2: ((m0, v1, m1), (v0, m0, m1), (v0, m1, v2)),
                3: ((v0, m0, m2), (m0, v1, m1), (m2, m1, v2), (m0, m1, m2)),
            }
            pieces = [
                np.column_stack(corners)[number == n] for n, parts in patterns.items() for corners in parts
            ]
            self.points = np.concatenate((self.points, (self.points[a] + self.points[b]) / 2))
            for name in self.LAYERS:
                layer = getattr(self, name)
                setattr(self, name, np.concatenate((layer, (layer[a] + layer[b]) / 2)))
            if keep is not None:
                keep = np.concatenate((keep, (keep[a] + keep[b]) / 2))
            region = np.concatenate((region, (region[a] + region[b]) / 2))
            self._connect(np.concatenate(pieces))
        self.smooth(region, 4)
        return keep

    def _smooth_paint(self):
        paint = self.paint
        for _ in range(3):
            paint = self._average @ paint
        return paint

    @property
    def normals(self):
        return vertex_normals(self.points, self.faces)

    # Brushes

    def part(self, region, lift=0.006, groove=0.005, edge=0.012, metal=0.0, rough=0.7, clean=12):
        """Set clothes, armor or jewelry apart from the body, with a material of their own.

        Everything where `region` is above 0.5 rises by `lift`, with a groove of depth `groove`
        around it. `edge` is the width of that step. `clean` rounds even out a ragged border.
        """
        from scipy.spatial import cKDTree

        region = np.clip(np.asarray(region, float), 0, 1)
        for _ in range(clean):
            region = self._average @ region

        def signed():
            inside = region > 0.5
            mixed = self.faces[(inside[self.faces].any(1)) & ~(inside[self.faces].all(1))]
            if not len(mixed):
                raise ValueError("The part is empty or covers everything")
            border = cKDTree(self.points[np.unique(mixed)])
            # Searching only nearby is what makes this fast.
            away = border.query(self.points, distance_upper_bound=2 * edge, workers=-1)[0]
            away = np.where(inside, 1, -1) * np.minimum(away, 2 * edge)
            # The border runs from point to point. Even out its steps.
            for _ in range(6):
                away = self._average @ away
            return away

        region = self.refine((np.abs(signed()) < edge).astype(float), keep=region)
        away = signed()
        self._lift(
            lift * ramp(-edge * 0.1, edge * 0.5, away) - groove * np.exp(-(((away + edge * 0.35) / (edge * 0.35)) ** 2))
        )
        self.smooth((np.abs(away) < edge) * 1.0, 6)
        inside = ramp(-edge * 0.15, edge * 0.15, away)
        self.material(inside, metal, rough)
        self.detail((np.abs(away) < edge) * 0.5)

    def smooth(self, region, rounds=20, shrink=False):
        """Even out bumps. With `shrink`, thin spikes and lumps melt away."""
        ids, rows, weight = self._active(region)
        for _ in range(rounds):
            for step in (0.6,) if shrink else (0.55, -0.57):
                self.points[ids] += step * weight * (rows @ self.points - self.points[ids])

    def _active(self, region):
        ids = np.flatnonzero(region > 1e-3)
        return ids, self._average[ids], np.asarray(region)[ids, None]

    def inflate(self, region, height):
        """Raise the surface along its normals. A negative height carves."""
        self._lift(np.asarray(region) * height)

    def _lift(self, amount, steps=4):
        """Move along evened-out normals in small steps, so tall shapes do not fold over."""
        ids = np.flatnonzero(np.abs(amount) > 1e-7)
        if not len(ids):
            return
        # Work on the touched area only: its points, and a few rings around for the normals.
        near = np.zeros(len(self.points))
        near[ids] = 1
        for _ in range(4):
            near = self._average @ near + near
        used = np.flatnonzero(near)
        local = np.full(len(near), -1)
        local[used] = np.arange(len(used))
        faces = local[self.faces]
        faces = faces[(faces >= 0).all(1)]
        points, rows, own = self.points[used], self._average[used][:, used], local[ids]
        for _ in range(steps):
            normals = vertex_normals(points, faces).astype(np.float64)
            for _ in range(3):
                normals = rows @ normals
            normals = normals[own] / np.maximum(np.linalg.norm(normals[own], axis=1, keepdims=True), 1e-9)
            points[own] += normals * amount[ids, None] / steps
        self.points[ids] = points[own]

    def move(self, region, offset):
        self.points += np.asarray(region)[:, None] * np.asarray(offset, float)

    def scale(self, region, center, factor):
        center = np.asarray(center, float)
        self.points += np.asarray(region)[:, None] * (self.points - center) * (np.ones(3) * factor - 1)

    def turn(self, region, center, axis, degrees):
        """Rotate around an axis through `center`, for example to bend a finger."""
        from scipy.spatial.transform import Rotation

        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        angle = np.asarray(region) * np.radians(degrees)
        center = np.asarray(center, float)
        self.points = center + Rotation.from_rotvec(angle[:, None] * axis).apply(self.points - center)

    def bulge(self, center, radii, region=1.0):
        """Push the surface out to an ellipsoid wherever it lies inside: toes, knuckles, studs."""
        center, radii = np.asarray(center, float), np.ones(3) * radii
        q = (self.points - center) / radii
        length = np.linalg.norm(q, axis=1)
        inside = (length < 1) & (length > 1e-6)
        target = center + q[inside] / length[inside, None] * radii
        # The center must lie in the body. Never pull in a surface that faces it.
        outward = np.einsum("ij,ij->i", self.normals[inside], q[inside]) / length[inside]
        weight = np.broadcast_to(region, len(q))[inside, None] * ramp(0, 0.4, outward)[:, None]
        self.points[inside] += weight * (target - self.points[inside])

    def ridge(self, path, width, height, taper=0.5, strands=0, region=1.0):
        """Raise a band along a line of 3D points: brows, moustaches, seams, folds.

        A negative height carves a groove. `strands` adds that many hair lines across the band.
        """
        from scipy.spatial import cKDTree

        path = _curve(np.asarray(path, float))
        reach = 1.5 * width * max(1, 1 - taper)
        inside = ((self.points > path.min(0) - reach) & (self.points < path.max(0) + reach)).all(1)
        ids = np.flatnonzero(inside)
        points = self.points[ids]
        distance, along, across = np.full(len(ids), np.inf), np.zeros(len(ids)), np.zeros(len(ids))
        # One facing per path step. Per-vertex normals would break the strands apart.
        steps = np.diff(path, axis=0)
        near = cKDTree(points).query((path[1:] + path[:-1]) / 2, k=min(200, len(ids)))[1]
        facing = self.normals[ids][near].mean(1)
        for _ in range(8):
            facing[1:-1] = (facing[:-2] + facing[1:-1] + facing[2:]) / 3
        sides = np.cross(facing, steps)
        sides /= np.maximum(np.linalg.norm(sides, axis=1, keepdims=True), 1e-12)
        lengths = np.linalg.norm(steps, axis=1)
        starts = np.r_[0, np.cumsum(lengths)] / lengths.sum()
        for i, step in enumerate(steps):
            t = np.clip((points - path[i]) @ step / (step @ step), 0, 1)
            off = points - path[i] - t[:, None] * step
            d = np.linalg.norm(off, axis=1)
            closer = d < distance
            distance[closer] = d[closer]
            along[closer] = starts[i] + t[closer] * (starts[i + 1] - starts[i])
            across[closer] = off[closer] @ sides[i]
        band = width * (1 - taper * along)
        profile = np.clip(1 - (distance / band) ** 2, 0, 1) * np.broadcast_to(region, len(self.points))[ids]
        shape = profile * height
        if strands:
            shape += profile * 0.2 * abs(height) * np.cos(across / band * np.pi * strands)
        amount, border = np.zeros(len(self.points)), np.zeros(len(self.points))
        amount[ids], border[ids] = shape, 1 - ramp(0.9, 1.4, distance / band)
        self._lift(amount)
        self.smooth(border, 6)

    def eye(self, x, y, width, height, lid=0.008, depth=0.02):
        """Open an eye that looks to the front: a clean socket, a round eyeball and two lids."""
        a, b = width / 2, height / 2
        front = self.points[:, 2] > self.front(x, y)[2] - 4 * width

        def rings():
            return np.hypot((self.points[:, 0] - x) / a, (self.points[:, 1] - y) / b)

        self.smooth((1 - ramp(1.5, 2.4, rings())) * front, 250, shrink=True)
        around = [(1.2 * a, 0), (-1.2 * a, 0), (0, 1.5 * b), (0, -1.5 * b)]
        rim = np.mean([self.front(x + u, y + v)[2] for u, v in around])
        k = rings()
        ball = rim - depth / 2 + depth * np.sqrt(np.clip(1 - 0.8 * k**2, 0, 1))
        inside = (1 - ramp(0.85, 1, k)) * front
        self.points[:, 2] += inside * (ball - self.points[:, 2])
        k = rings()
        upper = self.points[:, 1] > y
        self.points[:, 2] += np.exp(-(((k - 1.17) / 0.13) ** 2)) * front * lid * np.where(upper, 1, 0.6)
        k = rings()
        self.smooth(ramp(0.8, 0.95, k) * (1 - ramp(1.5, 1.8, k)) * front, 10, shrink=True)

    def mark(self, region):
        """Show a region in cyan in `palette asset show`, to check it before using it."""
        self.marked = np.maximum(self.marked, region)

    def color(self, center, radii, rgb, soft=0.2):
        """Paint an ellipsoid of color (0-255) on the model. Later strokes cover earlier ones."""
        radii = np.broadcast_to(np.asarray(radii, float), 3)
        self.strokes.append((*map(float, center), *radii, *(v / 255 for v in rgb), float(soft)))

    def closeup(self, center, size):
        """Paint the cube of half-width `size` around `center` a second time, large."""
        self.closeups.append((*map(float, center), float(size)))

    def detail(self, region):
        """Give this region about three times its share of the final triangles."""
        self.density = np.maximum(self.density, region)
