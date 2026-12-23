"""Solids for sculpting in voxels.

Each is called with points and returns the distance to its surface, negative inside, and a shade: 1 in
its grooves, 0 on its ridges. `low` and `high` are its box.
"""

import numpy as np


def _turned(p, axes):
    """p @ axes.T, without BLAS: OpenBLAS 0.3.29 gives wrong products when several threads use it."""
    return np.einsum("ij,kj->ik", p, axes)


class Shape:
    def __init__(self, low, high, field):
        self.low, self.high, self.field = np.asarray(low, float), np.asarray(high, float), field

    def __call__(self, points):
        result = self.field(np.asarray(points, np.float32))
        d, shade = result if isinstance(result, tuple) else (result, 0.0)
        return d, np.broadcast_to(np.asarray(shade, np.float32), d.shape)

    def mirrored(self):
        """The same on the other side, x to -x."""
        flip = np.array([-1, 1, 1], np.float32)
        low, high = self.low * flip, self.high * flip
        return Shape(np.minimum(low, high), np.maximum(low, high), lambda p: self.field(p * flip))

    def carved(self, other, blend=0.0):
        """This shape without another one."""

        def field(p):
            (a, shade), (b, _) = self(p), other(p)
            b = -b
            if blend:
                h = np.clip(0.5 + 0.5 * (b - a) / blend, 0, 1)
                return a + h * (b - a) + blend * h * (1 - h), shade
            return np.maximum(a, b), shade

        return Shape(self.low, self.high, field)

    def limited(self, other):
        """Only the part of this shape inside another one."""

        def field(p):
            (a, shade), (b, _) = self(p), other(p)
            return np.maximum(a, b), shade

        return Shape(np.maximum(self.low, other.low), np.minimum(self.high, other.high), field)


def join(shapes, blend=0.0):
    shapes = list(shapes)

    def field(p):
        d, shade = np.full(len(p), 9.0, np.float32), np.zeros(len(p), np.float32)
        for shape in shapes:
            near = ((p > shape.low - 0.06) & (p < shape.high + 0.06)).all(1)
            if not near.any():
                # Far away, the box is a safe estimate.
                d = np.minimum(d, box_distance(p, shape))
                continue
            e = box_distance(p, shape) + 0.01
            s = np.zeros(len(p), np.float32)
            e[near], s[near] = shape(p[near])
            if blend:
                h = np.clip(0.5 + 0.5 * (d - e) / blend, 0, 1)
                d, shade = d + h * (e - d) - blend * h * (1 - h), shade + h * (s - shade)
            else:
                shade = np.where(e < d, s, shade)
                d = np.minimum(d, e)
        return d, shade

    return Shape(np.min([s.low for s in shapes], 0), np.max([s.high for s in shapes], 0), field)


def box_distance(p, shape):
    return np.linalg.norm(np.maximum(np.maximum(shape.low - p, p - shape.high), 0), axis=1).astype(np.float32)


def frame(way, up=(0, 0, 1)):
    """Three unit axes: `way`, across, and as close to `up` as possible."""
    way = np.asarray(way, float) / np.linalg.norm(way)
    up = np.asarray(up, float) - np.dot(up, way) * way
    if np.linalg.norm(up) < 1e-3:
        up = np.eye(3)[np.argmin(np.abs(way))]
        up = up - np.dot(up, way) * way
    up = up / np.linalg.norm(up)
    return np.stack((way, np.cross(up, way), up))


def ball(center, radii, axes=None):
    """An ellipsoid. `axes` are its three directions as rows, see `frame`."""
    center, radii = np.asarray(center, np.float32), np.ones(3, np.float32) * np.asarray(radii, np.float32)
    turn = np.eye(3, dtype=np.float32) if axes is None else np.asarray(axes, np.float32)
    reach = np.full(3, radii.max()) if axes is not None else radii

    def field(p):
        q = _turned(p - center, turn)
        a, b = np.linalg.norm(q / radii, axis=1), np.linalg.norm(q / radii**2, axis=1)
        return np.where(a < 1e-3, -radii.min(), a * (a - 1) / np.maximum(b, 1e-6))

    return Shape(center - reach, center + reach, field)


def block(center, half, edge=0.002, axes=None):
    """A box with rounded edges."""
    center, half = np.asarray(center, np.float32), np.asarray(half, np.float32)
    turn = np.eye(3, dtype=np.float32) if axes is None else np.asarray(axes, np.float32)
    reach = np.abs(turn).T @ half

    def field(p):
        q = np.abs(_turned(p - center, turn)) - half + edge
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - edge

    return Shape(center - reach, center + reach, field)


def disc(center, way, radius, half, edge=0.002):
    """A cylinder of half-height `half` with rounded edges: coins, bolts, plates."""
    axes, center = frame(way).astype(np.float32), np.asarray(center, np.float32)
    reach = np.full(3, np.hypot(radius, half))

    def field(p):
        q = _turned(p - center, axes)
        d = np.column_stack((np.hypot(q[:, 1], q[:, 2]) - radius, np.abs(q[:, 0]) - half)) + edge
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - edge

    return Shape(center - reach, center + reach, field)


def ring(center, way, radius, thick, stretch=0.0, along=(0, 0, 1)):
    """A torus around `way`. `stretch` makes it a chain link, longer in the direction `along`."""
    axes, center = frame(way, along).astype(np.float32), np.asarray(center, np.float32)
    reach = np.full(3, radius + thick + stretch)

    def field(p):
        q = _turned(p - center, axes)
        return np.hypot(np.hypot(q[:, 1], np.maximum(np.abs(q[:, 2]) - stretch, 0)) - radius, q[:, 0]) - thick

    return Shape(center - reach, center + reach, field)


class Path:
    """A smooth curve through points, with a direction and an outside at every place."""

    def __init__(self, points, step=0.002, out=(0, 0, 1)):
        from scipy.interpolate import PchipInterpolator, make_interp_spline
        from scipy.spatial import cKDTree

        points = np.asarray(points, float)
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        fine = np.linspace(0, far[-1], max(int(far[-1] / step), 2) + 1)
        curve = make_interp_spline(far, points, k=min(len(points) - 1, 3))(fine) if len(points) > 3 else (
            PchipInterpolator(far, points)(fine)
        )
        self.length, self.points, self.t = far[-1], curve, fine / far[-1]
        self.way = np.gradient(curve, axis=0)
        self.way /= np.linalg.norm(self.way, axis=1, keepdims=True)
        out = np.broadcast_to(np.asarray(out, float), curve.shape)
        up = out - (out * self.way).sum(1, keepdims=True) * self.way
        self.up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-6)
        self.across = np.cross(self.up, self.way)
        self._tree = cKDTree(curve)

    def local(self, p):
        """Place along the path 0-1, offsets across and outward, and past the ends."""
        i = self._tree.query(p, workers=-1)[1]
        q = p - self.points[i]
        along = np.einsum("ij,ij->i", q, self.way[i])
        t = (self.t[i] + along / self.length).clip(0, 1)
        across, up = (np.einsum("ij,ij->i", q, a[i]) for a in (self.across, self.up))
        past = np.where((i == 0) & (along < 0) | (i == len(self.t) - 1) & (along > 0), along, 0)
        return t, across, up, past


def profile(values, t):
    """Values spread evenly along a path, interpolated."""
    values = np.atleast_1d(np.asarray(values, float))
    return np.interp(t, np.linspace(0, 1, len(values)), values) if len(values) > 1 else np.full(np.shape(t), values[0])


def tube(points, radius, flat=1.0, strands=0, depth=0.25, twist=0.0, out=(0, 0, 1)):
    """A rope along a path: fingers, scars, horns, and with `strands` a lock of hair.

    `radius` is a number or a list from start to end. `flat` is height over width.
    """
    path = points if isinstance(points, Path) else Path(points, out=out)
    widest = np.max(radius) * max(1, flat)

    def field(p):
        t, x, y, past = path.local(p)
        r = np.maximum(profile(radius, t), 1e-4)
        a, b = x / r, y / (r * flat)
        round_ = np.sqrt(a * a + b * b + (past / r) ** 2)
        shade = 0.0
        if strands:
            angle = np.arctan2(b, a) * strands + twist * t * np.pi * 2
            # Rounded valleys, and none on the caps, where they would all meet.
            shade = (0.5 - 0.5 * np.cos(angle)) ** 2 * np.minimum(round_, 1) * np.clip(1 - 2 * np.abs(past) / r, 0, 1)
        return (round_ - 1) * r * min(1, flat) + depth * r * min(1, flat) * shade, shade

    return Shape(path.points.min(0) - widest, path.points.max(0) + widest, field)


def braid(points, width, turns=None, out=(0, 0, 1), flat=0.75):
    """A three-strand plait. `width` is a number or a list from start to end."""
    path = Path(points, step=0.0015, out=out)
    w = profile(width, path.t)
    turns = turns or path.length / (np.mean(w) * 1.9)
    angle = np.cumsum(np.r_[0, np.diff(path.t)] * np.mean(w) / w)
    angle = angle / angle[-1] * turns * 2 * np.pi
    strands = []
    for k in range(3):
        a = angle + k * 2 * np.pi / 3
        offset = (np.sin(a) * w * 0.27)[:, None] * path.across + (np.sin(2 * a) * w * 0.15 * flat)[:, None] * path.up
        strands.append(Path(path.points + offset, step=0.0015, out=out))
    pad = np.max(width) * 0.6

    def field(p):
        d = np.empty((3, len(p)), np.float32)
        fine = np.zeros((3, len(p)), np.float32)
        for k, strand in enumerate(strands):
            t, x, y, past = strand.local(p)
            r = profile(width, t) * 0.255
            fine[k] = (0.5 - 0.5 * np.cos(np.arctan2(y, x) * 5)) ** 2 * np.clip(1 - 2 * np.abs(past) / r, 0, 1)
            d[k] = np.sqrt(x * x + y * y + past * past) - r * (1 - 0.08 * fine[k])
        order = np.sort(d, axis=0)
        gap = np.clip(1 - (order[1] - order[0]) / (np.mean(width) * 0.13), 0, 1)
        own = np.take_along_axis(fine, d.argmin(0)[None], 0)[0]
        return order[0], np.maximum(gap, 0.35 * own)

    return Shape(path.points.min(0) - pad, path.points.max(0) + pad, field)


def chain(points, size, out=(0, 0, 1)):
    """Links along a path. `size` is the width of a link."""
    path = Path(points, out=out)
    radius, thick, stretch = size * 0.36, size * 0.15, size * 0.3
    count = max(int(round(path.length / (2 * (radius + stretch - thick * 0.6)))), 2)
    links = []
    for k, t in enumerate((np.arange(count) + 0.5) / count):
        i = int(t * (len(path.t) - 1))
        side = path.up[i] if k % 2 else path.across[i]
        side = side + 0.35 * (path.across[i] if k % 2 else path.up[i])
        links.append(ring(path.points[i], side, radius, thick, stretch, path.way[i]))
    return join(links)
