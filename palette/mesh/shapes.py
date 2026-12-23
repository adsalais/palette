"""Solids for sculpting in voxels.

Each is called with points and returns the distance to its surface, negative inside, and a shade: 1 in
its grooves, 0 on its ridges. `low` and `high` are its box. They are made in Rust, see `native/`.

A shape of your own is `Shape(low, high, field)`, where `field(points)` returns distances. It must not
use the voxels it is added to.
"""

import numpy as np

from . import _native
from ._native import Shape

__all__ = "Shape", "Path", "ball", "block", "braid", "chain", "disc", "frame", "join", "profile", "ring", "tube"


def _three(value):
    return tuple(np.broadcast_to(np.asarray(value, float), 3).tolist())


def _axes(axes):
    return None if axes is None else np.asarray(axes, float).tolist()


def _values(value):
    return np.atleast_1d(np.asarray(value, float)).tolist()


def join(shapes, blend=0.0):
    """Several shapes as one."""
    return _native.join(list(shapes), blend)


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
    return _native.ball(_three(center), _three(radii), _axes(axes))


def block(center, half, edge=0.002, axes=None):
    """A box with rounded edges."""
    return _native.block(_three(center), _three(half), edge, _axes(axes))


def disc(center, way, radius, half, edge=0.002):
    """A cylinder of half-height `half` with rounded edges: coins, bolts, plates."""
    return _native.disc(_three(center), _axes(frame(way)), radius, half, edge)


def ring(center, way, radius, thick, stretch=0.0, along=(0, 0, 1)):
    """A torus around `way`. `stretch` makes it a chain link, longer in the direction `along`."""
    return _native.ring(_three(center), _axes(frame(way, along)), radius, thick, stretch)


class Path:
    """A smooth curve through points, with a direction and an outside at every place."""

    def __init__(self, points, step=0.002, out=(0, 0, 1)):
        from scipy.interpolate import PchipInterpolator, make_interp_spline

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

    def _native(self):
        parts = self.points, self.t, self.way, self.across, self.up
        return *(np.ascontiguousarray(part, np.float32) for part in parts), float(self.length)


def profile(values, t):
    """Values spread evenly along a path, interpolated."""
    values = np.atleast_1d(np.asarray(values, float))
    return np.interp(t, np.linspace(0, 1, len(values)), values) if len(values) > 1 else np.full(np.shape(t), values[0])


def tube(points, radius, flat=1.0, strands=0, depth=0.25, twist=0.0, out=(0, 0, 1)):
    """A rope along a path: fingers, scars, horns, and with `strands` a lock of hair.

    `radius` is a number or a list from start to end. `flat` is height over width.
    """
    path = points if isinstance(points, Path) else Path(points, out=out)
    return _native.tube(path._native(), _values(radius), flat, strands, depth, twist)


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
        strands.append(Path(path.points + offset, step=0.0015, out=out)._native())
    return _native.braid(strands, _values(width), float(np.mean(width)))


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
