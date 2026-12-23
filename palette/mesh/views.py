"""Pictures for judging a shape: shaded views with coordinates on the borders."""

import numpy as np
from PIL import Image, ImageDraw

from .clean import vertex_normals

# name: yaw, pitch, center, span
VIEWS = {
    "front": (0, 0, (0, 0, 0), 2.1),
    "back": (180, 0, (0, 0, 0), 2.1),
    "left": (90, 0, (0, 0, 0), 2.1),
    "right": (-90, 0, (0, 0, 0), 2.1),
    "top": (0, 80, (0, 0, 0), 2.1),
}


def shade(points, faces, view, size=600, colors=None):
    """Orthographic render. `colors(face ids, weights)` returns RGB, otherwise the clay is gray."""
    yaw, pitch, center, span = view
    a, e = np.radians(yaw), np.radians(pitch)
    right = np.array([np.cos(a), 0, -np.sin(a)])
    toward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    up = np.cross(toward, right)
    q = points - np.asarray(center, float)
    scale = size / span
    screen = np.column_stack((q @ right * scale + size / 2, size / 2 - q @ up * scale))
    corners = screen[faces]
    low = np.maximum(np.ceil(corners.min(1)).astype(np.int64), 0)
    high = np.minimum(np.floor(corners.max(1)).astype(np.int64), size - 1)
    width, height = np.maximum(high - low + 1, 0).T
    count = width * height
    f = np.repeat(np.arange(len(faces)), count)
    dy, dx = np.divmod(np.arange(len(f)) - np.repeat(np.cumsum(count) - count, count), width[f])
    x, y = low[f, 0] + dx, low[f, 1] + dy
    p0, p1, p2 = corners[f].transpose(1, 0, 2)
    u, v, d = p1 - p0, p2 - p0, np.column_stack((x, y)) - p0
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det
        t = (d[:, 1] * u[:, 0] - d[:, 0] * u[:, 1]) / det
    inside = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
    f, x, y = f[inside], x[inside], y[inside]
    w = np.column_stack((1 - s - t, s, t))[inside]
    order = np.argsort(((q @ toward)[faces[f]] * w).sum(1), kind="stable")
    owner = np.full((size, size), -1)
    owner[y[order], x[order]] = order
    hit = owner >= 0
    f, w = f[owner[hit]], w[owner[hit]]
    n = np.einsum("ij,ijk->ik", w, vertex_normals(points, faces)[faces[f]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    key = np.clip(n @ (right * -0.55 + up * 0.6 + toward * 0.58), 0, 1)
    rim = np.clip(n @ (right * 0.8 + up * 0.1 - toward * 0.2), 0, 1)
    image = np.full((size, size, 3), 60.0)
    if colors is None:
        image[hit] = (50 + 175 * key + 40 * rim)[:, None]
    else:
        image[hit] = colors(f, w) * (0.55 + 0.5 * key + 0.1 * rim)[:, None]
    picture = Image.fromarray(image.clip(0, 255).astype(np.uint8))
    _rulers(picture, view)
    return picture


def _rulers(picture, view):
    """Write the model coordinates along the borders, so a spot can be read off the picture."""
    yaw, pitch, center, span = view
    size, draw = picture.width, ImageDraw.Draw(picture)
    step = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1) if span / s <= 11)
    turned = round(yaw / 90) % 4
    axis, sign, middle = (("x", 1, center[0]), ("z", -1, center[2]), ("x", -1, center[0]), ("z", 1, center[2]))[turned]
    if yaw % 90 == 0:
        for value in np.arange(np.ceil((middle - span / 2) / step), (middle + span / 2) / step) * step:
            at = size / 2 + sign * (value - middle) * size / span
            draw.line((at, size - 8, at, size), fill="yellow")
            draw.text((at + 2, size - 20), f"{axis}{value:.2f}".rstrip("0").rstrip("."), fill="yellow")
    if pitch == 0:
        for value in np.arange(np.ceil((center[1] - span / 2) / step), (center[1] + span / 2) / step) * step:
            at = size / 2 - (value - center[1]) * size / span
            draw.line((0, at, 8, at), fill="yellow")
            draw.text((10, at - 6), f"y{value:.2f}".rstrip("0").rstrip("."), fill="yellow")


def painted(glb):
    """Points, faces and a color function for a textured GLB."""
    from .albedo import read_paint
    from .preview import bilinear

    triangles, uv, pixels = read_paint(glb)
    points, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return points, faces.reshape(-1, 3), lambda f, w: bilinear(pixels, np.einsum("ij,ijk->ik", w, uv[f]))


def read_colors(glb, points):
    """The paint of a textured GLB at each of the points, 0-1."""
    from scipy.spatial import cKDTree

    from .albedo import read_paint
    from .finish import texels

    triangles, uv, pixels = read_paint(glb)
    places, colors, size = [], [], 1024
    faces = np.arange(len(triangles) * 3).reshape(-1, 3)
    for (y, x), f, w in texels(uv.reshape(-1, 2), faces, size):
        places.append(np.einsum("ij,ijk->ik", w, triangles[f]))
        colors.append(pixels[y * len(pixels) // size, x * pixels.shape[1] // size, :3])
    near = cKDTree(np.concatenate(places)).query(points, workers=-1)[1]
    return np.concatenate(colors)[near].astype(np.float32) / 255


def sheet(pictures, columns, path):
    width, height = max(p.width for p in pictures), max(p.height for p in pictures)
    result = Image.new("RGB", (width * columns, height * -(-len(pictures) // columns)), "white")
    for i, picture in enumerate(pictures):
        result.paste(picture, (i % columns * width, i // columns * height))
    result.save(path)
