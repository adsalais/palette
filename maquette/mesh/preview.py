"""Small CPU z-buffer for a shaded mesh preview without OpenGL or a display."""

import numpy as np
from PIL import Image

from .surface import chunks, oct_decode


def bilinear(image, uv):
    """Clamped GLB texture lookup with UV origin at the top left."""
    size = np.array([image.shape[1], image.shape[0]])
    xy = np.clip(uv * size - 0.5, 0, size - 1)
    lo = xy.astype(np.int32)
    x, y = lo.T
    u, v = np.minimum(lo + 1, size - 1).T
    dx, dy = (xy - lo).T[:, :, None]
    top = image[y, x] * (1 - dx) + image[y, u] * dx
    bottom = image[v, x] * (1 - dx) + image[v, u] * dx
    return top * (1 - dy) + bottom * dy


def rasterize(surface, size, *, texture=None):
    view = np.array([[0.866, 0, -0.5], [0.15, -0.954, 0.260], [0.477, 0.300, 0.826]], np.float32)
    points = surface.vertices() @ view.T
    normal = oct_decode(surface.normals) @ view.T
    p = points[:, :2]
    p -= (p.max(0) + p.min(0)) * 0.5
    scale = size * 0.82 / np.ptp(p, axis=0).max()
    points *= scale
    p += size / 2
    z = np.full(size * size, -np.inf, np.float32)
    buf = np.zeros((size * size, 3), np.float32)
    colors = np.zeros_like(buf) if surface.rgb is not None or texture is not None else None
    for faces in surface.triangles():
        # Bound the number of pixel candidates per batch, even for coarse meshes.
        span = int(np.ceil(3 * scale * 2.02 / surface.n)) + 2
        for sl in chunks(len(faces), max(1, 600_000 // span**2)):
            tri = faces[sl]
            a, b, c = points[tri].transpose(1, 0, 2)
            lo = np.ceil(np.minimum(np.minimum(a, b), c)[:, :2]).astype(np.int32)
            hi = np.floor(np.maximum(np.maximum(a, b), c)[:, :2]).astype(np.int32)
            w, h = (hi - lo + 1).T
            length = w * h
            idx = np.repeat(np.arange(len(tri)), length)
            if not len(idx):
                continue
            i = np.arange(len(idx)) - (np.cumsum(length) - length)[idx]
            x = lo[idx, 0] + i % w[idx]
            y = lo[idx, 1] + i // w[idx]
            u, v = b - a, c - a
            dx, dy = x - a[idx, 0], y - a[idx, 1]
            det = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (dx * v[idx, 1] - dy * v[idx, 0]) / det
                t = (dy * u[idx, 0] - dx * u[idx, 1]) / det
                hit = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1.00001)
            j = idx[hit]
            s, t = s[hit].astype(np.float32), t[hit].astype(np.float32)
            depth = a[j, 2] + s * u[j, 2] + t * v[j, 2]
            pixel = (y * size + x)[hit]
            np.maximum.at(z, pixel, depth)
            win = depth == z[pixel]
            n = normal[tri[j[win]]]
            weights = np.column_stack((1 - s - t, s, t))[win]
            buf[pixel[win]] = np.einsum("ijk,ij->ik", n, weights)
            if texture is not None:
                uv, image = texture
                coords = np.einsum("ijk,ij->ik", uv[tri[j[win]]], weights)
                colors[pixel[win]] = bilinear(image, coords)
            elif colors is not None:
                colors[pixel[win]] = np.einsum("ijk,ij->ik", surface.rgb[tri[j[win]]], weights)
    return z.reshape(size, size), buf.reshape(size, size, 3), colors


def render(surface, path, size=512, *, texture=None):
    dim = size * 2
    z, normals, colors = rasterize(surface, dim, texture=texture)
    hit = np.isfinite(z)
    if not hit.any():
        raise ValueError("Surface has no visible triangles")
    n = normals[hit]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    key = np.maximum(0, n @ [-0.54, -0.74, 0.4])
    rim = np.maximum(0, n @ [0.83, -0.4, -0.38])
    spec = np.maximum(0, n @ [-0.325, -0.445, 0.833]) ** 32
    color = (
        np.array([55, 81, 103])
        + key[:, None] * [149, 144, 129]
        + rim[:, None] * [100, 111, 118]
        + spec[:, None] * 48
        - n[:, 1:2] * 12
    )
    if colors is not None:
        light = 0.62 + 0.45 * key + 0.27 * rim - 0.07 * n[:, 1]
        color = colors[hit.ravel()] * light[:, None] + spec[:, None] * 24
    y, x = np.mgrid[:dim, :dim] / dim
    bg = np.array([228, 234, 240]) + y[:, :, None] * 16
    shadow = np.exp(
        -(((x - 0.51) / 0.24) ** 2) - ((y - (np.where(hit)[0].max() / dim + 0.008)) / 0.024) ** 2
    )
    bg -= shadow[:, :, None] * [55, 47, 38]
    bg[hit] = color
    Image.fromarray(bg.clip(0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS).save(
        path
    )


def render_textured(glb, path, size=512):
    """Render a painted GLB with its own texture. This also replaces a gray geometry preview."""
    from .albedo import read_paint
    from .surface import BOUND, oct_encode
    from .thin import ClusterMesh

    triangles, uv, pixels = read_paint(glb)
    # UV seams split vertices. Merge equal positions, so shading stays smooth across them.
    _, shared = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    a, b, c = triangles.transpose(1, 0, 2)
    flat = np.repeat(np.cross(b - a, c - a), 3, axis=0)
    normals = np.column_stack([np.bincount(shared.ravel(), weights=axis) for axis in flat.T])[shared.ravel()]
    faces = np.arange(len(flat)).reshape(-1, 3)
    # The rasterizer sizes its batches from the cell size. Use the longest edge instead.
    edge = max(np.linalg.norm(b - a, axis=1).max(), np.linalg.norm(c - a, axis=1).max(), 1e-6)
    grid = max(1, min(512, int(2 * BOUND / edge)))
    mesh = ClusterMesh(
        grid, triangles.reshape(-1, 3).astype(np.float32), oct_encode(normals), faces, None, 0, 0, 0
    )
    render(mesh, path, size, texture=(uv.reshape(-1, 2), pixels))
