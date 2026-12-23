"""Take painted shadows out of the texture and give the engine an occlusion map instead."""

import numpy as np

# Wider than the spacing of the surface points, so that no ray slips between them.
CELL = 0.0065


def occlusion(points, normals, directions=96, cell=CELL):
    """How open each surface point is to the light from all around: 0 hidden, 1 free.

    Looks at the dense surface from many directions and keeps the nearest depth in each cell.
    """
    points, normals = np.asarray(points, np.float32), np.asarray(normals, np.float32)
    # Evenly spread directions on a sphere.
    k = np.arange(directions) + 0.5
    up, turn = 1 - 2 * k / directions, k * np.pi * (1 + 5**0.5)
    flat = np.sqrt(1 - up * up)
    light = np.zeros(len(points), np.float32)
    total = np.full(len(points), 1e-6, np.float32)
    for way in np.column_stack((flat * np.cos(turn), up, flat * np.sin(turn))).astype(np.float32):
        side = np.cross(way, np.eye(3, dtype=np.float32)[np.argmin(np.abs(way))])
        side /= np.linalg.norm(side)
        spot = np.column_stack((points @ side, points @ np.cross(way, side)))
        spot = ((spot - spot.min(0)) / cell).astype(np.int64)
        width = spot[:, 0].max() + 1
        at, height = spot[:, 1] * width + spot[:, 0], points @ way
        top = np.full(at.max() + 1, -np.inf, np.float32)
        np.maximum.at(top, at, height)
        cos = normals @ way
        facing = cos > 0.15
        # A tilted surface rises within its own cell.
        slack = cell * (1.5 + 1.5 * np.sqrt(1 - cos[facing].clip(0, 1) ** 2) / cos[facing])
        light[facing] += cos[facing] * (top[at[facing]] <= height[facing] + slack)
        total[facing] += cos[facing]
    return light / total


def lift_shadows(image, openness, points, faces, uv):
    """Replace paint that is dark where the shape is hidden by the color around it.

    Dark paint on an open surface is a real color: a tattoo, a pupil, black leather.
    """
    from .finish import fill_unpainted

    value = image.max(2)
    hidden = np.clip((0.85 - openness) / 0.2, 0, 1)
    share = hidden * np.clip((0.55 - value) / 0.25, 0, 1)
    # The brownish rim of a shadow must not serve as the color to spread.
    trusted = (hidden < 0.2) & (value > 0.3) | (value > 0.6)
    clean = fill_unpainted(image, trusted, points, faces, uv)
    # Never darken, and never touch anything that is not a shadow.
    clean = np.maximum(clean, image)
    return image + (clean - image) * share[..., None]


def spread(values, surface_points, points, faces, uv, size):
    """Carry one or more values per dense surface point into texture space."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    from .finish import texels

    tree, values = cKDTree(surface_points), np.asarray(values, np.float32)
    result = np.zeros((size, size, *values.shape[1:]), np.float32)
    used = np.zeros((size, size), bool)
    for at, f, w in texels(uv, faces, size):
        near = tree.query(np.einsum("ij,ijk->ik", w, points[faces[f]]), k=4, workers=-1)[1]
        result[at] = values[near].mean(1)
        used[at] = True
    return result[tuple(distance_transform_edt(~used, return_distances=False, return_indices=True))]
