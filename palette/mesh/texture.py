"""Brushes for painting the finished texture from a script, texel by texel.

They use the coordinates and the regions of the sculpting brushes. `points`, `normals` and
`paint` hold one row per used texel.
"""

import numpy as np

from .finish import fill_unpainted, pad, smooth_normals, texels
from .sculpt import Regions, _curve, ramp


class Texture(Regions):
    def __init__(self, image, positions, faces, uv, orm):
        """`image` is 0-1 RGB. `orm` holds occlusion, roughness and metalness, at the same size."""
        self.image, self.mesh = np.array(image, np.float32), (positions, faces, uv)
        parts = list(texels(uv, faces, len(image)))
        self.at = tuple(np.concatenate([part[0][k] for part in parts]) for k in (0, 1))
        face, share = (np.concatenate([part[k] for part in parts]) for k in (1, 2))
        corners = faces[face]
        self.points = np.einsum("ij,ijk->ik", share, positions[corners]).astype(np.float32)
        normals = np.einsum("ij,ijk->ik", share, smooth_normals(positions, faces)[corners])
        self.normals = (normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)).astype(np.float32)
        self.paint = self.image[self.at]
        self.open, self.rough, self.metal = np.array(orm[self.at], np.float32).T.copy()
        self.depth = np.zeros(len(self.points), np.float32)

    def color(self, region, rgb, amount=1.0):
        """Cover a region with one color (0-255)."""
        share = (np.asarray(region) * amount)[:, None]
        self.paint = self.paint + share * (np.asarray(rgb, np.float32) / 255 - self.paint)

    def tint(self, region, rgb, amount=1.0):
        """Change the color of a region and keep its light and dark strokes."""
        value, region = self.paint.max(1), np.asarray(region)
        usual = np.average(value, weights=region + 1e-9)
        target = np.asarray(rgb, np.float32) / 255 * (value / max(usual, 0.05))[:, None]
        self.paint = self.paint + (region * amount)[:, None] * (target.clip(0, 1) - self.paint)

    def light(self, region, factor):
        """Make a region brighter (above 1) or darker."""
        self.paint = (self.paint * (1 + np.asarray(region)[:, None] * (factor - 1))).clip(0, 1)

    def heal(self, region):
        """Replace a blemish by the colors around it."""
        region, image = np.asarray(region), self.image.copy()
        image[self.at] = self.paint
        known = np.zeros(image.shape[:2], bool)
        known[self.at] = region < 0.01
        clean = fill_unpainted(image, known, *self.mesh)[self.at]
        self.paint = self.paint + region[:, None] * (clean - self.paint)

    def mirror(self, region):
        """Copy the paint of the other side (x to -x) into a region."""
        from scipy.spatial import cKDTree

        ids = np.flatnonzero(np.asarray(region) > 0.01)
        near = cKDTree(self.points).query(self.points[ids] * [-1, 1, 1], workers=-1)[1]
        share = np.asarray(region)[ids, None]
        self.paint[ids] += share * (self.paint[near] - self.paint[ids])

    def line(self, path, width, soft=0.4):
        """The region along a line of 3D points: scars, tattoos, seams, wrinkles, chains."""
        path = _curve(np.asarray(path, float))
        result = np.zeros(len(self.points))
        near = ((self.points > path.min(0) - width) & (self.points < path.max(0) + width)).all(1)
        points, distance = self.points[near], np.full(near.sum(), np.inf)
        for start, step in zip(path, np.diff(path, axis=0)):
            t = np.clip((points - start) @ step / (step @ step), 0, 1)
            distance = np.minimum(distance, np.linalg.norm(points - start - t[:, None] * step, axis=1))
        result[near] = 1 - ramp(width / 2 * (1 - soft), width / 2 * (1 + soft), distance)
        return result

    def engrave(self, region, depth=0.004):
        """Turn dark strokes into real grooves for the light: engravings, braids, leather, stitches.

        `depth` is in model units. Not for tattoos, nor for anything that is only a color.
        """
        self.depth = np.maximum(self.depth, np.asarray(region, np.float32) * depth)

    def finish(self):
        """The image, the occlusion-roughness-metalness map and the height map, all 0-1 but the last."""
        from scipy.ndimage import gaussian_filter

        _, faces, uv = self.mesh

        def full(values):
            image = np.zeros((*self.image.shape[:2], *values.shape[1:]), np.float32)
            image[self.at] = values
            return pad(image, faces, uv)

        image = full(self.paint.clip(0, 1))
        orm = full(np.column_stack((self.open, self.rough, self.metal)).clip(0, 1))
        height = None
        if self.depth.any():
            light = gaussian_filter(image.max(2), 1.6)
            stroke = (light - gaussian_filter(light, 14)).clip(-0.3, 0.15) / 0.45
            height = stroke * full(self.depth)
        return image, orm, height
