import importlib.util
import unittest

import numpy as np

from palette.mesh.clean import clean, pair_edges, split_joints
from palette.mesh.surface import extract


def ball(center, radius):
    return lambda points: radius - np.linalg.norm(points - center, axis=1)


def surface(field):
    tree = extract(field, 64)
    return tree.vertices(), np.concatenate(list(tree.triangles()))


def box(low, high):
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    faces = np.array([t for a, b, c, d in quads for t in ([a, b, c], [a, c, d])])
    return np.array(low) + corners * (np.array(high) - low), faces


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class CleanTests(unittest.TestCase):
    def test_debris_goes_and_real_parts_stay(self):
        main, part, speck = ball([0, 0, 0], 0.6), ball([0.8, 0, 0], 0.12), ball([0, 0.8, 0], 0.03)
        points, faces = surface(lambda p: np.maximum(np.maximum(main(p), part(p)), speck(p)))
        result = clean(points, faces)
        self.assertEqual(result.dropped, 1)
        self.assertLess(result.points[:, 1].max(), 0.65)
        self.assertGreater(result.points[:, 0].max(), 0.85)
        self.assertTrue((pair_edges(result.points, result.faces) >= 0).all())

    def test_sealed_shell_is_removed(self):
        outer, inner = ball([0, 0, 0], 0.7), ball([0, 0, 0], 0.3)
        points, faces = surface(lambda p: np.minimum(outer(p), -inner(p)))
        result = clean(points, faces)
        self.assertEqual(result.dropped, 1)
        self.assertGreater(np.linalg.norm(result.points, axis=1).min(), 0.6)

    def test_smoothing_keeps_the_shape(self):
        result = clean(*surface(ball([0, 0, 0], 0.7)))
        distance = np.abs(np.linalg.norm(result.points, axis=1) - 0.7)
        self.assertLess(distance.max(), 0.4 * 2.02 / 64)
        outward = result.points / np.linalg.norm(result.points, axis=1, keepdims=True)
        self.assertGreater((result.normals * outward).sum(1).min(), 0.98)

    def test_boxes_touching_along_an_edge_are_separated(self):
        for second in (box([1, 1, 0], [2, 2, 1]), box([-1, 1, 0], [0, 2, 1])):
            a, fa = box([0, 0, 0], [1, 1, 1])
            b, fb = second
            points, ids = np.unique(np.concatenate((a, b)), axis=0, return_inverse=True)
            faces = ids.ravel()[np.concatenate((fa, fb + 8))]
            self.assertEqual(len(points), 14)
            split, faces, twin = split_joints(points, faces)
            self.assertEqual(len(split), 16)
            self.assertTrue((twin >= 0).all())
            self.assertFalse(set(faces[:12].ravel()) & set(faces[12:].ravel()))


if __name__ == "__main__":
    unittest.main()
