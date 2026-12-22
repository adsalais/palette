import importlib.util
import unittest

import numpy as np

from palette.mesh.clean import pair_edges
from palette.mesh.sculpt import Sculpt
from palette.mesh.surface import extract
from palette.mesh.views import shade
from palette.refine import parse_view


def ball():
    tree = extract(lambda p: 0.7 - np.linalg.norm(p, axis=1), 64)
    return Sculpt(tree.vertices(), np.concatenate(list(tree.triangles())))


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class SculptTests(unittest.TestCase):
    def closed(self, s):
        self.assertTrue(np.isfinite(s.points).all())
        self.assertTrue((pair_edges(s.points, s.faces) >= 0).all())

    def test_refine_adds_points_only_there_and_leaves_no_cracks(self):
        s = ball()
        points, faces = len(s.points), len(s.faces)
        s.refine(s.ball((0, 0, 0.7), 0.2), 2)
        self.closed(s)
        added = s.points[points:]
        self.assertGreater(len(added), 500)
        self.assertLess(np.linalg.norm(added - [0, 0, 0.7], axis=1).max(), 0.32)
        # A closed ball keeps F = 2V - 4, however it is split.
        self.assertEqual(len(s.faces), 2 * len(s.points) - 4)
        self.assertGreater(len(s.faces), faces)
        self.assertEqual(len(s.density), len(s.points))
        self.assertLess(np.abs(np.linalg.norm(s.points, axis=1) - 0.7).max(), 0.02)

    def test_brushes_change_their_region_and_nothing_else(self):
        front = np.array([0, 0, 0.7])
        for name, brush in {
            "inflate": lambda s: s.inflate(s.ball(front, 0.2), 0.05),
            "bulge": lambda s: s.bulge(front - [0, 0, 0.05], 0.12),
            "ridge": lambda s: s.ridge([s.front(-0.1, 0), s.front(0, 0.03), s.front(0.1, 0)], 0.06, 0.04, strands=3),
            "eye": lambda s: s.eye(0, 0, 0.16, 0.08),
            "smooth": lambda s: s.smooth(s.ball(front, 0.2), 30, shrink=True),
            "turn": lambda s: s.turn(s.ball(front, 0.2), front, (0, 0, 1), 20),
        }.items():
            with self.subTest(name):
                s = ball()
                before = s.points.copy()
                brush(s)
                self.closed(s)
                moved = np.linalg.norm(s.points - before, axis=1)
                self.assertGreater(moved.max(), 1e-3)
                self.assertLess(moved.max(), 0.1)
                self.assertEqual(moved[before[:, 2] < 0.3].max(), 0)

    def test_inflate_reaches_the_height_and_carves(self):
        for height in (0.05, -0.05):
            s = ball()
            s.inflate(s.ball((0, 0, 0.7), 0.3), height)
            self.assertAlmostEqual(s.front(0, 0, 0.02)[2], 0.7 + height, delta=0.01)

    def test_front_reports_a_missing_surface(self):
        with self.assertRaisesRegex(ValueError, "No surface"):
            ball().front(0.95, 0.95)

    def test_views(self):
        s = ball()
        picture = np.asarray(shade(s.points, s.faces, parse_view("0,10,0,0,0,2"), 100))
        self.assertGreater(picture[50, 50].mean(), 90)
        np.testing.assert_array_equal(picture[5, 50], [60, 60, 60])
        self.assertEqual(parse_view("front")[3], 2.1)
        for bad in ("nowhere", "1,2,3", "0,0,0,0,0,0"):
            with self.assertRaises(ValueError):
                parse_view(bad)


if __name__ == "__main__":
    unittest.main()
