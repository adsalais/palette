import importlib.util
import unittest

import numpy as np

from palette.mesh.clean import clean, vertex_normals
from palette.mesh.occlusion import lift_shadows, occlusion
from palette.mesh.sculpt import Sculpt
from palette.mesh.surface import extract
from palette.mesh.texture import Texture


def sheet(steps=9):
    """A flat square from -0.4 to 0.4 that looks to +Z and fills the picture."""
    grid = np.linspace(-0.4, 0.4, steps)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    i = (np.arange(steps - 1)[:, None] * steps + np.arange(steps - 1)).ravel()
    faces = np.concatenate((np.column_stack((i, i + 1, i + steps + 1)), np.column_stack((i, i + steps + 1, i + steps))))
    return np.column_stack((x, y, 0 * x)), faces, np.column_stack((x, -y)) / 0.8 * 0.96 + 0.5


def canvas(rgb=(0.8, 0.6, 0.5), size=128):
    image = np.full((size, size, 3), rgb, np.float32)
    orm = np.full((size, size, 3), (1, 0.8, 0), np.float32)
    return Texture(image, *sheet(), orm)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class TextureTests(unittest.TestCase):
    def test_nothing_changes_without_a_brush(self):
        t = canvas()
        image, orm, height = t.finish()
        np.testing.assert_allclose(image, np.broadcast_to((0.8, 0.6, 0.5), image.shape), atol=1e-5)
        np.testing.assert_allclose(orm, np.broadcast_to((1, 0.8, 0), orm.shape), atol=1e-5)
        self.assertIsNone(height)

    def test_color_stays_in_its_region_and_heal_removes_it(self):
        t = canvas()
        before, spot = t.paint.copy(), t.ball((0.2, 0, 0), 0.08)
        t.color(spot, (0, 0, 255))
        np.testing.assert_allclose(t.paint[spot == 1] - (0, 0, 1), 0, atol=1e-5)
        np.testing.assert_array_equal(t.paint[spot == 0], before[spot == 0])
        t.heal(np.clip(t.ball((0.2, 0, 0), 0.12) * 3, 0, 1))
        self.assertLess(np.abs(t.paint - before).max(), 0.02)

    def test_mirror_copies_the_other_side(self):
        t = canvas()
        t.color(t.ball((0.2, 0, 0), 0.08), (0, 0, 255))
        t.mirror((t.points[:, 0] < 0) * 1.0)
        middle = np.linalg.norm(t.points - [-0.2, 0, 0], axis=1) < 0.04
        self.assertGreater(t.paint[middle, 2].min(), 0.95)

    def test_engraving_makes_a_groove_where_a_dark_line_is(self):
        t = canvas()
        t.color(t.line([(-0.3, 0, 0), (0, 0, 0), (0.3, 0, 0)], 0.03), (30, 20, 10))
        t.engrave(np.ones(len(t.points)), 0.004)
        height = t.finish()[2]
        self.assertLess(height[64, 64], height[45, 64] - 0.0005)
        self.assertLessEqual(np.abs(height).max(), 0.004)

    def test_material_and_like(self):
        t = canvas()
        t.color(t.ball((0.2, 0, 0), 0.08, 0.01), (30, 160, 40))
        green = t.like((30, 160, 40))
        t.material(green, metal=1, rough=0.3)
        self.assertGreater(t.metal[np.linalg.norm(t.points - [0.2, 0, 0], axis=1) < 0.07].min(), 0.99)
        self.assertEqual(t.metal[t.points[:, 0] < 0].max(), 0)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class OcclusionTests(unittest.TestCase):
    def test_a_gap_is_darker_than_an_open_side(self):
        # Two balls that nearly touch at x = 0.
        tree = extract(lambda p: 0.4 - np.linalg.norm(np.abs(p) - [0.41, 0, 0], axis=1), 64)
        s = clean(tree.vertices(), np.concatenate(list(tree.triangles())))
        light = occlusion(s.points, s.normals, cell=0.04)
        self.assertGreater(light[s.points[:, 0] > 0.75].mean(), 0.95)
        self.assertLess(light[np.abs(s.points[:, 0]) < 0.05].mean(), 0.6)

    def test_only_hidden_dark_paint_is_lifted(self):
        points, faces, uv = sheet()
        image = np.full((128, 128, 3), (0.8, 0.6, 0.5), np.float32)
        image[60:68, 20:40] = 0.1  # a shadow
        image[60:68, 90:110] = 0.1  # a tattoo
        openness = np.ones((128, 128), np.float32)
        openness[55:73, 15:45] = 0.4
        result = lift_shadows(image, openness, points, faces, uv)
        np.testing.assert_allclose(result[64, 30], (0.8, 0.6, 0.5), atol=0.03)
        np.testing.assert_allclose(result[64, 100], 0.1, atol=1e-6)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class PartTests(unittest.TestCase):
    def test_a_belt_is_raised_behind_a_groove_and_gets_its_material(self):
        tree = extract(lambda p: 0.7 - np.linalg.norm(p, axis=1), 128)
        points, faces = tree.vertices(), np.concatenate(list(tree.triangles()))
        s = Sculpt(points, faces)
        belt = s.between("y", -0.1, 0.1, 0.01)
        s.part(belt, lift=0.02, groove=0.015, edge=0.04, metal=1, rough=0.3)
        self.assertTrue(np.isfinite(s.points).all())
        height, y = np.linalg.norm(s.points, axis=1) - 0.7, np.abs(s.points[:, 1])
        self.assertGreater(height[y < 0.03].mean(), 0.01)
        self.assertLess(height[(y > 0.11) & (y < 0.14)].min(), -0.004)
        self.assertLess(np.abs(height[y > 0.3]).max(), 0.02)
        self.assertGreater(s.metal[y < 0.05].min(), 0.95)
        self.assertEqual(s.metal[y > 0.3].max(), 0)
        self.assertGreater((vertex_normals(s.points, s.faces) * s.points).sum(1).min(), 0)


if __name__ == "__main__":
    unittest.main()
