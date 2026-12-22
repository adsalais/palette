import unittest

import numpy as np
from PIL import Image

from palette.mesh.closeup import blend, crop_reference, cut, fade, stamp

SQUARE = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
FACES = np.array([[0, 1, 2], [0, 2, 3]])


class CloseupTests(unittest.TestCase):
    def test_cut_keeps_whole_faces_only(self):
        points = np.concatenate((SQUARE * 0.1, SQUARE))
        faces = np.concatenate((FACES, FACES + 4, [[0, 1, 6]]))
        np.testing.assert_array_equal(cut(points, faces, (0, 0, 0, 0.2)), FACES)

    def test_fade_is_gone_before_the_cut(self):
        points = np.array([[0, 0, 0], [0.5, 0, 0], [0.95, 0, 0], [0, -3, 0]], float)
        np.testing.assert_array_equal(fade(points, (0, 0, 0, 1)), [1, 1, 0, 0])

    def test_the_crop_shows_the_same_part_as_the_front_view(self):
        # A subject of 100 x 200 pixels at (50, 20), with a red mark in its upper right.
        image = Image.new("RGBA", (200, 240))
        image.paste("blue", (50, 20, 150, 220))
        image.paste("red", (120, 40, 140, 60))
        points = SQUARE * [0.5, 1, 1]
        crop = np.asarray(crop_reference(image, points, (0.3, 0.7, 0, 0.1), 120)).astype(int)
        self.assertEqual(crop.shape, (120, 120, 3))
        np.testing.assert_array_equal(crop[60, 60], [255, 0, 0])
        np.testing.assert_array_equal(crop[2, 2], [255, 255, 255])
        # Over the border of the picture it is white.
        crop = np.asarray(crop_reference(image, points, (0.5, 1, 0, 0.5), 120))
        np.testing.assert_array_equal(crop[20, 60], [255, 255, 255])
        np.testing.assert_array_equal(crop[90, 15], [0, 0, 255])

    def test_blend_fades(self):
        uv = SQUARE[:, :2] / 2 + 0.5
        # Many small faces, so that the fade is not stretched over one.
        n = np.linspace(-1, 1, 41)
        points = np.array([(x, y, 0) for y in n for x in n])
        i = (np.arange(40)[:, None] * 41 + np.arange(40)).ravel()
        faces = np.concatenate((np.c_[i, i + 1, i + 42], np.c_[i, i + 42, i + 41]))
        uv = points[:, :2] / 2 + 0.5
        seen = np.ones((64, 64), bool)
        seen[20:40, 20:32] = False
        old, new = np.zeros((64, 64, 3)), np.ones((64, 64, 3))
        image = blend(old, new, seen, points, faces, uv, (0, 0, 0, 0.5))
        np.testing.assert_allclose(image[32, 36], 1)
        np.testing.assert_allclose(image[32, 30], 1)
        np.testing.assert_allclose(image[30, 24], 0)
        np.testing.assert_allclose(image[32, 4], 0)
        self.assertTrue(((image > 0.1) & (image < 0.9)).any())
        self.assertEqual(old.max(), 0)

    def test_a_stroke_colors_its_ellipsoid_only(self):
        uv = SQUARE[:, :2] / 2 + 0.5
        strokes = [(0, 0, 0, 0.5, 0.25, 1, 1, 0, 0, 0), (0, 0, 9, 1, 1, 1, 0, 1, 0, 0)]
        image = stamp(np.zeros((64, 64, 3)), strokes, SQUARE, FACES, uv)
        np.testing.assert_array_equal(image[32, 32], [1, 0, 0])
        np.testing.assert_array_equal(image[32, 44], [1, 0, 0])
        np.testing.assert_array_equal(image[44, 32], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
