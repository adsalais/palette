import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from PIL import Image

from palette.mesh._native import Paint, reduce
from palette.mesh.bake import picture_paint
from palette.mesh.shapes import ball, block, braid, chain, ring, tube
from palette.mesh.surface import extract
from palette.mesh.voxels import Voxels, cell_size, from_octree

RED, BLUE = (255, 0, 0), (0, 0, 255)


def globe(level=0):
    v = Voxels()
    v.add(ball((0, 0, 0), (0.2, 0.2, 0.2)), RED, level=level)
    return v


def every(v):
    return v.tree.reached((-1, -1, -1), (1, 1, 1))


def open_edges(faces):
    """Edges that are not used equally often in both directions."""
    a, b = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).astype(np.int64).T
    keys, where = np.unique(np.minimum(a, b) << 32 | np.maximum(a, b), return_inverse=True)
    return np.count_nonzero(np.bincount(where, np.where(a < b, 1, -1), len(keys)))


def volume(points, faces):
    a, b, c = points[faces].astype(float).transpose(1, 0, 2)
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class VoxelTests(unittest.TestCase):
    def test_ball_is_closed_and_has_the_right_volume(self):
        points, faces = globe().mesh()
        self.assertEqual(open_edges(faces), 0)
        self.assertAlmostEqual(volume(points, faces) / (4 / 3 * np.pi * 0.2**3), 1, delta=0.01)

    def test_samples_near_the_surface_hold_the_true_distance(self):
        for level in (0, 2):
            v = globe(level)
            slots = every(v)
            true = np.linalg.norm(v.tree.positions(slots), axis=1) - 0.2
            near = np.abs(true) < 0.01
            np.testing.assert_allclose(v.tree.layer(slots, "distance")[near], true[near], atol=1e-4)

    def test_brushes_give_the_same_voxels_every_time(self):
        turned = ball((0, 0, 0), (0.2, 0.15, 0.1), axes=np.eye(3)[[1, 2, 0]])
        first = None
        for _ in range(6):
            v = Voxels()
            v.add(turned, RED, level=1)
            dist = v.tree.layer(every(v), "distance")
            first = dist if first is None else first
            np.testing.assert_array_equal(dist, first)

    def test_mesh_stays_closed_where_levels_meet(self):
        v = globe()
        v.add(ball((0, 0, 0.2), (0.04, 0.04, 0.04)), BLUE, level=2)
        v.add(ball((0.2, 0, 0), (0.02, 0.02, 0.02)), BLUE, level=3)
        v.prune()
        v.join()
        self.assertGreater(np.count_nonzero(v.levels()), 2)
        self.assertEqual(open_edges(v.mesh()[1]), 0)

    def test_cut_removes_and_add_colors(self):
        v = globe()
        v.add(ball((0, 0.2, 0), (0.05, 0.05, 0.05)), BLUE, metal=1)
        v.cut(ball((0, 0, 0.2), (0.08, 0.08, 0.08)), BLUE)
        d = v.distance(np.array([[0, 0, 0.16], [0, 0.23, 0], [0, 0, -0.16]]))
        self.assertGreater(d[0], 0)
        self.assertLess(d[1:].max(), 0)
        rgb, metal, _ = v.colors([[0, 0.25, 0], [0, -0.2, 0]])
        np.testing.assert_allclose(rgb, [(0, 0, 1), (1, 0, 0)], atol=0.02)
        np.testing.assert_allclose(metal, [1, 0], atol=0.02)

    def test_paint_does_not_move_the_surface(self):
        v = globe()
        before = v.mesh()[0]
        v.paint(lambda p: (p.x > 0) * 1.0, BLUE)
        np.testing.assert_array_equal(v.mesh()[0], before)
        rgb = v.colors([[0.2, 0, 0], [-0.2, 0, 0]])[0]
        np.testing.assert_allclose(rgb, [(0, 0, 1), (1, 0, 0)], atol=0.02)

    def test_relief_goes_to_the_texture_and_swell_to_the_mesh(self):
        spot = ball((0, 0, 0.2), (0.08, 0.08, 0.08))
        for relief in (True, False):
            v = globe()
            v.swell(lambda p: np.ones(len(p.x)), 0.01, inside=spot, relief=relief)
            v.join()
            low, high = (v.mesh(r)[0][:, 2].max() for r in (False, True))
            self.assertAlmostEqual(high, 0.21, delta=0.002)
            self.assertAlmostEqual(low, 0.20 if relief else 0.21, delta=0.002)

    def test_smooth_flattens_a_bump(self):
        v = globe()
        bump = ball((0, 0, 0.2), (0.012, 0.012, 0.012))
        v.add(bump, RED)
        before = v.mesh()[0][:, 2].max()
        v.smooth(lambda p: np.ones(len(p.x)), 150, inside=ball((0, 0, 0.2), (0.06, 0.06, 0.06)))
        after = v.mesh()[0][:, 2].max()
        self.assertLess(after - 0.2, (before - 0.2) / 2)
        self.assertGreater(after, 0.19)

    def test_fine_levels_only_take_memory_where_they_are(self):
        coarse, local, fine = globe(), globe(), globe(level=1)
        local.refine(ball((0, 0, 0.2), (0.03, 0.03, 0.03)), 1)
        self.assertLess(local.memory(), 1.3 * coarse.memory())
        self.assertGreater(sum(fine.levels()), 3.5 * sum(coarse.levels()))
        self.assertGreater(fine.memory(), 2 * coarse.memory())

    def test_prune_forgets_what_is_buried(self):
        v = globe()
        v.add(ball((0, 0, 0), (0.3, 0.3, 0.3)), BLUE)
        before, d = sum(v.levels()), v.mesh()
        v.prune()
        self.assertLess(sum(v.levels()), before)
        self.assertAlmostEqual(volume(*v.mesh()) / volume(*d), 1, delta=1e-3)
        self.assertEqual(open_edges(v.mesh()[1]), 0)

    def test_saved_voxels_come_back(self):
        v = globe()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v.vox"
            v.save(path)
            again = Voxels.load(path)
        for a, b in zip(v.mesh(), again.mesh()):
            np.testing.assert_array_equal(a, b)
        again.add(ball((0.2, 0, 0), (0.05, 0.05, 0.05)), BLUE)
        self.assertEqual(open_edges(again.mesh()[1]), 0)

    def test_front_finds_the_surface(self):
        self.assertAlmostEqual(float(np.ravel(globe().front(0.0, 0.0))[-1]), 0.2, delta=cell_size(0))

    def test_rays_do_not_jump_over_a_surface_in_the_next_box(self):
        v = Voxels()
        v.add(block((0, 0, 0.001), (0.06, 0.06, 0.001), 0.0002), RED, level=1)
        v.prune()
        # The bricks around this one only know how far it is itself.
        v.add(ball((0, 0, 0.042), (0.01, 0.01, 0.01)), BLUE)
        x, y = (a.ravel() for a in np.meshgrid(*[np.linspace(-0.05, 0.05, 40)] * 2))
        starts = np.column_stack((x, y, np.ones(len(x)))).astype(np.float32)
        z = 1 - v.tree.rays(starts, np.tile(np.float32([0, 0, -1]), (len(x), 1)), 2.0)
        self.assertGreater(z.min(), 0.0005)

    def test_new_bricks_start_with_the_paint(self):
        corners = np.float32([(-1, 1, 0), (1, 1, 0), (-1, -1, 0), (1, -1, 0)])
        uv, faces = np.float32([(0, 0), (1, 0), (0, 1), (1, 1)]), np.uint32([(0, 2, 1), (1, 2, 3)])
        v = globe()
        v.dress(Paint(corners, uv, faces, np.full((4, 4, 3), (0, 200, 0), np.uint8)), fresh=True)
        v.add(ball((0, 0.3, 0), (0.05, 0.05, 0.05)), lambda p: p.rgb * 255)
        np.testing.assert_allclose(v.colors([[0, 0.35, 0]])[0], [(0, 200 / 255, 0)], atol=0.02)

    def test_starts_from_an_octree_and_its_picture_alone(self):
        tree = extract(lambda p: 0.7 - np.linalg.norm(p, axis=1), 64)
        v = from_octree(tree)
        points, faces = v.mesh()
        self.assertEqual(open_edges(faces), 0)
        self.assertLess(np.abs(np.linalg.norm(points, axis=1) - 0.7).max(), 0.01)
        self.assertGreater(volume(points, faces), 0)
        picture = np.zeros((100, 120, 4), np.uint8)
        # Red above blue, off center. The model fills the solid part.
        picture[10:50, 30:110], picture[50:90, 30:110] = (255, 0, 0, 255), (0, 0, 255, 255)
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(picture).save(Path(folder) / "a.png")
            v.dress(picture_paint(Path(folder) / "a.png", v), fresh=True)
        rgb = v.colors([[0, 0.3, 0.63], [0, -0.3, 0.63], [0.69, 0.1, 0]])[0]
        np.testing.assert_allclose(rgb, [(1, 0, 0), (0, 0, 1), (1, 0, 0)], atol=0.02)

    def test_shapes_are_closed_and_mirrored(self):
        path = [(0.1, 0.2, 0), (0.12, 0, 0.02), (0.1, -0.2, 0)]
        for shape in (tube(path, (0.01, 0.03, 0.01), strands=5), braid(path, 0.03), chain(path, 0.02),
                      ring((0.1, 0, 0), (0, 0, 1), 0.06, 0.012), block((0.1, 0, 0), (0.05, 0.1, 0.03))):
            v = Voxels()
            v.add(shape, RED, level=1, mirror=True)
            points, faces = v.mesh()
            self.assertEqual(open_edges(faces), 0)
            self.assertAlmostEqual(points[:, 0].min(), -points[:, 0].max(), delta=0.001)
            self.assertTrue((points > np.minimum(shape.low, -shape.high) - 0.01)[:, 0].all())


@unittest.skipUnless(all(map(importlib.util.find_spec, ("scipy", "xatlas"))), "needs the paint extra")
class BakeTests(unittest.TestCase):
    def test_baked_model_has_the_colors_the_metal_and_the_relief(self):
        from palette.mesh.bake import bake
        from palette.mesh.glb import Glb

        v = globe()
        v.paint(lambda p: (p.x > 0) * 1.0, BLUE, metal=1)
        v.swell(lambda p: 0.5 + 0.5 * np.cos(p.y * 300), 0.003, relief=True)
        v.join()
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("ball.glb", "far.glb")]
            done = list(bake(v, paths, 4000, 256))
            models = [Glb.read(path) for path in paths]
        self.assertGreater(done[1][1], done[0][1])
        for (count, error, _), data, goal in zip(done, models, (4000, 1000)):
            self.assertLessEqual(count, goal)
            self.assertGreater(count, 0.9 * goal)
            self.assertLess(error, 0.002)
            primitive = data.doc["meshes"][0]["primitives"][0]
            points = data.array(primitive["attributes"]["POSITION"])
            self.assertLess(np.abs(np.linalg.norm(points, axis=1) - 0.2).max(), 0.007)
            self.assertIn("normalTexture", data.doc["materials"][0])
            self.assertIn("metallicRoughnessTexture", data.doc["materials"][0]["pbrMetallicRoughness"])

    def test_occlusion_shows_the_relief(self):
        v = globe(level=2)
        v.swell(lambda p: (np.abs(p.y) < 0.002) * 1.0, -0.006, relief=True)
        v.join()
        places = np.float32([(0, 0, 0.2), (0, 0.05, 0.05 * 15**0.5)])
        groove, plain = v.tree.openness(places, places / 0.2)
        self.assertGreater(plain, 0.95)
        self.assertLess(groove, 0.7)

    def test_reducing_keeps_the_mesh_closed_and_its_edges_short(self):
        points, faces = globe(level=1).mesh()
        for loose in (False, True):
            goals = [(3000, 0.05, loose), (400, 0.12, loose)]
            first, second = reduce(points, faces, np.ones(len(points), np.float32), goals)
            for (p, f, error), goal, longest in ((first, 3000, 0.05), (second, 400, 0.12)):
                self.assertLessEqual(len(f), goal)
                self.assertGreater(len(f), 0.95 * goal)
                self.assertEqual(open_edges(f), 0)
                self.assertLess(np.abs(np.linalg.norm(p, axis=1) - 0.2).max(), 0.004)
                self.assertAlmostEqual(volume(p, f) / volume(points, faces), 1, delta=0.03)
                self.assertLessEqual(np.linalg.norm(p[f] - p[np.roll(f, 1, 1)], axis=-1).max(), longest * 1.001)
                self.assertLess(error, 0.002)

    def test_thin_parts_vanish_when_there_are_too_few_triangles(self):
        v = globe()
        for x in np.linspace(-0.1, 0.1, 9):
            v.add(tube([(x, 0.3, 0), (x, 0.4, 0)], (0.004, 0.004)), BLUE, level=1)
        points, faces = v.mesh()
        ((p, f, _),) = reduce(points, faces, np.ones(len(points), np.float32), [(60, 1.0, True)])
        self.assertLessEqual(len(f), 60)
        self.assertEqual(open_edges(f), 0)
        self.assertGreater(volume(p, f) / volume(points, faces), 0.7)

    def test_coarse_models_start_from_a_shape_without_gaps(self):
        from palette.mesh.bake import light_meshes, outline

        v = Voxels()
        for x in (-0.03, 0, 0.03):
            v.add(block((x, 0, 0), (0.01, 0.2, 0.1), 0.001), RED)
        v.add(block((0.3, 0, 0), (0.05, 0.2, 0.1), 0.001), RED)
        points, faces = outline(v)
        self.assertEqual(open_edges(faces), 0)
        # Three plates with gaps of 0.01 become one block. The one far away stays by itself.
        self.assertAlmostEqual(volume(points, faces), 0.08 * 0.4 * 0.2 + 0.1 * 0.4 * 0.2, delta=0.0015)
        ((p, f, _),) = light_meshes(v, [60])
        self.assertLessEqual(len(f), 60)
        self.assertAlmostEqual(volume(p, f), volume(points, faces), delta=0.002)

    def test_triangles_go_where_they_count_more(self):
        points, faces = globe(level=1).mesh()
        weight = np.where(points[:, 0] > 0, 4, 1).astype(np.float32)
        ((p, f, _),) = reduce(points, faces, weight, [(2000, 0.1, True)])
        right = p[f].mean(1)[:, 0] > 0
        self.assertGreater(right.sum(), 2 * (~right).sum())


if __name__ == "__main__":
    unittest.main()
