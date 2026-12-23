import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from palette.mesh.shapes import ball, block, braid, chain, ring, tube
from palette.mesh.voxels import Voxels, cell_size

RED, BLUE = (255, 0, 0), (0, 0, 255)


def globe(level=0):
    v = Voxels()
    v.add(ball((0, 0, 0), (0.2, 0.2, 0.2)), RED, level=level)
    return v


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
            slots = np.flatnonzero(v.alive)
            true = np.linalg.norm(np.reshape(v.positions(slots), (-1, 3)), axis=1) - 0.2
            near = np.abs(true) < 0.01
            np.testing.assert_allclose(v.dist[slots].ravel()[near], true[near], atol=1e-4)

    def test_brushes_give_the_same_voxels_every_time(self):
        turned = ball((0, 0, 0), (0.2, 0.15, 0.1), axes=np.eye(3)[[1, 2, 0]])
        first = None
        for _ in range(6):
            v = Voxels()
            v.add(turned, RED, level=1)
            first = v.dist if first is None else first
            np.testing.assert_array_equal(v.dist, first)

    def test_mesh_stays_closed_where_levels_meet(self):
        v = globe()
        v.add(ball((0, 0, 0.2), (0.04, 0.04, 0.04)), BLUE, level=2)
        v.add(ball((0.2, 0, 0), (0.02, 0.02, 0.02)), BLUE, level=3)
        v.prune()
        v.join()
        self.assertGreater(len(np.unique(v.level[v.alive])), 2)
        self.assertEqual(open_edges(v.mesh()[1]), 0)
        for tolerance in (0.0003, 0.002):
            self.assertEqual(open_edges(v.simplified(tolerance).mesh()[1]), 0)

    def test_cut_removes_and_add_colors(self):
        v = globe()
        v.add(ball((0, 0.2, 0), (0.05, 0.05, 0.05)), BLUE, metal=1)
        v.cut(ball((0, 0, 0.2), (0.08, 0.08, 0.08)), BLUE)
        d = v.distance(np.array([[0, 0, 0.16], [0, 0.23, 0], [0, 0, -0.16]]))
        self.assertGreater(d[0], 0)
        self.assertLess(d[1:].max(), 0)
        rgb, metal = v.sample(np.array([[0, 0.25, 0], [0, -0.2, 0]]), "rgb", "metal")
        np.testing.assert_allclose(rgb, [(0, 0, 1), (1, 0, 0)], atol=0.02)
        np.testing.assert_allclose(metal, [1, 0], atol=0.02)

    def test_paint_does_not_move_the_surface(self):
        v = globe()
        before = v.mesh()[0]
        v.paint(lambda p: (p.x > 0) * 1.0, BLUE)
        np.testing.assert_array_equal(v.mesh()[0], before)
        rgb = v.sample(np.array([[0.2, 0, 0], [-0.2, 0, 0]]), "rgb")
        np.testing.assert_allclose(np.reshape(rgb, (2, 3)), [(0, 0, 1), (1, 0, 0)], atol=0.02)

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
        for v in (coarse, local, fine):
            v.compact()
        self.assertLess(local.memory(), 1.3 * coarse.memory())
        self.assertGreater(fine.memory(), 2.5 * coarse.memory())

    def test_prune_forgets_what_is_buried(self):
        v = globe()
        v.add(ball((0, 0, 0), (0.3, 0.3, 0.3)), BLUE)
        before, d = v.alive.sum(), v.mesh()
        v.prune()
        self.assertLess(v.alive.sum(), before)
        self.assertAlmostEqual(volume(*v.mesh()) / volume(*d), 1, delta=1e-3)
        self.assertEqual(open_edges(v.mesh()[1]), 0)

    def test_simplified_leaves_the_original_alone(self):
        v = globe(level=2)
        bricks, before = v.alive.sum(), v.mesh()[0]
        light = v.simplified(0.001)
        self.assertLess(light.alive.sum(), bricks / 4)
        self.assertEqual(v.alive.sum(), bricks)
        np.testing.assert_array_equal(v.mesh()[0], before)
        self.assertLess(np.abs(np.linalg.norm(light.mesh()[0], axis=1) - 0.2).max(), 0.002)

    def test_saved_voxels_come_back(self):
        v = globe()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v.npz"
            v.save(path)
            again = Voxels.load(path)
        for a, b in zip(v.mesh(), again.mesh()):
            np.testing.assert_array_equal(a, b)
        again.add(ball((0.2, 0, 0), (0.05, 0.05, 0.05)), BLUE)
        self.assertEqual(open_edges(again.mesh()[1]), 0)

    def test_front_finds_the_surface(self):
        self.assertAlmostEqual(float(np.ravel(globe().front(0.0, 0.0))[-1]), 0.2, delta=cell_size(0))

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


@unittest.skipUnless(all(map(importlib.util.find_spec, ("scipy", "xatlas", "pymeshlab"))), "needs the paint extra")
class BakeTests(unittest.TestCase):
    def test_baked_model_has_the_colors_the_metal_and_the_relief(self):
        from palette.mesh.bake import bake
        from palette.mesh.glb import Glb

        v = globe()
        v.paint(lambda p: (p.x > 0) * 1.0, BLUE, metal=1)
        v.swell(lambda p: 0.5 + 0.5 * np.cos(p.y * 300), 0.003, relief=True)
        v.join()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ball.glb"
            far, count = bake(v, lambda p: np.full((len(p), 3), 0.5, np.float32), path, 2000, 256)
            data = Glb.read(path)
        self.assertLessEqual(count, 2000)
        self.assertLess(far, 0.01)
        primitive = data.doc["meshes"][0]["primitives"][0]
        points = data.array(primitive["attributes"]["POSITION"])
        self.assertAlmostEqual(np.linalg.norm(points, axis=1).mean(), 0.2, delta=0.003)
        self.assertIn("normalTexture", data.doc["materials"][0])
        self.assertIn("metallicRoughnessTexture", data.doc["materials"][0]["pbrMetallicRoughness"])

    def test_long_edges_are_split_without_opening_the_mesh(self):
        from palette.mesh.bake import dense, split_long
        from palette.refine import reduce

        full = dense(globe(), False)
        mesh = reduce(full, np.zeros(len(full.points)), 300)
        points, faces = split_long(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int64), full, 0.03)
        self.assertGreater(len(faces), 600)
        self.assertEqual(open_edges(faces), 0)
        ends = points[np.stack((faces, np.roll(faces, -1, 1)), -1)]
        self.assertLessEqual(np.linalg.norm(ends[:, :, 0] - ends[:, :, 1], axis=-1).max(), 0.03)
        added = points[len(mesh.vertices) :]
        self.assertLess(np.abs(np.linalg.norm(added, axis=1) - 0.2).max(), 0.001)
        self.assertGreater(volume(points, faces), 0)


if __name__ == "__main__":
    unittest.main()
