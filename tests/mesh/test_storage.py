import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from maquette.mesh import cli, files, pipeline, storage
from maquette.mesh.surface import Surface, extract


class StorageTests(unittest.TestCase):
    def test_packed_coordinates_and_tails(self):
        for size in range(10):
            offsets = np.random.default_rng(size).integers(1, 255, size=(size, 3), dtype=np.uint8)
            data = storage.pack_offsets(offsets, 6)
            self.assertEqual(len(data["offset"]), (size * 18 + 7) // 8)
            got = storage.read_offsets(data, np.ones(size, np.uint8), 6)
            np.testing.assert_allclose(got.astype(float), offsets, atol=2)
            np.testing.assert_array_equal(storage.pack_offsets(got, 6)["offset"], data["offset"])

    def test_topology_and_offsets(self):
        with TemporaryDirectory() as d:
            for n in (17, 32, 38, 64):
                t = extract(lambda p: 0.1 - np.abs(np.linalg.norm(p, axis=1) - 0.55), n, seed_grid=8)
                for bits in (8, 6, 0):
                    t.offset_bits = bits
                    path = Path(d) / "shell.svo.npz"
                    t.save(path, {})
                    with np.load(path) as data:
                        self.assertTrue({"rgb", "rgb565", "palette", "delta"}.isdisjoint(data.files))
                        self.assertEqual("offset" in data, bits != 0)
                        self.assertEqual(len(data["mixed"]), sum(len(m) for _, m in t.levels))
                        self.assertEqual(len(data["full"]), (len(data["mixed"]) + 7) // 8)
                    r = Surface.load(path, reconstruction="midpoint")
                    for key in ("ids", "masks", "normals"):
                        np.testing.assert_array_equal(getattr(t, key), getattr(r, key))
                    for a, b in zip(t.levels, r.levels, strict=True):
                        np.testing.assert_equal(a, b)
                    if bits == 0:
                        np.testing.assert_equal(r.offsets, storage.MIDPOINTS[t.masks])
                    else:
                        np.testing.assert_allclose(
                            t.offsets.astype(float), r.offsets, atol=0 if bits == 8 else 2
                        )

    def test_malformed_tree(self):
        with self.assertRaises(ValueError):
            storage.read_branches(32, np.array([255], np.uint8), np.array([0], np.uint8), 5)
        with self.assertRaises(ValueError):
            storage.read_branches(8, np.array([1, 1, 1], np.uint8), np.array([128], np.uint8), 1)

    def test_single_leaf_on_clipped_grid(self):
        for n in (9, 17, 64):
            tree = extract(lambda p: p.sum(axis=1) - 3.028, n)
            self.assertEqual(len(tree.ids), 1)
            with TemporaryDirectory() as d:
                path = Path(d) / "corner.svo.npz"
                tree.save(path, {})
                restored = Surface.load(path)
                np.testing.assert_equal(tree.ids, restored.ids)
                np.testing.assert_equal(tree.levels, restored.levels)

    def test_optional_zstd(self):
        try:
            storage.zstd_module()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory() as d:
            for mode in ("zstd", "zstd-fast"):
                tree = extract(pipeline.demo_field, 32)
                tree.compression = mode
                tree.rgb = np.tile(np.array([[120, 100, 80]], np.uint8), (len(tree.ids), 1))
                path = Path(d) / "vase.svo.npz"
                tree.save(path, {"model": "demo"})
                restored = Surface.load(path)
                self.assertEqual(restored.compression, mode)
                self.assertEqual(files.metadata(path), {"model": "demo"})
                for key in ("ids", "normals", "offsets", "masks", "rgb"):
                    np.testing.assert_equal(getattr(tree, key), getattr(restored, key))

    def test_repack_and_rgb565(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            tree = extract(pipeline.demo_field, 32)
            tree.rgb = np.zeros((len(tree.ids), 3), np.uint8)
            tree.rgb[:] = np.arange(len(tree.ids), dtype=np.uint8)[:, None]
            path = root / "original.svo.npz"
            tree.save(path, {"model": "mini"})
            with np.load(path) as data:
                self.assertEqual(data["palette"].shape, (256, 3))
            preserved = path.read_bytes()
            cli.main(["repack", str(path), "--offset-bits", "0", "--rgb565", "--output", d])
            out = root / "mini" / "32" / path.name
            self.assertEqual(preserved, path.read_bytes())
            copy = Surface.load(out)
            self.assertEqual(copy.offset_bits, 0)
            self.assertTrue(copy.rgb565)
            np.testing.assert_allclose(copy.rgb.astype(float), tree.rgb, atol=7)
            with self.assertRaisesRegex(ValueError, "fresh"):
                cli.main(["repack", str(out), "--force", "--output", d])
            with self.assertRaisesRegex(ValueError, "cannot be recovered"):
                cli.main(["repack", str(out), "--output", str(root / "other"), "--offset-bits", "8"])
