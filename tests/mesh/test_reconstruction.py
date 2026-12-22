import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from maquette.mesh import cli, pipeline
from maquette.mesh.reconstruction import guided_offsets
from maquette.mesh.storage import MIDPOINTS
from maquette.mesh.surface import Surface, extract, oct_decode


def rms(a, b):
    return np.sqrt(np.mean(np.sum(((a.astype(float) - b) / 255) ** 2, axis=1)))


def read_vertices(path, count):
    raw = path.read_bytes().split(b"end_header\n", 1)[1]
    return np.frombuffer(raw, dtype="<f4", count=count * 6).reshape(-1, 6)[:, :3]


class ReconstructionTests(unittest.TestCase):
    def test_curves_and_clipped_plane(self):
        for n, field in (
            (48, lambda p: 0.71 - np.linalg.norm(p, axis=1)),
            (49, lambda p: 0.59 * p[:, 0] + 0.48 * p[:, 1] + 0.64 * p[:, 2] - 0.06),
            (64, lambda p: 0.05 - np.abs(np.linalg.norm(p, axis=1) - 0.55)),
            (128, pipeline.demo_field),
        ):
            with self.subTest(n=n), TemporaryDirectory() as d:
                ref = extract(field, n)
                ref.offset_bits = 0
                path = Path(d) / "shape.svo.npz"
                ref.save(path, {})
                before = path.read_bytes()
                with np.load(path) as data:
                    self.assertNotIn("offset", data)
                base = Surface.load(path, reconstruction="midpoint")
                guided = Surface.load(path)
                self.assertEqual(before, path.read_bytes())
                # The zero-offset reconstruction uses no uncompressed reference data.
                self.assertLess(rms(guided.offsets, ref.offsets), 0.6 * rms(base.offsets, ref.offsets))
                self.assertTrue(((guided.offsets > 0) & (guided.offsets < 255)).all())
                for key in ("ids", "masks", "normals"):
                    np.testing.assert_array_equal(getattr(guided, key), getattr(ref, key))
                np.testing.assert_equal(guided.levels, ref.levels)
                normals = oct_decode(guided.normals)
                verts = guided.vertices()
                for tri, expected in zip(guided.triangles(), ref.triangles(), strict=True):
                    np.testing.assert_array_equal(tri, expected)
                    a, b, c = verts[tri].transpose(1, 0, 2)
                    alignment = (np.cross(b - a, c - a) * normals[tri].sum(axis=1)).sum(axis=1)
                    self.assertTrue((alignment > 0).all())

    def test_ambiguous_or_empty_cells(self):
        # A checkerboard of inside/outside corners cannot be separated by one plane.
        masks = np.array([0b01101001], np.uint8)
        normals = np.array([[0, 0, 1]], np.float32)
        result = guided_offsets(8, np.array([0], np.int32), masks, normals)
        np.testing.assert_array_equal(result, MIDPOINTS[masks])
        for sign in (-1, 1):
            t = extract(lambda p: np.full(len(p), sign), 16)
            t.offset_bits = 0
            t.reconstruct()
            self.assertEqual(t.offsets.shape, (0, 3))
            self.assertEqual(t.root_full, sign > 0)

    def test_axial_plane_position_is_ambiguous(self):
        # Both surfaces cut the same edges at different depths.
        t1 = extract(lambda p: p[:, 0] - 0.01, 32)
        t2 = extract(lambda p: p[:, 0] - 0.05, 32)
        self.assertFalse(np.array_equal(t1.offsets, t2.offsets))
        for t in (t1, t2):
            t.offset_bits = 0
            t.reconstruct()
        np.testing.assert_array_equal(t1.offsets, t2.offsets)
        np.testing.assert_array_equal(t1.offsets, MIDPOINTS[t1.masks])

    def test_stored_offsets_always_take_priority(self):
        t = extract(pipeline.demo_field, 32)
        with TemporaryDirectory() as d:
            path = Path(d) / "vase.svo.npz"
            for bits in (6, 8):
                t.offset_bits = bits
                t.save(path, {})
                guided = Surface.load(path, reconstruction="guided")
                plain = Surface.load(path, reconstruction="midpoint")
                np.testing.assert_array_equal(guided.vertices(), plain.vertices())
            with self.assertRaisesRegex(ValueError, "Unknown reconstruction"):
                Surface.load(path, reconstruction="typo")

    def test_cached_preview_and_ply_match_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ["demo", "--output", tmp, "--mesh", "-r", "32", "--offset-bits", "0"]
            folder = root / "demo" / "32"
            path = folder / "vase.svo.npz"
            copy = root / "export"
            for mode in ("midpoint", "guided"):
                cli.main([*args, "--reconstruction", mode])
                t = Surface.load(path, reconstruction=mode)
                np.testing.assert_array_equal(read_vertices(folder / "vase.ply", len(t.ids)), t.vertices())
                cli.main(["export", str(path), "--output", str(copy), "--reconstruction", mode])
                for name in ("vase.ply", "vase.png"):
                    self.assertEqual(
                        (folder / name).read_bytes(), (copy / "demo" / "32" / name).read_bytes()
                    )
                if mode == "midpoint":
                    archive = path.read_bytes()
                    verts = t.vertices()
                else:
                    self.assertEqual(archive, path.read_bytes())
                    self.assertFalse(np.array_equal(verts, t.vertices()))
