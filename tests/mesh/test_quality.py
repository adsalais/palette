import importlib.util
import json
import struct
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from palette.mesh import Surface, cli, extract, lods, paint, simplify
from palette.mesh.albedo import PaintAtlas, _read_paint
from palette.mesh.preview import render_textured
from palette.mesh.atlas import projected
from palette.mesh.glb import write_glb
from palette.mesh.models import digest
from palette.mesh.normalmap import _triangle_atlas
from palette.mesh.simplify import _improve_triangles, _quality, _relax_slivers
from palette.mesh.surface import MortonLeaves
from palette.mesh.thin import ClusterMesh, defects


def sphere(p):
    return 0.72 - np.linalg.norm(p, axis=1)


QUALITY = [
    "--simplify-mode",
    "progressive",
    "--vertex-placement",
    "optimal",
    "--protect-features",
    "--optimize-triangles",
    "--optimize-uv",
    "--simplify",
    "0.5",
    "--simplify-factor",
    "0.5",
]


class GeometryQualityTests(unittest.TestCase):
    def test_hidden_plate_and_cavity(self):
        def plate(p):
            x, y, z = p.T
            return np.minimum.reduce([0.65 - abs(x), 0.65 - abs(z), 0.021 - abs(y - 1.01 / 32)])

        for sign in (-1, 1):
            source = extract(lambda p: sign * plate(p), 128)
            self.assertFalse(len(next(lods(source, [32])).normals))
            with patch.object(Surface, "vertices", autospec=True, side_effect=Surface.vertices) as v:
                protected = next(lods(source, [32], protect_thin=True))
                self.assertEqual(v.call_args.args[0].n, 64)
            self.assertIsInstance(protected, ClusterMesh)
            self.assertEqual(protected.ambiguous_cells, 0)
            self.assertGreater(len(protected.faces), 0)
            self.assertEqual((protected.problem_edges, protected.flipped_faces), (0, 0))

    def test_flat_diagonal_replacement(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [2, 0.1, 0], [0, 1, 0]], np.float32)
        normals = np.tile([0, 0, 1], (4, 1))
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        before = _quality(points, faces).min()
        _improve_triangles(points, normals, faces)
        self.assertGreater(_quality(points, faces).min(), before)
        self.assertEqual(defects(points, normals, faces)[1:], (4, 0))

    def test_sliver_cleanup_keeps_boundary_and_plane(self):
        points = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0.94, 0, 0]], np.float32)
        faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.int32)
        normals = np.tile([0, 0, 1], (5, 1)).astype(np.float32)
        before = points.copy()
        _relax_slivers(points, normals, faces, np.arange(5) < 4)
        self.assertGreater(_quality(points, faces).min(), _quality(before, faces).min())
        np.testing.assert_equal(points[:4], before[:4])
        np.testing.assert_equal(points[:, 2], 0)

    def test_progressive_budget_cache_and_no_lod_override(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "demo/64/vase.svo.npz"
            cli.main(
                [
                    "demo",
                    "-r",
                    "64",
                    "--preview",
                    "0",
                    "--output",
                    tmp,
                    "--lod",
                    "32",
                    "16",
                    "8",
                    "--no-lod-previews",
                    *QUALITY,
                ]
            )
            directory = root / "lod/demo"
            last = directory / "8/vase.keep-0.125.ply"
            expected = last.read_bytes()
            info = json.loads((directory / "8/vase.keep-0.125.lod.json").read_text())
            self.assertEqual(info["settings"]["preceding"], [[32, 0.5], [16, 0.25]])
            self.assertEqual(info["mesh"]["simplified_from"], 16)
            first = directory / "32/vase.keep-0.5.ply"
            original_time = first.stat().st_mtime_ns
            last.unlink()
            cmd = [
                "lod",
                str(tree),
                "-r",
                "32",
                "16",
                "8",
                "--output",
                str(root / "lod"),
                "--no-lod-previews",
                *QUALITY,
            ]
            cli.main(cmd)
            self.assertEqual(expected, last.read_bytes())
            self.assertEqual(first.stat().st_mtime_ns, original_time)
            with patch.object(MortonLeaves, "load", side_effect=AssertionError("cache miss")):
                cli.main(cmd)
            # Same final fraction, different ancestors. Never reuse this level.
            cli.main([*cmd, "-r", "32", "8", "--simplify-factor", "0.25"])
            info = json.loads((directory / "8/vase.keep-0.125.lod.json").read_text())
            self.assertEqual(info["mesh"]["simplified_from"], 32)
            self.assertEqual(info["settings"]["preceding"], [[32, 0.5]])

    def test_optimal_simplifier_preserves_source_colors_and_normals(self):
        original = extract(sphere, 32)
        original.rgb = np.where(original.vertices() > 0, 200, 30).astype(np.uint8)
        colors = original.rgb.copy()
        mesh = simplify(
            original, 0.3, vertex_placement="optimal", protect_features=True, optimize_triangles=True
        )
        self.assertEqual((mesh.problem_edges, mesh.flipped_faces), (0, 0))
        self.assertTrue((mesh.rgb >= 30).all() and (mesh.rgb <= 200).all())
        self.assertLess(len(mesh.faces), sum(map(len, original.triangles())) / 2)
        np.testing.assert_equal(original.rgb, colors)
        self.assertTrue(np.isfinite(mesh.points).all())

    def test_paint_without_voxel_rgb_and_cached_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, path = root / "s.png", root / "s.svo.npz"
            Image.new("RGB", (4, 4)).save(ref)
            tree = extract(sphere, 32)
            original_hash = digest(ref)
            tree.save(path, {"source": ref.name, "sha256": original_hash, "model": "mini"})
            painted = SimpleNamespace()
            args = ["paint", str(path), "--references", tmp]

            def clean(args, pending, folder):
                for key, src in pending.items():
                    Image.open(src).save(folder / f"{key}.png")

            with (
                patch("palette.mesh.pipeline.isolated", lambda target, *params: target(*params)),
                patch.object(paint, "delight_batch", clean),
                patch.object(paint, "mesh_for_paint", return_value=None),
                patch.object(paint, "export_painted", lambda p, tree, mesh: p.write_bytes(b"synthetic")),
                patch.object(paint, "load_painter", return_value=lambda **kwargs: painted) as load,
                patch.object(paint, "bake_colors", side_effect=AssertionError("sampled voxels")),
                patch.object(paint, "render", side_effect=AssertionError("gray preview")),
                patch.object(paint, "render_textured", lambda glb, png: png.write_bytes(glb.read_bytes())),
            ):
                cli.main(args)
                cli.main(args)
                load.assert_called_once()
            recovered = Surface.load(path)
            self.assertEqual(digest(ref), original_hash)
            self.assertTrue((root / "s.preview.png").exists())
            self.assertIsNone(recovered.rgb)
            self.assertFalse(recovered.paint["store_voxel_colors"])
            with np.load(path, allow_pickle=False) as data:
                self.assertTrue({"rgb", "rgb565", "palette"}.isdisjoint(data.files))
            np.testing.assert_equal(recovered.ids, tree.ids)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the lod extra")
class AtlasTests(unittest.TestCase):
    @staticmethod
    def paint_glb(path, color):
        # Plane facing +Z with GLB UV origin at the upper left.
        points = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        atlas = np.empty((8, 8, 3), np.uint8)
        atlas[:4] = color
        atlas[4:] = [0, 255, 0]
        data = BytesIO()
        Image.fromarray(atlas).save(data, format="PNG")
        write_glb(
            path,
            points,
            np.tile([0, 0, 1], (4, 1)),
            np.tile([1, 0, 0, 1], (4, 1)),
            uv,
            faces,
            None,
            data.getvalue(),
            data.getvalue(),
        )

    def test_projected_charts_share_vertices_and_keep_winding(self):
        mesh = simplify(extract(sphere, 32), 0.5, vertex_placement="optimal")
        ids, uv, faces, origin, boxes, _ = projected(mesh, 256)
        self.assertLess(len(ids), len(_triangle_atlas(mesh, 256)[2]))
        np.testing.assert_array_equal(ids[faces], mesh.faces)
        a, b, c = uv[faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        self.assertTrue((u[:, 0] * v[:, 1] > u[:, 1] * v[:, 0]).all())
        self.assertTrue(((uv > 0) & (uv < 1)).all())
        reserved = np.zeros((256, 256), bool)
        for (x, y), (w, h) in zip(origin, boxes, strict=True):
            self.assertFalse(reserved[y : y + h, x : x + w].any())
            reserved[y : y + h, x : x + w] = True

    def test_textured_preview_uses_the_atlas(self):
        with TemporaryDirectory() as tmp:
            glb, png = Path(tmp) / "s.glb", Path(tmp) / "s.png"
            self.paint_glb(glb, [255, 0, 0])
            render_textured(glb, png)
            with Image.open(png) as preview:
                pixels = np.asarray(preview).astype(int)
            self.assertEqual(pixels.shape, (512, 512, 3))
            red = pixels[:, :, 0] - pixels[:, :, 1]
            self.assertGreater((red > 100).sum(), 10000)
            self.assertGreater((red < -100).sum(), 10000)

    def test_paint_projection_glb_cache_and_fallback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "s.fp4.svo.npz"
            source = extract(sphere, 32)
            source.rgb = np.tile(np.array([[0, 0, 255]], np.uint8), (len(source.ids), 1))
            source.paint = {"size": 512}
            source.save(path, {"model": "2.1"})
            paint_path = root / "s.fp4.paint-512.glb"
            self.paint_glb(paint_path, [255, 0, 0])
            sample = PaintAtlas(paint_path).sample(
                np.array([[0, -0.75, 0], [0, 0.75, 0]]), np.tile([0, 0, 1], (2, 1)), 0.01
            )
            np.testing.assert_equal(sample, [[255, 0, 0], [0, 255, 0]])
            base = [
                "lod",
                str(path),
                "-r",
                "16",
                "--output",
                tmp,
                "--normal-map",
                "128",
                "--no-lod-previews",
                *QUALITY,
            ]
            dest = root / "2.1/16"
            glb = dest / "s.fp4.keep-0.5.glb"
            png = dest / "s.fp4.keep-0.5.albedo.png"
            for mode in ("--optimize-uv", "--no-optimize-uv"):
                with patch("palette.mesh.storage.read_rgb", side_effect=AssertionError("used voxel RGB")):
                    cli.main([*base, mode, "--lod-previews"])
                with Image.open(dest / "s.fp4.keep-0.5.png") as preview:
                    self.assertEqual(preview.size, (512, 512))
                    pixels = np.asarray(preview).astype(int)
                    self.assertGreater((pixels[:, :, 1] - pixels[:, :, 2]).max(), 100)
                    self.assertGreater((pixels[:, :, 0] - pixels[:, :, 2]).max(), 100)
                raw = glb.read_bytes()
                size = struct.unpack_from("<I", raw, 12)[0]
                doc = json.loads(raw[20 : 20 + size])
                self.assertNotIn("COLOR_0", doc["meshes"][0]["primitives"][0]["attributes"])
                self.assertIn("normalTexture", doc["materials"][0])
                self.assertIn(png.read_bytes(), raw)
                _, _, pixels = _read_paint(raw)
                self.assertEqual(pixels[:, :, 2].max(), 0)
                self.assertEqual(pixels[:, :, 0].max(), 255)
                self.assertEqual(pixels[:, :, 1].max(), 255)
            self.paint_glb(paint_path, [170, 0, 0])
            cli.main([*base, "--no-optimize-uv", "--lod-previews"])
            self.assertEqual(_read_paint(glb.read_bytes())[2][:, :, 0].max(), 170)
            paint_path.unlink()
            with self.assertRaisesRegex(ValueError, "No matching Paint"):
                cli.main([*base, "--lod-texture", "paint"])
            cli.main(base)
            info = json.loads((dest / "s.fp4.keep-0.5.lod.json").read_text())
            self.assertEqual(info["mesh"]["color_source"], "voxel")
            self.assertIn(b"COLOR_0", glb.read_bytes())
            self.assertNotIn(b"baseColorTexture", glb.read_bytes())
            cli.main([*base, "--lod-texture", "none"])
            self.assertNotIn(b"COLOR_0", glb.read_bytes())
