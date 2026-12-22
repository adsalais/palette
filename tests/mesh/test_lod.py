import importlib.util
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from maquette.mesh import Surface, cli, extract, lods, pipeline, simplify
from maquette.mesh.lod import ambiguous_cells, lod_resolutions
from maquette.mesh.normalmap import _pair_triangles
from maquette.mesh.surface import MortonLeaves, oct_decode, xyz
from maquette.mesh.thin import ClusterMesh, defects

EXAMPLES = Path(__file__).resolve().parents[2] / "tests/mesh/examples"


def sphere(points):
    return 0.71 - np.linalg.norm(points, axis=1)


class LodTests(unittest.TestCase):
    def test_exact_signs_uniform_siblings_and_clipped_root(self):
        for field in (sphere, lambda p: p[:, 0] + p[:, 1] / 2 - 0.11):
            source = extract(field, 72)
            for m in lods(source, [9, 36, 18, 9]):
                direct = extract(field, m.n)
                np.testing.assert_array_equal(m.ids, direct.ids)
                np.testing.assert_array_equal(m.masks, direct.masks)
                np.testing.assert_equal(m.levels, direct.levels)
                np.testing.assert_array_equal(
                    np.concatenate(list(m.triangles())), np.concatenate(list(direct.triangles()))
                )
                self.assertTrue(((m.offsets >= 1) & (m.offsets <= 254)).all())
        self.assertEqual(lod_resolutions(380), [95])
        self.assertEqual(lod_resolutions(380, [95, 190]), [190, 95])
        self.assertEqual(lod_resolutions(1024), [128, 64, 32])
        for n, targets in [(64, [24]), (128, [128]), (95, [47]), (32, [4])]:
            with self.assertRaises(ValueError):
                lod_resolutions(n, targets)

    def test_uniform_and_vanishing_features(self):
        for sign in (-1, 1):
            full = extract(lambda p: np.full(len(p), sign), 32)
            for m in lods(full, [16, 8]):
                self.assertEqual(m.root_full, sign > 0)
                self.assertFalse(len(m.ids))
            tiny = extract(lambda p: sign * (np.linalg.norm(p - 1.01 / 16, axis=1) - 0.02), 32)
            self.assertGreater(len(tiny.ids), 0)
            for m in lods(tiny, [16, 8]):
                self.assertFalse(len(m.ids))
                self.assertEqual(m.root_full, sign > 0)

    def test_reduction_uses_finest_weights_and_does_not_mesh_source(self):
        source = extract(sphere, 64)
        source.rgb = np.random.default_rng(42).integers(0, 256, (len(source.ids), 3), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sphere.svo.npz"
            source.save(path, {"model": "demo"})
            with patch.object(Surface, "triangles", side_effect=AssertionError("unexpected meshing")):
                coarse = list(lods(path, [32, 16, 8]))[-1]
                alone = next(lods(source, [8]))
            np.testing.assert_equal(coarse.vertices(), alone.vertices())
            keys = xyz(source.ids, 64) // 8 @ np.array([1, 8, 64])
            for i, cell in enumerate(coarse.ids):
                children = keys == cell
                expected = source.rgb[children].mean(0)
                np.testing.assert_allclose(coarse.rgb[i], expected, atol=0.501)
            normal = oct_decode(coarse.normals)
            self.assertTrue(((normal * coarse.vertices()).sum(1) > 0).all())

    def test_thin_walls_and_simplification(self):
        source = extract(pipeline.demo_field, 128)
        source.rgb = np.tile(np.array([[51, 65, 77]], np.uint8), (len(source.ids), 1))
        strict = next(lods(source, [32]))
        self.assertGreater(ambiguous_cells(strict.masks), 0)
        protected = next(lods(source, [32], protect_thin=True))
        self.assertIsInstance(protected, ClusterMesh)
        before = protected.vertices().copy()
        reduced = simplify(protected, 0.5)
        np.testing.assert_equal(protected.vertices(), before)
        self.assertAlmostEqual(len(reduced.faces) / len(protected.faces), 0.5, places=2)
        for m in (protected, reduced):
            self.assertTrue(np.all(m.rgb == [51, 65, 77]))
            bad, _, _ = defects(m.vertices(), oct_decode(m.normals), m.faces)
            self.assertEqual(len(bad), 0)
            # The closed genus-zero vase has Euler characteristic two.
            self.assertEqual(len(m.vertices()) - len(m.faces) // 2, 2)
        with self.assertRaises(ValueError):
            simplify(protected, 0)

    def test_uv_pairs_preserve_triangle_winding(self):
        source = extract(sphere, 32)
        faces = np.concatenate(list(source.triangles()))
        tiles, paired = _pair_triangles(source.vertices(), faces)
        self.assertGreater(paired, 0)
        actual = np.concatenate((tiles[:, :3], tiles[:paired, [0, 2, 3]]))

        def oriented(tri):
            return sorted(min((a, b, c), (b, c, a), (c, a, b)) for a, b, c in tri.tolist())

        self.assertEqual(oriented(faces), oriented(actual))

    def test_workflow_options_and_standalone_cache(self):
        plan, _ = cli.jobs(["--config", str(EXAMPLES / "full.yaml"), "--no-lod"])
        self.assertIsNone(plan[0].lod)
        self.assertEqual(plan[0].normal_map, 0)
        self.assertEqual((plan[0].simplify, plan[0].simplify_factor), (1.0, 1.0))
        for example, fraction in (("gpu-07-lod", 1.0), ("gpu-08-simplify", 0.5)):
            plan, _ = cli.jobs(["--config", str(EXAMPLES / f"{example}.yaml")])
            self.assertEqual(plan[0].resolution, [128, 64, 32])
            self.assertEqual(plan[0].simplify, fraction)
            self.assertEqual(plan[0].simplify_factor, 1.0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli.main(["demo", "-r", "64", "--preview", "0", "--lod", "16", "--output", tmp])
            source = root / "demo/64/vase.svo.npz"
            before = source.read_bytes()
            dest = root / "lod/demo/16"
            self.assertTrue((dest / "vase.png").exists())
            ply = dest / "vase.ply"
            original = ply.read_bytes()
            cmd = ["lod", str(source), "-r", "16", "--output", str(root / "lod")]
            with patch.object(MortonLeaves, "load", side_effect=AssertionError("cache miss")):
                cli.main(cmd)
            ply.write_bytes(b"partial")
            cli.main(cmd)
            self.assertEqual(ply.read_bytes(), original)
            cli.main([*cmd, "--simplify", "0.5", "--no-lod-previews"])
            self.assertTrue((dest / "vase.keep-0.5.ply").exists())
            self.assertEqual(ply.read_bytes(), original)
            self.assertEqual(source.read_bytes(), before)

    def test_progressive_lods_and_partial_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "s.svo.npz"
            extract(sphere, 64).save(source, {"model": "mini"})
            config = root / "lod.yaml"
            config.write_text("""action: lod
inputs: s.svo.npz
output: meshes
resolution: [8, 32, 16, 16]
simplify: 0.75
simplify_factor: 0.8
lod_previews: false
report: results.jsonl
""")
            cmd = ["--config", str(config)]
            cli.main(cmd)
            for grid, fraction in [(32, 0.75), (16, 0.6), (8, 0.48)]:
                stem = root / f"meshes/mini/{grid}/s.keep-{fraction}"
                manifest = json.loads(Path(f"{stem}.lod.json").read_text())
                self.assertEqual(manifest["settings"]["simplify"], fraction)
                mesh = manifest["mesh"]
                self.assertAlmostEqual(mesh["triangles"], mesh["original_triangles"] * fraction, delta=2)
            last = root / "meshes/mini/8/s.keep-0.48.ply"
            original = last.read_bytes()
            last.unlink()
            cli.main(cmd)
            self.assertEqual(last.read_bytes(), original)
            rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
            self.assertEqual(
                [(r["fraction"], r["status"]) for r in rows if r["stage"] == "lod"][-3:],
                [(0.75, "cached"), (0.6, "cached"), (0.48, "ok")],
            )
            cli.main([*cmd, "--simplify", "1", "--simplify-factor", "0.5"])
            self.assertTrue((root / "meshes/mini/32/s.ply").is_file())
            self.assertTrue((root / "meshes/mini/16/s.keep-0.5.ply").is_file())
            self.assertTrue((root / "meshes/mini/8/s.keep-0.25.ply").is_file())

    def test_progressive_inline_and_validation(self):
        for example in ("full", "lod", "gpu-09-progressive"):
            plan, _ = cli.jobs(["--config", str(EXAMPLES / f"{example}.yaml")])
            self.assertEqual((plan[0].simplify, plan[0].simplify_factor), (0.5, 0.5))
        for invalid in ("0", "-1", "1.1", "nan", "inf"):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit):
                cli.parse(["lod", "s.svo.npz", "--simplify-factor", invalid])
        with self.assertRaises(SystemExit):
            cli.parse(["demo", "--simplify-factor", "0.5"])

    def test_batch_continues_after_bad_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            extract(sphere, 32).save(root / "good.svo.npz", {"model": "mini"})
            (root / "bad.svo.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(RuntimeError, "bad.svo"):
                cli.main(["lod", tmp, "--output", tmp, "-r", "16", "--no-lod-previews"])
            self.assertTrue((root / "mini/16/good.ply").is_file())

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the lod extra")
    def test_normal_maps_on_both_uv_layouts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "s.svo.npz"
            tree = extract(sphere, 32)
            tree.rgb = np.full((len(tree.ids), 3), 127, np.uint8)
            tree.save(source, {"model": "mini"})
            for fraction, name in [(1.0, "s"), (0.5, "s.keep-0.5")]:
                cli.main(
                    [
                        "lod",
                        str(source),
                        "--output",
                        tmp,
                        "-r",
                        "16",
                        "--normal-map",
                        "128",
                        "--no-lod-previews",
                        "--simplify",
                        str(fraction),
                    ]
                )
                dest = root / "mini/16"
                raw = (dest / f"{name}.glb").read_bytes()
                magic, version, length, size, kind = struct.unpack_from("<4sIII4s", raw)
                self.assertEqual((magic, version, length, kind), (b"glTF", 2, len(raw), b"JSON"))
                doc = json.loads(raw[20 : 20 + size])
                binary = raw[28 + size :]
                self.assertEqual(len(binary), doc["buffers"][0]["byteLength"])

                def view(index):
                    desc = doc["bufferViews"][index]
                    offset = desc["byteOffset"]
                    self.assertEqual(offset % 4, 0)
                    return binary[offset : offset + desc["byteLength"]]

                def array(index):
                    accessor = doc["accessors"][index]
                    dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
                    return np.frombuffer(view(accessor["bufferView"]), dtype).reshape(accessor["count"], -1)

                prim = doc["meshes"][0]["primitives"][0]
                attrs = {key: array(idx) for key, idx in prim["attributes"].items()}
                self.assertIn("COLOR_0", attrs)
                self.assertLess(array(prim["indices"]).max(), len(attrs["POSITION"]))
                self.assertTrue(((attrs["TEXCOORD_0"] >= 0) & (attrs["TEXCOORD_0"] <= 1)).all())
                tangent = attrs["TANGENT"][:, :3]
                np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1, atol=1e-5)
                np.testing.assert_allclose((tangent * attrs["NORMAL"]).sum(1), 0, atol=1e-5)
                png = dest / f"{name}.normal.png"
                self.assertEqual(view(doc["images"][0]["bufferView"]), png.read_bytes())
                with Image.open(png) as image:
                    self.assertEqual(image.size, (128, 128))
                    self.assertGreater(np.asarray(image)[:, :, 0].std(), 0)
