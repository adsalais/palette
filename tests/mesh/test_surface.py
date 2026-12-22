import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from maquette.mesh import cli, files, pipeline
from maquette.mesh.paint import reference
from maquette.mesh.surface import (
    BOUND,
    EMPTY,
    FULL,
    SURFACE,
    VERSION,
    Refiner,
    Surface,
    extract,
    morton,
    oct_decode,
    oct_encode,
    unmorton,
    xyz,
)


def sphere(p):
    return 0.71 - np.linalg.norm(p, axis=1)


class SurfaceTests(unittest.TestCase):
    def test_solid_and_hollow(self):
        ball = extract(sphere, 64, seed_grid=16)
        self.assertEqual(ball.classify([32, 32, 32]), FULL)
        # At least one full node covers an 8x8x8 block, with no descendants.
        self.assertTrue(any(bits.any() for _, bits in ball.levels[3:]))
        for depth, (parents, bits) in enumerate(ball.levels):
            child_prefixes = morton(ball.ids[:, None] // np.array([1, 64, 4096]) % 64) >> (3 * depth)
            for child in range(8):
                full = parents[((bits >> child) & 1) != 0] * 8 + child
                self.assertFalse(np.intersect1d(full, child_prefixes).size)

        shell = extract(lambda p: 0.18 - np.abs(np.linalg.norm(p, axis=1) - 0.57), 64, seed_grid=16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shell.svo.npz"
            shell.save(path, {})
            saved = Surface.load(path)
            np.testing.assert_array_equal(
                saved.classify(
                    [[32, 32, 32], [50, 32, 32], [63, 32, 32], [55, 32, 32], [-1, 32, 32], [64, 32, 32]]
                ),
                [EMPTY, FULL, EMPTY, SURFACE, EMPTY, EMPTY],
            )
            self.assertFalse(saved.contains([0, 0, 0]))
            self.assertTrue(saved.contains([0.57, 0, 0]))
            self.assertFalse(saved.contains([2, 0, 0]))

    def test_clipped_parents_against_dense_reference(self):
        for n in (17, 26, 48):
            # The solid extends to the boundary of the non-power-of-two domain.
            def plane(p):
                return p[:, 0] + 0.32 * p[:, 1] - 0.21 * p[:, 2] + 0.043

            tree = extract(plane, n, seed_grid=8)
            p = np.indices((n, n, n)).reshape(3, -1).T
            lower = p * (2 * BOUND / n) - BOUND
            lo = plane(lower) - 0.21 * (2 * BOUND / n)
            hi = plane(lower) + 1.32 * (2 * BOUND / n)
            expected = np.where(lo > 0, FULL, np.where(hi <= 0, EMPTY, SURFACE))
            np.testing.assert_array_equal(tree.classify(p), expected)
            np.testing.assert_array_equal(tree.contains([[0, 0, 0], [-0.09, 0, 0]]), [True, False])

    def test_uniform_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sign, state in [(1, FULL), (-1, EMPTY)]:
                tree = extract(lambda p: np.full(len(p), sign), 380)
                self.assertFalse(tree.levels)
                self.assertFalse(len(tree.ids))
                path = Path(tmp) / "root.svo.npz"
                tree.save(path, {})
                restored = Surface.load(path)
                np.testing.assert_array_equal(
                    restored.classify([[0, 0, 0], [379, 379, 379], [380, 0, 0]]), [state, state, EMPTY]
                )

    def test_legacy_upgrade(self):
        tree = extract(sphere, 32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.svo.npz"
            tree.save(path, {"model": "demo"})
            with np.load(path) as data:
                old = {
                    k: data[k]
                    for k in data
                    if k not in ("version", "root_full", "full", "mixed", "offset_bits", "compression")
                }
            old["delta"] = np.diff(np.sort(morton(xyz(tree.ids, tree.n))), prepend=np.uint32(0))
            for version in (1, 2):
                state = (
                    {}
                    if version == 1
                    else dict(root_full=False, full=np.concatenate([m for _, m in tree.levels]))
                )
                np.savez_compressed(path, version=version, **old, **state)
                self.assertTrue(Surface.load(path).contains([0, 0, 0]))
                cli.main(["upgrade", tmp])
                with np.load(path) as data:
                    self.assertEqual(int(data["version"]), VERSION)
                    self.assertTrue(data["full"].any())
                    self.assertEqual(len(data["full"]), (sum(len(m) for _, m in tree.levels) + 7) // 8)
                    self.assertNotIn("delta", data)
                    self.assertIn("mixed", data)
                    for key in old.keys() - {"delta"}:
                        np.testing.assert_array_equal(data[key], old[key])
                self.assertEqual(files.metadata(path), {"model": "demo"})
                np.testing.assert_array_equal(Surface.load(path).vertices(), tree.vertices())

    def test_reuse_points_and_resume(self):
        seen = []

        def counted(p):
            seen.append(p)
            return sphere(p)

        refiner = Refiner(counted, 16)
        first = refiner.extract(32)
        last = refiner.extract(64)
        points = np.concatenate(seen)
        self.assertEqual(len(np.unique(points, axis=0)), len(points))
        resumed = Refiner(sphere, 16)
        resumed.resume(first)
        independent = Refiner(sphere, 16, cache=False)
        for tree in (resumed.extract(64), independent.extract(64)):
            for name in ("ids", "masks", "offsets", "normals"):
                np.testing.assert_array_equal(getattr(last, name), getattr(tree, name))
        # A non-dyadic target starts its own chain.
        np.testing.assert_array_equal(refiner.extract(76).ids, extract(sphere, 76, 16).ids)

    def test_packing(self):
        points = np.random.default_rng(42).integers(0, 1024, size=(5000, 3))
        np.testing.assert_array_equal(unmorton(morton(points)), points)
        vectors = np.vstack((points - 511.5, np.eye(3), -np.eye(3)))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        recovered = oct_decode(oct_encode(vectors))
        self.assertGreater((vectors * recovered).sum(1).min(), 0.9998)

    def test_sparse_roundtrip_and_closed_mesh(self):
        calls = []

        def field(points):
            calls.append(len(points))
            return sphere(points)

        tree = extract(field, 128, seed_grid=16)
        self.assertLess(sum(calls), 129**3 // 3)
        self.assertLess(len(tree.ids), 128**3 // 20)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sphere.svo.npz"
            tree.save(out, {"model": "demo"})
            self.assertLess(out.stat().st_size, len(tree.ids) * 7)
            restored = Surface.load(out)
            np.testing.assert_array_equal(restored.vertices(), tree.vertices())
            np.testing.assert_array_equal(restored.normals, tree.normals)
            vertices = restored.vertices()
            self.assertLess(np.abs(sphere(vertices)).max(), 0.001)
            self.assertGreater((vertices * oct_decode(restored.normals)).sum(axis=1).min(), 0.70)
            faces = np.concatenate(list(restored.triangles()))
            a, b, c = vertices[faces].transpose(1, 0, 2)
            self.assertGreaterEqual(((np.cross(b - a, c - a)) * a).sum(axis=1).min(), -1e-8)
            edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
            _, counts = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
            np.testing.assert_array_equal(counts, 2)
            self.assertEqual(len(vertices) - len(counts) + len(faces), 2)

    def test_non_power_of_two_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli.main(["demo", "-r", "48", "--preview", "24", "--output", tmp, "--seed-grid", "12"])
            root = Path(tmp) / "demo"
            path = root / "48" / "vase.svo.npz"
            self.assertTrue((root / "24" / "vase.png").is_file())
            self.assertFalse((root / "48" / "vase.ply").exists())
            cli.main(["export", str(path)])
            with Image.open(root / "48" / "vase.png") as png:
                self.assertEqual(png.size, (512, 512))
                self.assertGreater(np.asarray(png).std(), 15)
            raw = (root / "48" / "vase.ply").read_bytes()
            header, data = raw.split(b"end_header\n")
            self.assertIn(b"property float nz", header)
            v, f = [int(line.split()[-1]) for line in header.splitlines() if line.startswith(b"element")]
            self.assertEqual(len(data), v * 24 + f * 13)
            self.assertGreater(f, 0)
            with self.assertRaises(ValueError):
                reference(path, root)

    def test_invalid_queries(self):
        for f in [lambda p: np.zeros(len(p)), lambda p: np.full(len(p), np.nan)]:
            with self.assertRaises(ValueError):
                extract(f, 32)
        with self.assertRaises(ValueError):
            cli.parse(["demo", "-r", "1025"])


class TestBatch(unittest.TestCase):
    def test_failed_fp8_does_not_skip_fp4(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline.mp, "get_context") as ctx:
            src = Path(tmp) / "chair.png"
            Image.new("RGB", (4, 4)).save(src)
            first, second = unittest.mock.Mock(exitcode=1), unittest.mock.Mock(exitcode=0)
            ctx.return_value.Process.side_effect = [first, second]
            args = cli.parse(["encode", str(src), "--model", "2.1", "--quant", "both", "--output", tmp])
            files, failures = pipeline.generation_batch(args)
            self.assertEqual(failures, ["fp8"])
            self.assertEqual([p.name for p in files], ["chair.fp4.latent.npz"])
            second.join.assert_called_once()

    def test_variants(self):
        for mode in (None, "fp4", "fp8", "both"):
            self.assertEqual(pipeline.modes("mini", mode), ["fp16"])
        for model in ["2.0", "2.1"]:
            self.assertEqual(pipeline.modes(model, "both"), ["fp8", "fp4"])

    def test_stages_and_cache(self):
        events = []

        class FakeBackend:
            def __init__(self, model, args, quant=None):
                events.append(quant or "decoder")

            def generate(self, source, seed, steps):
                events.append(("image", source.name, seed))
                return np.full((1, 4096, 64), seed, dtype=np.float16)

            def field(self, latent, chunk_size):
                self_check = int(latent[0, 0, 0])
                events.append(("field", self_check))
                return sphere

        class InlineProcess:
            def __init__(self, target, args):
                self.fn = lambda: target(*args)

            def start(self):
                self.fn()

            def join(self):
                self.exitcode = 0
                events.append("exit")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "Backend", FakeBackend),
            patch.object(pipeline.mp, "get_context") as ctx,
        ):
            ctx.return_value.Process = InlineProcess
            src = Path(tmp) / "inputs"
            src.mkdir()
            for name in ["a.png", "b.png"]:
                Image.new("RGB", (4, 4)).save(src / name)
            cmd = [
                "run",
                str(src),
                "--model",
                "2.1",
                "--quant",
                "both",
                "--device",
                "cpu",
                "--seed",
                "10",
                "--output",
                tmp,
                "--preview",
                "0",
                "-r",
                "32",
                "64",
            ]
            cli.main(cmd)
            one = [("image", "a.png", 10), ("image", "b.png", 10), "exit"]
            self.assertEqual(events, ["fp8"] + one + ["fp4"] + one + ["decoder"] + [("field", 10)] * 4)
            base = Path(tmp) / "2.1"
            self.assertEqual(len(list((base / "latents").glob("*.latent.npz"))), 4)
            self.assertEqual(len(list((base / "64").glob("*.svo.npz"))), 4)
            path = base / "32" / "a.fp4.svo.npz"
            self.assertEqual(reference(path, src), src / "a.png")
            events.clear()
            cli.main(cmd)
            self.assertFalse(events)
            cli.main(
                [
                    "decode",
                    str(base / "latents" / "a.fp8.latent.npz"),
                    "--output",
                    tmp,
                    "--device",
                    "cpu",
                    "--preview",
                    "0",
                    "-r",
                    "24",
                ]
            )
            self.assertEqual(events, ["decoder", ("field", 10)])
            Image.new("RGB", (4, 4), "blue").save(src / "a.png")
            with self.assertRaises(ValueError):
                cli.main(cmd)
            with self.assertRaises(ValueError):
                reference(path, src)
