import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from palette.mesh import cli, paint, pipeline
from palette.mesh.surface import Surface, extract

EXAMPLES = Path(__file__).resolve().parents[2] / "tests/mesh/examples"


class WorkflowTests(unittest.TestCase):
    def test_paint_color_storage_is_opt_in(self):
        for args in (
            ["run", "chair.png", "--model", "mini", "--texture"],
            ["decode", "chair.latent.npz", "--texture", "--references", "."],
            ["paint", "chair.svo.npz", "--references", "."],
            *[
                ["--config", str(EXAMPLES / name)]
                for name in ("full.yaml", "paint.yaml", "gpu-06-paint.yaml")
            ],
        ):
            with self.subTest(args=args):
                jobs, _ = cli.jobs(args)
                self.assertFalse(jobs[0].store_voxel_colors)
                jobs, _ = cli.jobs([*args, "--store-voxel-colors"])
                self.assertTrue(jobs[0].store_voxel_colors)

    def test_mini_ignores_quant(self):
        config = str(EXAMPLES / "full.yaml")
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            jobs, _ = cli.jobs(["--config", config, "--model", "mini"])
            self.assertIsNone(jobs[0].quant)
            args = cli.parse(["encode", "chair.png", "--model", "mini", "--quant", "both"])
            self.assertIsNone(args.quant)
            self.assertEqual(stderr.getvalue(), "")

    def test_examples(self):
        for path in EXAMPLES.glob("*.yaml"):
            with self.subTest(path=path):
                jobs, dry = cli.jobs(["--config", str(path), "--dry-run"])
                self.assertTrue(dry)
                self.assertTrue(jobs)
                if path.name not in {"normal-guided.yaml", "storage.yaml"}:
                    for job in jobs:
                        if hasattr(job, "offset_bits"):
                            self.assertEqual(job.offset_bits, 0)
                        if hasattr(job, "reconstruction"):
                            self.assertEqual(job.reconstruction, "guided")
        jobs, _ = cli.jobs(["--config", str(EXAMPLES / "compare.yaml")])
        self.assertEqual([j.model for j in jobs], ["2.0"])

    def test_compact_yaml_defaults_and_overrides(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "defaults.yaml"
            config.write_text("""jobs:
  - {action: run, model: mini, inputs: input.png}
  - {action: decode, inputs: saved.latent.npz}
  - {action: demo}
  - {action: repack, inputs: old.svo.npz, output: out}
  - {action: demo, offset_bits: 6, reconstruction: midpoint}
""")
            args = ["--config", str(config), "--dry-run"]
            jobs, _ = cli.jobs(args)
            self.assertEqual([j.offset_bits for j in jobs], [0, 0, 0, 0, 6])
            self.assertTrue(all(j.reconstruction == "guided" for j in jobs[:3]))
            self.assertEqual(jobs[-1].reconstruction, "midpoint")
            override, _ = cli.jobs([*args, "--offset-bits", "8"])
            self.assertTrue(all(j.offset_bits == 8 for j in override))
            self.assertEqual(cli.parse(["demo"]).offset_bits, 8)

    def test_cli_overrides(self):
        path = str(EXAMPLES / "full.yaml")
        jobs, _ = cli.jobs(["--config", path])
        self.assertTrue(jobs[0].texture)
        self.assertEqual(jobs[0].inputs, [EXAMPLES.parent / "inputs"])
        jobs, _ = cli.jobs(
            [
                "run",
                "override.png",
                "--config",
                path,
                "--no-mesh",
                "--no-texture",
                "--quant",
                "fp8",
                "--size",
                "1024",
                "-r",
                "128",
                "512",
                "--output",
                "elsewhere",
            ]
        )
        args = jobs[0]
        self.assertEqual(args.inputs, [Path("override.png")])
        self.assertFalse(args.mesh or args.texture)
        self.assertEqual(
            (args.quant, args.size, args.resolution, args.output),
            ("fp8", 1024, [128, 512], Path("elsewhere")),
        )

    def test_validation_before_execution(self):
        with TemporaryDirectory() as tmp, patch.object(pipeline, "execute") as run:
            config = Path(tmp) / "workflow.yaml"
            for bad in [
                "action: demo\nmesh: 'no'",
                "action: demo\nresolution: 64\nresolution: 32",
                "action: run\ninputs: [item.png]\nmodel: mini\ntexture: {unknown: true}",
                "jobs: [{action: demo}, {action: demo, typo: 10}]",
                "!!python/object/apply:os.system ['false']",
            ]:
                config.write_text(bad)
                with self.assertRaises(ValueError):
                    cli.main(["--config", str(config)])
            run.assert_not_called()

    def test_ordered_stages_and_dry_run(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            config = Path(tmp) / "workflow.yaml"
            config.write_text("""jobs:
  - {action: demo, resolution: 32, preview: 0, output: out}
  - {action: query, tree: out/demo/32/vase.svo.npz, point: [0,-0.75,0]}
""")
            cli.main(["--config", str(config), "--dry-run"])
            self.assertFalse((Path(tmp) / "out").exists())
            cli.main(["--config", str(config)])
            self.assertTrue(log.getvalue().strip().endswith("inside"))


class ColorTests(unittest.TestCase):
    def test_color_roundtrip_and_export(self):
        tree = extract(lambda p: 0.7 - np.linalg.norm(p, axis=1), 32)
        tree.rgb = np.zeros((len(tree.ids), 3), np.uint8)
        tree.rgb[:, 0] = np.arange(len(tree.ids)) % 155 + 100
        tree.paint = {"size": 512}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sphere.svo.npz"
            tree.save(path, {"source": "test"})
            restored = Surface.load(path)
            np.testing.assert_array_equal(restored.rgb, tree.rgb)
            np.testing.assert_array_equal(restored.vertices(), tree.vertices())
            np.testing.assert_array_equal(restored.normals, tree.normals)
            self.assertEqual(restored.paint, tree.paint)
            cli.main(["export", str(path)])
            header, data = (Path(tmp) / "sphere.ply").read_bytes().split(b"end_header\n")
            self.assertIn(b"property uchar red", header)
            rows = np.frombuffer(data, dtype=np.uint8, count=len(tree.ids) * 27).reshape(-1, 27)
            np.testing.assert_array_equal(rows[:, 24:], tree.rgb)
            with Image.open(Path(tmp) / "sphere.png") as png:
                r, g, b = png.getpixel((256, 256))
                self.assertGreater(r, max(g, b) + 50)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
    def test_uv_transfer(self):
        atlas = Image.fromarray(
            np.array([[[0, 0, 255], [255, 255, 255]], [[255, 0, 0], [0, 255, 0]]], np.uint8)
        )
        mesh = SimpleNamespace(
            vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            faces=[[0, 1, 2]],
            visual=SimpleNamespace(uv=[[0, 0], [1, 0], [0, 1]], material=SimpleNamespace(image=atlas)),
        )
        samples = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.1], [0.5, -0.5, 0]])
        np.testing.assert_array_equal(
            paint.bake_colors(samples, mesh),
            [[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128], [128, 128, 0]],
        )

    def test_textured_workflow(self):
        events = []

        class InlineProcess:
            def __init__(self, target, args):
                self.fn = lambda: target(*args)

            def start(self):
                self.fn()

            def join(self):
                events.append("exit")
                self.exitcode = 0

        class FakeBackend:
            def __init__(self, model, args, mode=None):
                events.append(mode or "decode")

            def generate(self, src, seed, steps):
                return np.ones(1)

            def field(self, latent, chunk):
                return lambda p: 0.7 - np.linalg.norm(p, axis=1)

        def fake_painter(size):
            events.append("paint")
            return lambda mesh, image: SimpleNamespace()

        def fake_delight():
            events.append("delight")
            return lambda image: Image.new("RGB", (4, 4))

        with (
            TemporaryDirectory() as tmp,
            patch.object(pipeline.mp, "get_context") as ctx,
            patch.object(pipeline, "Backend", FakeBackend),
            patch.object(paint, "load_painter", fake_painter),
            patch.object(paint, "load_delight", fake_delight),
            patch.object(paint, "mesh_for_paint", return_value=None),
            patch.object(paint, "export_painted", lambda path, tree, mesh: path.write_bytes(b"fixture")),
            patch.object(paint, "bake_colors", side_effect=lambda p, m: np.full(p.shape, 127, np.uint8)),
        ):
            ctx.return_value.Process = InlineProcess
            base = Path(tmp)
            for name in ("a.png", "b.png"):
                Image.new("RGB", (4, 4)).save(base / name)
            config = base / "batch.yaml"
            config.write_text("""action: run
inputs: [a.png, b.png]
output: out
model: mini
device: cpu
resolution: 32
preview: 16
lod: [16]
lod_previews: false
texture: {size: 512, max_faces: 12000, store_voxel_colors: true}
""")
            cli.main(["--config", str(config)])
            self.assertEqual(events, ["fp16", "exit", "decode", "exit", "paint", "exit"])
            root = base / "out" / "mini"
            self.assertEqual(len(list(root.rglob("*.glb"))), 2)
            for path in root.glob("32/*.svo.npz"):
                tree = Surface.load(path)
                self.assertEqual(tree.paint["max_faces"], 12000)
                self.assertTrue((tree.rgb == 127).all())
            self.assertIsNone(Surface.load(root / "16/a.fp16.svo.npz").rgb)
            for name in ("a", "b"):
                ply = base / "out/lod/mini/16" / f"{name}.fp16.ply"
                self.assertIn(b"property uchar red", ply.read_bytes()[:512])
            events.clear()
            cli.main(["--config", str(config)])
            self.assertNotIn("paint", events)
            cli.main(["--config", str(config), "--remove-light"])
            self.assertEqual(events[-4:], ["delight", "exit", "paint", "exit"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
    def test_large_face_beats_eight_nearer_centroids(self):
        big = [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]
        verts = big + [[x, y, i / 1000] for i in range(1, 9) for x, y in ((0, 0), (0.01, 0), (0, 0.01))]
        atlas = Image.fromarray(np.array([[[255, 0, 0], [0, 0, 255]]], np.uint8))
        mesh = SimpleNamespace(
            vertices=verts,
            faces=np.arange(27).reshape(-1, 3),
            visual=SimpleNamespace(uv=[[0, 0]] * 3 + [[1, 0]] * 24, material=SimpleNamespace(image=atlas)),
        )
        np.testing.assert_equal(paint.bake_colors(np.array([[0, 0, 0.0]]), mesh), [[255, 0, 0]])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
    def test_projection_vs_exhaustive_search(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(64, 3))
        tris = rng.normal(size=(55, 3, 3))
        uv = rng.uniform(size=(55, 3, 2))
        expected = paint.closest_uv(
            points, np.broadcast_to(tris, (64, *tris.shape)), np.broadcast_to(uv, (64, *uv.shape))
        )
        np.testing.assert_allclose(paint.nearest_uv(points, tris, uv, paint.face_index(tris)), expected)
