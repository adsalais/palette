import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from maquette.mesh import cli, pipeline
from maquette.mesh.models import checkpoint_id

EXAMPLES = Path(__file__).resolve().parents[2] / "tests/mesh/examples"


class DiagnosticsTests(unittest.TestCase):
    def test_plans(self):
        jobs, _ = cli.jobs(["--config", str(EXAMPLES / "gpu-02-models.yaml")])
        self.assertEqual(
            [(j.model, j.quant) for j in jobs], [(m, q) for m in ("2.0", "2.1") for q in ("fp4", "fp8")]
        )
        self.assertTrue(
            all(
                j.force and j.cpu_conditioner and j.continue_on_error and j.inputs[0].exists() for j in jobs
            )
        )
        chunks, _ = cli.jobs(["--config", str(EXAMPLES / "gpu-03-chunks.yaml")])
        self.assertEqual([j.chunk for j in chunks], [512, 1024, 2048, 4096, 8192])
        self.assertEqual(len(set(j.output for j in chunks)), 5)
        sweep, _ = cli.jobs(["--config", str(EXAMPLES / "gpu-04-resolution.yaml")])
        self.assertEqual(sweep[0].resolution, [128, 256, 512, 1024])
        self.assertEqual(sweep[0].inputs, chunks[0].inputs)

    def test_checkpoint_identity(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            f = root / "model.fp16.ckpt"
            cfg = root / "config.yaml"
            f.write_bytes(b"test")
            cfg.write_text("model: {}")
            a = checkpoint_id("2.1", root)
            f.write_bytes(b"diff")
            b = checkpoint_id("2.1", root)
            cfg.write_text("model: new")
            self.assertEqual(len({a, b, checkpoint_id("2.1", root), checkpoint_id("2.1", None)}), 4)

    def test_partial_worker(self):
        class Backend:
            def __init__(self, *args):
                pass

            def generate(self, src, *args):
                if src.name == "bad.png":
                    raise RuntimeError("simulated OOM")
                return np.ones(1)

        class Worker:
            def __init__(self, target, args):
                self.fn = lambda: target(*args)

            def start(self):
                try:
                    self.fn()
                    self.exitcode = 0
                except RuntimeError:
                    self.exitcode = 1

            def join(self):
                pass

        with (
            TemporaryDirectory() as d,
            patch.object(pipeline, "Backend", Backend),
            patch.object(pipeline.mp, "get_context") as ctx,
            redirect_stderr(io.StringIO()),
        ):
            ctx.return_value.Process = Worker
            root = Path(d)
            for name in ("a.png", "bad.png", "c.png"):
                (root / name).write_bytes(b"test")
            stale = root / "mini" / "latents" / "bad.fp16.latent.npz"
            stale.parent.mkdir(parents=True)
            stale.write_bytes(b"old")
            args = cli.parse(
                [
                    "encode",
                    d,
                    "--model",
                    "mini",
                    "--force",
                    "--device",
                    "cpu",
                    "--output",
                    d,
                    "--report",
                    d + "/log.jsonl",
                ]
            )
            files, failures = pipeline.generation_batch(args)
            self.assertEqual([path.name for path in files], ["a.fp16.latent.npz", "c.fp16.latent.npz"])
            self.assertEqual(failures, ["fp16"])
            self.assertEqual(stale.read_bytes(), b"old")
            report = [json.loads(line) for line in args.report.read_text().splitlines()]
            self.assertEqual([r["status"] for r in report], ["ok", "ok", "error", "ok"])
            self.assertIn("simulated OOM", report[2]["error"])

    def test_report_and_resume_workflow(self):
        with TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            base = Path(d)
            config = base / "plan.yaml"
            config.write_text("""action: demo
report: logs/results.jsonl
output: results
continue_on_error: true
preview: 0
jobs:
  - {resolution: 16}
  - {resolution: 32}
  - {resolution: 32}
""")
            original = pipeline.execute

            def fail_first(args):
                if args.resolution == [16]:
                    raise RuntimeError("simulated failure")
                return original(args)

            with (
                patch.object(pipeline, "execute", fail_first),
                self.assertRaisesRegex(RuntimeError, "Failed jobs: 1"),
            ):
                cli.main(["--config", str(config)])
            rows = [json.loads(line) for line in (base / "logs" / "results.jsonl").read_text().splitlines()]
            self.assertEqual([r["status"] for r in rows if r["stage"] == "job"], ["error", "ok", "ok"])
            self.assertEqual([r["status"] for r in rows if r["stage"] == "decode"], ["ok", "cached"])
            self.assertTrue(all("seconds" in r for r in rows))
