"""Run the shipped laptop probes with a local worker and simulated GPU readings."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from maquette.images.cli import main
from maquette.images.engine import mark_worker
from maquette.images.models import MODELS
from maquette.images.workflow import load_workflow

ROOT = Path(__file__).resolve().parents[2]
ENGINE = r"""
import os, sys
from pathlib import Path
from PIL import Image

def field():
    data = bytearray()
    while True:
        byte = sys.stdin.buffer.read(1)
        if not byte:
            sys.exit(0)
        if byte == b"\0":
            return data.decode()
        data.extend(byte)

def generate(args):
    def arg(key):
        return args[args.index(key)+1]
    if arg("--prompt") == "fail":
        sys.exit(9)
    target = Path(arg("--output"))
    n = int(arg("--batch-count"))
    size = int(arg("--width"))
    if "--ref-image" in args:
        with Image.open(arg("--ref-image")) as image:
            assert image.mode == "RGB"
    for i in range(n):
        dest = target if n == 1 else target.with_name(f"candidate_{i}.png")
        Image.new("RGB",(size,size),"white").save(dest)

if sys.argv[1] == "--help":
    print("--backend --params-backend --max-vram --max-ram --vae --width --height --steps --cfg-scale "
          "--sampling-method --seed --prompt --output --output-begin-idx --mmap --threads --llm "
          "--diffusion-model --vae-tiling --batch-count --ref-image --list-devices")
elif sys.argv[1] == "--list-devices":
    print("cpu cuda0")
elif sys.argv[1] == "--refgen-worker-v1":
    while True:
        generate([field() for i in range(int(field()))])
        os.write(int(sys.argv[2]), b"1")
else:
    generate(sys.argv)
"""


class ProbeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.examples = self.root / "examples"
        shutil.copytree(ROOT / "tests/images/examples", self.examples)
        self.configs = sorted(self.examples.glob("gpu-*.yaml"))
        self.weights = self.root / "weights"
        self.engine = self.root / "sd-cli"
        self.engine.write_text(f"#!{sys.executable}\n" + ENGINE)
        self.engine.chmod(0o700)
        mark_worker(self.engine)
        self.monitor = self.root / "nvidia-smi"
        self.monitor.write_text(
            '#!/bin/sh\ncase "$*" in\n *memory.used*) echo 3500 ;;\n'
            ' *) echo "Test GPU, 555, 6144, 5700" ;;\nesac\n'
        )
        self.monitor.chmod(0o700)
        self.enterContext(patch.dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"]))
        os.environ.pop("MAQUETTE_DEVICE", None)  # The fake engine lists cuda0.

    def make_weights(self):
        for model in MODELS.values():
            for asset in model.files:
                path = self.weights / asset.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")

    def invoke(self, config, *extra, expected=0):
        log = io.StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            status = main(
                [
                    "run",
                    "--config",
                    str(config),
                    "--sd-cli",
                    str(self.engine),
                    "--weights",
                    str(self.weights),
                    *extra,
                ]
            )
        self.assertEqual(status, expected, log.getvalue())

    def test_workflows_in_order(self):
        self.invoke(self.configs[0])
        hardware = load_workflow(self.configs[0], {})
        machine = json.loads(hardware.report.read_text())
        self.assertEqual(machine["gpu0_total_mib"], 6144)
        self.assertEqual(machine["gpu0_free_mib"], 5700)
        self.assertTrue(machine["cache_available"])
        self.assertEqual(machine["status"], "ok")
        self.assertFalse(self.weights.exists())
        self.make_weights()
        for config in self.configs[1:]:
            with self.subTest(config=config.name):
                self.invoke(config)
                workflow = load_workflow(config, {})
                rows = [json.loads(line) for line in workflow.report.read_text().splitlines()]
                self.assertEqual(len(rows), len(workflow.jobs))
                for job, row in zip(workflow.jobs, rows, strict=True):
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["name"], job.name)
                    self.assertEqual(row["low_ram"], job.low_ram)
                    self.assertEqual(row["effective_ram_gib"], job.effective_ram_gib)
                    self.assertEqual(row["action"], "edit" if job.reference else "run")
                    self.assertEqual(len(row["images"]), job.count)
                    self.assertTrue(all(Path(path).is_file() for path in row["images"]))
                    self.assertIn("seconds_per_image", row)
                    self.assertEqual(row["gpu0_peak_mib"], 3500)
                    if workflow.isolate_jobs:
                        self.assertEqual(row["cache"], "cold")
                if config.name == "gpu-06-cache.yaml":
                    self.assertEqual([r["cache"] for r in rows], ["cold", "warm", "warm", "off"])

    def test_failed_trials_append_and_respect_cli_overrides(self):
        self.make_weights()
        config = self.examples / "failure.yaml"
        config.write_text(
            "output: ../output\nreport: default.jsonl\ncontinue_on_error: true\nmeasure: true\n"
            "jobs:\n  - prompt: fail\n  - prompt: success\n"
        )
        report = self.root / "custom.jsonl"
        self.invoke(config, "--report", str(report), expected=1)
        self.invoke(config, "--report", str(report), "--no-keep-going", expected=1)
        rows = [json.loads(line) for line in report.read_text().splitlines()]
        self.assertEqual([r["status"] for r in rows], ["error", "ok", "error"])
        self.assertIn("engine stopped", rows[0]["error"])
        self.assertEqual(rows[0]["gpu0_peak_mib"], 3500)
        self.assertFalse((self.examples / "default.jsonl").exists())

    def test_failed_system_probe_records_error(self):
        self.monitor.write_text("#!/bin/sh\necho 'driver unavailable' >&2\nexit 1\n")
        config = self.configs[0]
        self.invoke(config, expected=1)
        row = json.loads(load_workflow(config, {}).report.read_text())
        self.assertEqual(row["status"], "error")
        self.assertIn("driver unavailable", row["error"])

    def test_workflow_options_validate_before_execution(self):
        config = self.examples / "bad.yaml"
        for value in (
            "action: wrong",
            "action: probe\njobs: []",
            "action: probe\ncpu: 1",
            "prompt: cow\nreport: existing.png",
            "prompt: cow\nisolate_jobs: 1",
            "prompt: cow\ncontinue_on_error: 'false'",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                config.write_text(value)
                load_workflow(config, {})
