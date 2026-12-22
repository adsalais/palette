import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from maquette.mesh import Surface, cli, pipeline
from maquette.mesh.models import vendor_directory


class PackageTests(unittest.TestCase):
    def test_module_copies_examples_without_overwriting(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "workflows"
            command = [sys.executable, "-m", "maquette.mesh", "examples", "--output", str(dest)]
            subprocess.run(command, capture_output=True, text=True, check=True)
            source = Path(__file__).resolve().parents[2] / "tests/mesh/examples"
            for path in [*source.glob("*.yaml"), source / "vase.png"]:
                self.assertEqual((dest / path.name).read_bytes(), path.read_bytes())
            jobs, dry = cli.jobs(["--config", str(dest / "demo.yaml"), "--dry-run"])
            self.assertTrue(dry)
            self.assertEqual(jobs[0].output, Path(tmp).resolve() / "assets")

            edited = dest / "demo.yaml"
            edited.write_text("custom workflow")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(edited.read_text(), "custom workflow")

    def test_worker_can_import_pipeline_and_save_readable_tree(self):
        with TemporaryDirectory() as tmp:
            args = cli.parse(["demo", "-r", "32", "--preview", "0", "--output", tmp])
            pipeline.isolated(pipeline.execute, args)
            tree = Surface.load(Path(tmp) / "demo/32/vase.svo.npz")
            self.assertTrue(tree.contains([0, -0.75, 0]))
            self.assertFalse(tree.contains([0, 0, 0]))

    def test_vendor_directory_override(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"MAQUETTE_VENDOR_DIR": tmp}):
            self.assertEqual(vendor_directory(), Path(tmp).resolve())
