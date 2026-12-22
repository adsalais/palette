import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from maquette.images.cli import main
from maquette.images.models import MODELS
from maquette.images.runner import gpu_usage


# Exercise the subprocess protocol with small solid-color test fixtures.
CLI = """
import sys
from pathlib import Path
from PIL import Image
def option(name):
    return sys.argv[sys.argv.index(name) + 1]
if option("--prompt") == "fail":
    sys.exit(9)
if option("--prompt") == "extend both horns":
    assert "--ref-image" in sys.argv
for flag in ("--llm", "--diffusion-model", "--vae"):
    assert Path(option(flag)).is_file()
if "--ref-image" in sys.argv:
    with Image.open(option("--ref-image")) as img:
        assert img.mode == "RGB"
        assert img.getpixel((0,0)) == (255,255,255)
if option("--prompt") == "missing":
    sys.exit(0)
count = int(option("--batch-count"))
out = Path(option("--output"))
size = (int(option("--width")), int(option("--height")))
if option("--prompt") == "wrong size":
    size = (64, 64)
for i in range(count):
    path = out if count == 1 else out.with_name("candidate_%d.png" % i)
    Image.new("RGB", size, (0, 0, 255 - i)).save(path)
"""


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / "fake sd-cli"
        self.binary.write_text(f"#!{sys.executable}\n" + CLI)
        self.binary.chmod(0o700)
        self.weights = self.root / "weights"
        for component in MODELS["klein-q4"].files:
            path = self.weights / component.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        self.out = self.root / "results"
        self.dest = self.out / "klein-q4/32"

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(
                [
                    "run",
                    "--sd-cli",
                    str(self.binary),
                    "--weights",
                    str(self.weights),
                    "--output",
                    str(self.out),
                    "--size",
                    "32",
                    *args,
                ]
            )

    def test_dry_run_no_files(self):
        self.assertEqual(self.invoke("-p", "edit", "--dry-run", "--reference", "missing.png"), 0)
        self.assertFalse(self.out.exists())

    def test_direct_edit_reuses_model_and_size_only(self):
        reference = self.root / "source.png"
        Image.new("RGB", (32, 32), "white").save(reference)
        saved = {"model": "klein-q5", "size": 32, "prompt": "original", "profile": "auto", "seed": 34}
        reference.with_suffix(".json").write_text(json.dumps(saved))
        (self.weights / MODELS["klein-q5"].diffusion.filename).write_bytes(b"test")
        args = [
            "edit",
            str(reference),
            "-p",
            "extend both horns",
            "--output",
            str(self.out),
            "--weights",
            str(self.weights),
            "--sd-cli",
            str(self.binary),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args + ["--model", "klein-q4"]), 0)
        for model in MODELS:
            record = json.loads((self.out / model / "32/edit-s42.json").read_text())
            self.assertEqual(record["prompt"], "extend both horns")
            self.assertEqual(record["reference"], str(reference))
            self.assertEqual(record["profile"], "low")

    def test_edit_comparison_uses_one_original(self):
        reference = self.root / "chosen.png"
        Image.new("RGB", (32, 32), "white").save(reference)
        config = Path(__file__).resolve().parents[2] / "tests/images/examples/compare-edits.yaml"
        (self.weights / MODELS["klein-q5"].diffusion.filename).write_bytes(b"test")
        args = [
            "edit",
            str(reference),
            "--config",
            str(config),
            "--output",
            str(self.out),
            "--weights",
            str(self.weights),
            "--sd-cli",
            str(self.binary),
            "--size",
            "32",
            "--no-measure",
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        for model in MODELS:
            record = json.loads((self.out / model / "32/longer-horns-s93.json").read_text())
            self.assertEqual(record["reference"], str(reference))
        with Image.open(self.out / "review.png") as preview:
            self.assertEqual(preview.size, (3 * 340, 386))

    def test_batch_and_provenance(self):
        self.assertEqual(self.invoke("-p", "a cow", "--count", "2"), 0)
        self.assertEqual(len(list(self.dest.glob("*.png"))), 2)
        info = json.loads((self.dest / "image-s42-02.json").read_text())
        self.assertEqual(info["prompt"], "a cow")
        self.assertEqual(info["batch_index"], 1)
        self.assertEqual(info["steps"], 4)
        self.assertGreater(info["seconds_for_batch"], 0)
        with Image.open(self.out / "review.png") as preview:
            preview.verify()
        with Image.open(self.dest / "image-s42-02.png") as second:
            self.assertEqual(second.getpixel((0, 0)), (0, 0, 254))

    def test_rerun_retains_original(self):
        self.assertEqual(self.invoke("-p", "one"), 0)
        self.assertEqual(self.invoke("-p", "two"), 0)
        self.assertEqual(json.loads((self.dest / "image-s42.json").read_text())["prompt"], "one")
        self.assertEqual(json.loads((self.dest / "image-s42-v2.json").read_text())["prompt"], "two")

    def test_local_edit_preserves_black_mask_and_source(self):
        source, mask = self.root / "a cow.png", self.root / "mask.png"
        original = Image.new("RGBA", (32, 32), (200, 30, 50, 255))
        original.putpixel((0, 0), (12, 14, 16, 0))
        original.save(source)
        before = source.read_bytes()
        selection = Image.new("L", (32, 32), 0)
        selection.putpixel((10, 4), 255)
        selection.putpixel((10, 5), 128)
        selection.save(mask)
        self.assertEqual(
            self.invoke("-p", "longer horns", "--reference", str(source), "--mask", str(mask)), 0
        )
        self.assertEqual(before, source.read_bytes())
        self.assertTrue((self.out / "review.png").is_file())
        with Image.open(self.dest / "image-s42.png") as edited:
            self.assertEqual(edited.getpixel((0, 0)), (12, 14, 16, 0))
            self.assertEqual(edited.getpixel((31, 31)), (200, 30, 50, 255))
            self.assertEqual(edited.getpixel((10, 4)), (0, 0, 255, 255))
            self.assertEqual(edited.getpixel((10, 5)), (100, 15, 153, 255))

    def test_mask_mismatch(self):
        image = self.root / "ref.png"
        Image.new("RGB", (20, 32), "white").save(image)
        self.assertEqual(self.invoke("-p", "edit", "--reference", str(image), "--mask", str(image)), 1)
        self.assertFalse(self.out.exists())

    def test_nonzero_and_invalid_outputs(self):
        for prompt in ("fail", "missing", "wrong size"):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.invoke("-p", prompt), 1)
                self.assertFalse(list(self.dest.glob("*.png")))

    def test_continue_after_error(self):
        config = self.root / "jobs.yaml"
        config.write_text("jobs:\n  - prompt: fail\n  - prompt: good\n")
        self.assertEqual(self.invoke("--config", str(config)), 1)
        self.assertFalse(list(self.dest.glob("*.png")))
        self.assertEqual(self.invoke("--config", str(config), "--keep-going"), 1)
        self.assertTrue((self.dest / "image-s42.png").exists())

    def test_measurement(self):
        def sample(*args, **kwargs):
            kwargs["stdout"].write(b"1500\n2500\ninvalid\n2200\n")
            return monitor

        with patch("maquette.images.runner.subprocess.Popen") as popen, contextlib.redirect_stdout(io.StringIO()):
            monitor = popen.return_value
            popen.side_effect = sample
            with gpu_usage(True) as result:
                pass
            self.assertEqual(result["gpu0_peak_mib"], 2500)
            monitor.terminate.assert_called_once()

    def test_reference_scaling_and_original_option(self):
        from maquette.images.workflow import Job
        from maquette.images.runner import run_job

        src = self.root / "large.png"
        Image.new("RGB", (1024, 512), "white").save(src)
        sizes = []

        def execute(args):
            with Image.open(args[args.index("--ref-image") + 1]) as image:
                sizes.append(image.size)
            Image.new("RGB", (32, 32)).save(args[args.index("--output") + 1])

        for edge in (None, 64, 0):
            job = Job(prompt="edit", reference=src, size=32, reference_size=edge, output=self.out)
            with contextlib.redirect_stdout(io.StringIO()):
                run_job(job, str(self.binary), self.weights, execute=execute)
        self.assertEqual(sizes, [(32, 16), (64, 32), (1024, 512)])

    def test_parallel_publication_and_rollback(self):
        import os
        from concurrent.futures import ThreadPoolExecutor
        from maquette.images.images import publish, staged

        def write(i):
            with staged(self.root) as tmp:
                tmp.write_bytes(str(i).encode())
                return publish(tmp, "same", {"value": i})

        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(write, range(16)))
        self.assertEqual(len(set(paths)), 16)
        for path in paths:
            self.assertEqual(
                int(path.read_text()), json.loads(path.with_suffix(".json").read_text())["value"]
            )
        link = os.link

        def fail_json(src, dest):
            if dest.suffix == ".json":
                raise OSError("interrupted")
            return link(src, dest)

        with patch("maquette.images.images.os.link", side_effect=fail_json), self.assertRaises(OSError):
            write(17)
        self.assertEqual(len(list(self.root.glob("*.png"))), 16)

    def test_invalid_sidecar_dimensions_ignored(self):
        from maquette.images.cli import edit_defaults

        src = self.root / "src.png"
        Image.new("RGB", (32, 32)).save(src)
        src.with_suffix(".json").write_text(json.dumps({"model": "klein-q5", "size": 512}))
        self.assertNotIn("size", edit_defaults(str(src)))
