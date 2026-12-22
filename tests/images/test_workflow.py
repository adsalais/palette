import contextlib
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from maquette.images.backend import command
from maquette.images.cli import main
from maquette.images.models import File, MODELS
from maquette.images.workflow import Job, load_jobs


EXAMPLES = Path(__file__).resolve().parents[2] / "tests/images/examples"


def arguments(**options):
    job = Job(prompt="hello cow", **options)
    return command(job, "sd-cli", Path("weights"), Path("test.png"), job.reference)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("MAQUETTE_DEVICE", None)  # Assertions expect the default cuda0.

    def test_instruction_editing_required(self):
        self.assertEqual(set(MODELS), {"klein-q4", "klein-q5"})
        with self.assertRaisesRegex(ValueError, "instruction editing"):
            replace(MODELS["klein-q4"], editing=False)
        for key in MODELS:
            args = arguments(model=key, reference=Path("cow.png"))
            self.assertEqual(args[args.index("--ref-image") + 1], "cow.png")

    def test_examples(self):
        for config in EXAMPLES.glob("*.yaml"):
            with self.subTest(config=config), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["run", "--dry-run", "--config", str(config)]), 0)
        self.assertEqual([job.model for job in load_jobs(EXAMPLES / "compare.yaml", {})], list(MODELS))

    def test_defaults_and_overrides(self):
        jobs = load_jobs(EXAMPLES / "compare.yaml", {"size": 768, "count": 2, "tile_vae": False})
        self.assertEqual([job.size for job in jobs], [768] * 2)
        self.assertTrue(all(job.count == 2 and not job.tile_vae for job in jobs))
        self.assertEqual(jobs[0].output, EXAMPLES.parent / "output" / "compare")

    def test_paths(self):
        config = EXAMPLES / "edit-horns.yaml"
        (job,) = load_jobs(config, {})
        self.assertEqual(job.reference, EXAMPLES.parent / "inputs/cow.png")
        (job,) = load_jobs(config, {"reference": "mine.png", "mask": "mask.png"})
        self.assertEqual(job.reference, Path.cwd() / "mine.png")
        self.assertEqual(job.mask, Path.cwd() / "mask.png")

    def test_bad_values(self):
        for overrides in (
            {"count": 0},
            {"size": 510},
            {"seed": -2},
            {"threads": False},
            {"name": "../x"},
            {"prompt": "  "},
            {"profile": "gpu?"},
            {"cfg": float("nan")},
            {"measure": "yes"},
            {"steps": 0},
            {"tile_vae": 1},
            {"mask": "mask.png"},
            {"foo": "bar"},
            {"model": "unknown", "reference": "input.png"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                load_jobs(None, {"prompt": "cow"} | overrides)

    def test_validate_entire_plan_before_run(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp, "invalid.yaml")
            config.write_text("prompt: cow\njobs:\n  - model: klein-q5\n  - steps: -19")
            with patch("maquette.images.cli.runner.run") as run, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["run", "--config", str(config), "--dry-run"]), 1)
                run.assert_not_called()

    def test_fetch_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            f = File("org/model", "test.gguf", 1, hashlib.sha256(b"test").hexdigest())
            (root / f.filename).write_bytes(b"test")
            with contextlib.redirect_stdout(io.StringIO()):
                f.fetch(root)
            (root / f.filename).write_bytes(b"incorrect")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                f.fetch(root)

    def test_fetch_reuses_components(self):
        with patch.object(File, "fetch") as fetch, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["fetch", "--config", str(EXAMPLES / "compare.yaml")]), 0)
            self.assertEqual(fetch.call_count, 4)
            fetch.reset_mock()
            self.assertEqual(main(["fetch", "--all", "--dry-run"]), 0)
            fetch.assert_not_called()

    def test_only_publish_verified_download(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            file = File("org/model", "split_files/vae/test", 1, hashlib.sha256(b"good").hexdigest())
            temporary = root / "incoming"
            with patch("huggingface_hub.hf_hub_download", return_value=str(temporary)) as download:
                temporary.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    file.fetch(root)
                self.assertFalse((root / file.filename).exists())
                temporary.write_bytes(b"good")
                file.fetch(root)
                self.assertEqual((root / file.filename).read_bytes(), b"good")
                file.fetch(root)
                self.assertEqual(download.call_count, 2)

    def test_correct_components(self):
        for name, precision, steps, cfg, vae in [
            ("klein-q4", "Q4_K_M", "4", "1.0", "flux2-vae"),
            ("klein-q5", "Q5_K_M", "4", "1.0", "flux2-vae"),
        ]:
            with self.subTest(name=name):
                args = arguments(model=name)
                self.assertIn(precision, args[args.index("--diffusion-model") + 1])
                self.assertTrue(args[args.index("--llm") + 1].endswith("Q4_K_M.gguf"))
                self.assertEqual(Path(args[args.index("--vae") + 1]).stem, vae)
                self.assertEqual(args[args.index("--cfg-scale") + 1], cfg)
                self.assertEqual(args[args.index("--steps") + 1], steps)

    def test_profiles(self):
        self.assertIn("diffusion=cuda0,te=cpu,vae=cuda0", arguments())
        self.assertIn("diffusion=cuda0,te=cpu,vae=cpu", arguments(profile="low"))
        self.assertNotIn("--backend", arguments(profile="auto"))
        staged = arguments(profile="staged")
        self.assertIn("te=cpu,vae=cpu", staged)
        self.assertNotIn("--mmap", staged)
        cpu = arguments(profile="cpu", tile_vae=False)
        self.assertNotIn("--max-vram", cpu)
        self.assertNotIn("--vae-tiling", cpu)
        self.assertEqual(cpu[cpu.index("--backend") + 1], "cpu")

    def test_device(self):
        with patch.dict(os.environ, MAQUETTE_DEVICE="Vulkan1"):
            self.assertIn("diffusion=vulkan1,te=cpu,vae=vulkan1", arguments())
            self.assertIn("diffusion=vulkan1,te=cpu,vae=cpu", arguments(profile="low"))
            staged = arguments(profile="staged")
            self.assertEqual(staged[staged.index("--backend") + 1], "vulkan1")
            cpu = arguments(profile="cpu")
            self.assertEqual(cpu[cpu.index("--backend") + 1], "cpu")
        for bad in ("cuda", "cuda0,vae=cpu", "../x0"):
            with self.subTest(bad=bad), patch.dict(os.environ, MAQUETTE_DEVICE=bad):
                with self.assertRaisesRegex(ValueError, "MAQUETTE_DEVICE"):
                    arguments()

    def test_duplicate_keys_and_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "duplicate.yaml"
            config.write_text("prompt: cow\njobs:\n  - size: 512\n    size: 640\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_jobs(config, {})
        for key in ("count", "size", "steps", "threads", "reference_size"):
            with self.assertRaises(ValueError):
                Job(prompt="hello", **{key: 10**9})
        args = arguments(ram_gib=6, vram_gib=0)
        self.assertEqual(args[args.index("--max-ram") + 1], "6")
        self.assertEqual(args[args.index("--max-vram") + 1], "0")

    def test_low_ram_preset_and_overrides(self):
        self.assertNotIn("--max-ram", arguments(low_ram=False))
        for manual, cap in [(0, 4), (2.5, 2.5), (9, 4)]:
            args = arguments(low_ram=True, ram_gib=manual)
            self.assertEqual(args[args.index("--max-ram") + 1], str(cap))
        with self.assertRaises(ValueError):
            arguments(low_ram=1)
        for option, enabled in [("--low-ram", True), ("--no-low-ram", False)]:
            with patch("maquette.images.cli.runner.run", return_value=0) as run:
                self.assertEqual(
                    main(["run", "--config", str(EXAMPLES / "gpu-10-studio.yaml"), "--dry-run", option]), 0
                )
                self.assertTrue(all(job.low_ram is enabled for job in run.call_args.args[0]))
