"""Installer order and early checks, without downloading or compiling anything."""

import contextlib
import io
import unittest
from unittest.mock import patch

from palette import setup


class SetupTests(unittest.TestCase):
    def run_setup(self, *argv, tools=(), loads=False):
        output = io.StringIO()
        with (
            patch.object(setup.shutil, "which", lambda name: name if name in tools else None),
            patch.object(setup, "find_library", lambda name: "libvulkan.so.1"),
            patch.object(setup, "rasterizer_loads", lambda: loads),
            patch.object(setup, "engine", side_effect=OSError("stop")) as engine,
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            return setup.main(list(argv)), output.getvalue(), engine

    def test_missing_compiler_stops_before_downloads(self):
        code, output, engine = self.run_setup(tools=("nvidia-smi", "g++"))
        self.assertEqual(code, 1)
        self.assertIn("nvidia-cuda-toolkit", output)
        engine.assert_not_called()

    def test_compiler_is_optional_without_textures_or_when_built(self):
        for argv, loads in ((["--no-texture", "--dry-run"], False), (["--dry-run"], True)):
            code, output, _ = self.run_setup(*argv, tools=("nvidia-smi", "cargo"), loads=loads)
            self.assertEqual((code, "Missing" in output), (0, False))
            self.assertEqual("rasterizer" in output, loads)

    def test_rust_is_only_needed_for_the_refine_tools(self):
        with patch.object(setup, "refine_tools_ready", lambda: False):
            _, output, _ = self.run_setup("--dry-run", tools=("nvidia-smi",), loads=True)
            self.assertIn("rustup.rs", output)
            _, output, _ = self.run_setup("--dry-run", "--no-refine", tools=("nvidia-smi",), loads=True)
            self.assertNotIn("Missing", output)
            self.assertNotIn("BoneDry", output)

    def test_a_module_that_does_not_load_is_rebuilt(self):
        with (
            patch.object(setup, "rasterizer_loads", side_effect=[False, True]),
            patch("palette.mesh.models.setup") as sources,
            patch.object(setup.subprocess, "run") as build,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            setup.rasterizer()
        sources.assert_called_once_with(["Hunyuan3D-2"])
        self.assertTrue(str(build.call_args.args[0][0]).endswith("build-rasterizer.sh"))


if __name__ == "__main__":
    unittest.main()
