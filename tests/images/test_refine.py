import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from palette import refine
from palette.studio.batches import filenames


class FindTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assets = Path(tmp.name) / "assets"
        for name, tags in (("red-dwarf", []), ("edit-1", ["Dwarf"]), ("castle", [])):
            folder = self.assets / name
            folder.mkdir(parents=True)
            files = {"image": filenames(name)["image"], "preview": filenames(name)["preview"]}
            for file in files.values():
                (folder / file).write_bytes(b"x")
            record = dict(version=1, created="2026-01-01T00:00:00+00:00", source=dict(name="a.png", sha256="0" * 64))
            (folder / "asset.json").write_text(json.dumps(record | dict(tags=tags, options={}, files=files)))

    def run_command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        work = self.assets.parent / "refine"
        with (
            patch.object(refine, "ASSETS", self.assets), patch.object(refine, "WORK", work),
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
        ):
            code = refine.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_find_by_name_or_tag(self):
        _, out, _ = self.run_command("find", "the", "dwarf")
        self.assertIn("red-dwarf", out)
        self.assertIn("edit-1", out)
        self.assertNotIn("castle", out)
        _, out, _ = self.run_command("find", "dragon")
        self.assertIn("No name or tag matches", out)
        self.assertIn("castle", out)

    def test_work_files_stay_out_of_the_image_gallery(self):
        self.assertNotIn("output", refine.WORK.parts)

    def test_clear_errors(self):
        code, _, err = self.run_command("open", "castle")
        self.assertEqual(code, 1)
        self.assertIn("no shape file", err)
        code, _, err = self.run_command("sculpt", "castle")
        self.assertEqual(code, 1)
        self.assertIn("is not open", err)

    def test_large_models_can_be_published(self):
        folder = self.assets.parent / "refine" / "castle"
        folder.mkdir(parents=True)
        (folder / "source.png").write_bytes(b"x")
        (folder / "design.png").write_bytes(b"x")
        # Pictures have a limit of 48 MiB. A sculpture with all its triangles is larger.
        with (folder / "design.glb").open("wb") as file:
            file.truncate(49 * 2**20)
        with patch.object(refine, "ASSETS", self.assets), contextlib.redirect_stdout(io.StringIO()):
            refine._add_to_library(folder, "castle", folder / "design.glb", refine.VOXEL, folder / "design.png")
        made = self.assets / "castle-voxel"
        self.assertEqual((made / filenames(made.name)["textured"]).stat().st_size, 49 * 2**20)


if __name__ == "__main__":
    unittest.main()
