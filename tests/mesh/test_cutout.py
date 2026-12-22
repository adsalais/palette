import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from maquette.mesh import cutout, extract, normalmap, pipeline, cli


class CutoutTests(unittest.TestCase):
    def test_opaque_transparent_failed_and_cached(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8, 8), "white").save(root / "opaque.png")
            alpha = Image.new("RGBA", (8, 8), "red")
            alpha.paste((0, 0, 0, 0), (0, 0, 4, 8))
            alpha.save(root / "clear.png")
            (root / "broken.png").write_bytes(b"no")
            args = SimpleNamespace(inputs=[root])
            mask = Image.new("L", (8, 8))
            mask.paste(255, (2, 2, 6, 6))
            with patch.object(cutout, "load_matte", return_value=lambda rgb: mask) as load:
                cutout.cut_out(args, root / "cut")
                cutout.cut_out(args, root / "cut")
                load.assert_called_once()
            self.assertEqual(sorted(p.name for p in (root / "cut").iterdir()), ["clear.png", "opaque.png"])
            with Image.open(root / "cut/opaque.png") as image:
                self.assertEqual(image.getbbox(), (2, 2, 6, 6))
            with Image.open(root / "cut/clear.png") as image:
                self.assertEqual(image.convert("RGBA").tobytes(), alpha.tobytes())

    def test_normal_map_grows_for_dense_meshes(self):
        with TemporaryDirectory() as tmp:
            tree = extract(lambda p: 0.7 - np.linalg.norm(p, axis=1), 64)
            path = Path(tmp) / "ball.svo.npz"
            tree.save(path, {"model": "demo"})
            args = cli.parse(["lod", str(path), "-r", "32", "--normal-map", "64", "--output", tmp + "/lod"])
            pipeline.execute(args)
            with Image.open(Path(tmp) / "lod/demo/32/ball.normal.png") as image:
                self.assertGreater(image.width, 64)
            self.assertTrue(issubclass(normalmap.AtlasFull, ValueError))


if __name__ == "__main__":
    unittest.main()
