import importlib.util
import json
import struct
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from palette.mesh.albedo import _read_paint
from palette.mesh.clean import clean
from palette.mesh.finish import fill_unpainted
from palette.mesh.paint import export_painted, plain_reference
from palette.mesh.surface import extract


def sphere(points):
    return 0.7 - np.linalg.norm(points, axis=1)


def cleaned(tree):
    return clean(tree.vertices(), np.concatenate(list(tree.triangles())))


def patch_mesh(steps=5):
    """A coarse sheet on the +Z side of the sphere, mapped to most of the picture."""
    grid = np.linspace(-0.35, 0.35, steps)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    points = np.column_stack((x, y, np.sqrt(0.49 - x**2 - y**2)))
    i = (np.arange(steps - 1)[:, None] * steps + np.arange(steps - 1)).ravel()
    faces = np.concatenate(
        (np.column_stack((i, i + 1, i + steps + 1)), np.column_stack((i, i + steps + 1, i + steps)))
    )
    return points, faces, np.column_stack((x, y)) / 0.8 + 0.5


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class FinishTests(unittest.TestCase):
    def test_painted_glb_keeps_the_picture_and_the_octree_shading(self):
        points, faces, uv = patch_mesh()
        picture = np.zeros((8, 8, 3), np.uint8)
        picture[:4] = [200, 10, 20]  # the top, where the trimesh V coordinate is close to 1
        mesh = SimpleNamespace(
            vertices=points,
            faces=faces,
            visual=SimpleNamespace(uv=uv, material=SimpleNamespace(image=Image.fromarray(picture))),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.glb"
            export_painted(path, cleaned(extract(sphere, 64)), mesh)
            raw = path.read_bytes()
        triangles, coords, pixels = _read_paint(raw)
        np.testing.assert_allclose(triangles, points[faces], atol=1e-6)
        np.testing.assert_allclose(coords[..., 1], 1 - uv[faces][..., 1], atol=1e-6)
        np.testing.assert_array_equal(pixels, picture)

        size = struct.unpack_from("<I", raw, 12)[0]
        doc, binary = json.loads(raw[20 : 20 + size]), raw[28 + size :]

        def view(index):
            info = doc["bufferViews"][index]
            return binary[info["byteOffset"] : info["byteOffset"] + info["byteLength"]]

        def attribute(name, width):
            accessor = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"][name]]
            return np.frombuffer(view(accessor["bufferView"]), "<f4").reshape(-1, width)

        normals, tangents = attribute("NORMAL", 3), attribute("TANGENT", 4)
        self.assertGreater((normals * points / 0.7).sum(1).min(), 0.99)
        # Decode the map in the middle of each triangle: it must give the sphere's own normals.
        baked = np.asarray(Image.open(BytesIO(view(doc["images"][0]["bufferView"]))), float)
        middle = coords.mean(1) * len(baked)
        local = baked[middle[:, 1].astype(int), middle[:, 0].astype(int)] / 127.5 - 1
        n = normals[faces].mean(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        t = tangents[faces][..., :3].mean(1)
        t -= n * (t * n).sum(1, keepdims=True)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        world = local[:, :1] * t + local[:, 1:2] * np.cross(n, t) + local[:, 2:] * n
        center = points[faces].mean(1)
        center /= np.linalg.norm(center, axis=1, keepdims=True)
        self.assertGreater((world * center).sum(1).min(), 0.99)

    def test_unpainted_surface_takes_the_color_around_it(self):
        points, faces, uv = patch_mesh(9)
        # A second piece that no view reached, mapped to the empty right-hand strip.
        lone = np.array([[2.0, 0, 0], [3, 0, 0], [2, 1, 0]])
        points = np.concatenate((points, lone))
        faces = np.concatenate((faces, [[81, 82, 83]]))
        uv = np.concatenate((uv, [[0.96, 0.1], [0.99, 0.1], [0.96, 0.4]]))
        size = 128
        image = np.zeros((size, size, 3), np.float32)
        painted = np.zeros((size, size), bool)
        inner = slice(int(0.07 * size), int(0.93 * size))
        image[inner, inner] = [0.2, 0.4, 0.8]
        painted[inner, inner] = True
        hole = slice(size // 2 - 20, size // 2 + 20)
        image[hole, hole] = 0
        painted[hole, hole] = False
        result = fill_unpainted(image, painted, points, faces, uv)
        self.assertEqual(result.shape, image.shape)
        # The hole, the lone piece and the margins all get the only color there is.
        np.testing.assert_allclose(result, np.broadcast_to([0.2, 0.4, 0.8], result.shape), atol=1e-3)


class ReferenceTests(unittest.TestCase):
    def test_reference_is_centered_on_white_with_its_own_colors(self):
        image = Image.new("RGBA", (64, 40), (0, 255, 0, 0))
        image.paste((10, 120, 200, 255), (4, 2, 24, 12))
        result = plain_reference(image)
        self.assertEqual((result.mode, result.size), ("RGB", (28, 28)))
        pixels = np.asarray(result)
        self.assertTrue((pixels[9:19, 4:24] == [10, 120, 200]).all())
        self.assertTrue((pixels[:9] == 255).all() and (pixels[:, :4] == 255).all())
        with self.assertRaisesRegex(ValueError, "transparent"):
            plain_reference(Image.new("RGBA", (8, 8)))


if __name__ == "__main__":
    unittest.main()
