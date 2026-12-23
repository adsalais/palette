import importlib.util
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from palette.mesh.albedo import read_paint
from palette.mesh.animate import TO_MODEL, Rig, _from_pose, _weights, animate, posed, shift, turn_about
from palette.mesh.glb import Glb, write_glb
from palette.mesh.surface import extract
from palette.tools import ready


def segment(p, a, b, radius):
    a, b = np.array(a, float), np.array(b, float)
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return radius - np.linalg.norm(p - a - t[:, None] * (b - a), axis=1)


def figure():
    """A plain body in a T-pose, 1.8 tall."""

    def inside(p):
        q = np.abs(p) * [1, 0, 0] + p * [0, 1, 1]
        parts = [
            ((0, -0.1, 0), (0, 0.4, 0), 0.17),
            ((0, 0.5, 0), (0, 0.75, 0), 0.13),
            ((0.1, 0.4, 0), (0.8, 0.4, 0), 0.07),
            ((0.12, -0.1, 0), (0.14, -0.85, 0), 0.08),
        ]
        return np.max([segment(q, *part) for part in parts], axis=0)

    tree = extract(inside, 64)
    return tree.vertices().astype(np.float32), np.concatenate(list(tree.triangles()))


def rig(points):
    r = Rig(points, points, np.full((len(points), 3), 0.5))
    r.biped(
        hips=(0, -0.1), spine=(0, 0.1), chest=(0, 0.25), neck=(0, 0.5), top=(0, 0.85),
        shoulder=(0.2, 0.4), elbow=(0.48, 0.4), wrist=(0.72, 0.4), hand=(0.84, 0.4),
        hip=(0.12, -0.15), knee=(0.13, -0.5), ankle=(0.14, -0.85), toe=(0.14, -0.9, 0.05),
    )
    return r


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs the paint extra")
class RigTests(unittest.TestCase):
    def setUp(self):
        self.points, self.faces = figure()

    def test_biped_is_mirrored_and_arms_come_down_forward(self):
        r = rig(self.points)
        self.assertEqual(len(r.bones), 16)
        np.testing.assert_allclose(r.bones["hand_R"][1] * [-1, 1, 1], r.bones["hand_L"][1], atol=0.03)
        r.arms(down=90, bend=90)
        for side in "LR":
            wrist = r.pose(None)[f"hand_{side}"] @ [*r.bones[f"hand_{side}"][1], 1]
            shoulder = r.bones[f"upper_arm_{side}"][1]
            # The upper arm hangs, the forearm points to the front.
            np.testing.assert_allclose(wrist[:3] - shoulder, [0, -0.28, 0.24], atol=0.03)
        np.testing.assert_allclose(r.pose((0, 0))["hand_L"], np.eye(4), atol=1e-12)

    def test_a_swing_from_the_lowered_arm_goes_to_the_front(self):
        r = rig(self.points)
        shoulder, elbow = r.bones["forearm_L"][1] * 0 + r.bones["upper_arm_L"][1], r.bones["forearm_L"][1]
        moves = {name: np.eye(4)[None] for name in r.bones}
        swing = turn_about(shoulder, "x", -90)
        for name in ("upper_arm_L", "forearm_L", "hand_L"):
            moves[name] = swing[None]
        result = _from_pose(r, moves, r.pose((90, 0)))
        np.testing.assert_allclose((result["forearm_L"][0] @ [*elbow, 1])[:3] - shoulder, [0, 0, 0.28], atol=0.03)
        np.testing.assert_allclose(result["forearm_R"][0], r.pose((90, 0))["forearm_R"], atol=1e-9)

    def test_whole_closes_gaps_and_drops_specks(self):
        x, y = (e.ravel() for e in np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(-0.2, 0.2, 81)))
        points = np.column_stack((x, y, 0 * x))
        r = Rig(points, points, points)
        left, chance = x < 0, np.random.default_rng(0).random(len(x))
        region = r.whole(np.where(left, chance > 0.2, chance > 0.95))
        self.assertGreater(region[x < -0.03].min(), 0.95)
        self.assertLess(region[x > 0.03].max(), 0.05)

    def test_torso_does_not_follow_the_arms(self):
        points = np.array([[0.1, 0.3, 0], [0.6, 0.4, 0]])
        r = rig(figure()[0])
        r.points, r.body, r.held = points, np.array([1.0, 0]), []
        glb, names = Glb(), list(r.bones)
        nodes = [dict(name=name) for name in names]
        bound = (points - [0, points[:, 1].min(), 0]) @ TO_MODEL[:3, :3]
        joints = np.tile([names.index("upper_arm_L"), names.index("chest"), 0, 0], (2, 1)).astype(np.uint16)
        at = dict(
            POSITION=glb.add(bound, "VEC3", limits=True), JOINTS_0=glb.add(joints, "VEC4", 5123),
            WEIGHTS_0=glb.add(np.tile([0.75, 0.25, 0, 0], (2, 1)), "VEC4"),
        )
        glb.doc |= dict(nodes=nodes, meshes=[dict(primitives=[dict(attributes=at)])], skins=[dict(joints=list(range(len(names))))])
        joints, share = _weights(r, glb, points)
        self.assertEqual(names[joints[0, 0]], "chest")
        self.assertAlmostEqual(share[0, 0], 1, places=5)
        self.assertEqual(names[joints[1, 0]], "upper_arm_L")
        self.assertAlmostEqual(share[1, 0], 0.75, places=5)

    def test_clear_errors(self):
        r = rig(self.points)
        with self.assertRaisesRegex(ValueError, "No surface"):
            r.center(0.9, -0.9)
        with self.assertRaisesRegex(ValueError, "taken"):
            r.bone("head", None, (0, 0), (0, 0.1))
        with self.assertRaisesRegex(ValueError, "No bone"):
            r.attach(np.ones(len(self.points)), "tail")
        r.clip("a", "idle_breathe()")
        with self.assertRaisesRegex(ValueError, "two clips"):
            r.clip("a", "idle_breathe()")

    @unittest.skipUnless(ready("bonedry"), "BoneDry is not built")
    def test_the_painted_model_moves_and_keeps_its_maps(self):
        stream = BytesIO()
        Image.new("RGB", (8, 8), (200, 100, 50)).save(stream, "PNG")
        points, faces, png = self.points, self.faces, stream.getvalue()
        flat = np.zeros((len(points), 4), np.float32)
        r = rig(points)
        r.attach(r.between("y", 0.6, 1), "head")
        r.arms(down=80, bend=0)
        r.clip("idle", "idle_breathe(amp=1.0)", duration=1)
        r.clip("walk", "walk_cycle(speed=0.8, stride=0.6)")
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "a.glb", Path(tmp) / "b.glb"
            write_glb(source, points, flat[:, :3], flat, flat[:, :2], faces, None, png, png, png)
            animate(r, source, out, Path(tmp))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["a.glb", "b.glb"])
            np.testing.assert_allclose(read_paint(out)[0], points[faces], atol=1e-6)
            before, glb = Glb.read(source), Glb.read(out)
        self.assertEqual(glb.doc["materials"], before.doc["materials"])
        self.assertEqual([a["name"] for a in glb.doc["animations"]], ["idle", "walk"])
        attributes = glb.doc["meshes"][0]["primitives"][0]["attributes"]
        np.testing.assert_allclose(glb.array(attributes["WEIGHTS_0"]).sum(1), 1, atol=1e-5)
        still = points - [0, points[:, 1].min(), 0]
        idle = posed(glb, "idle", 0)
        body = np.abs(points[:, 0]) < 0.05
        self.assertLess(np.linalg.norm(idle - still, axis=1)[body].max(), 0.05)
        # The hands were at 1.3 and hang below the waist now.
        self.assertLess(idle[np.abs(points[:, 0]) > 0.8, 1].max(), 0.85)
        steps = np.stack([posed(glb, "walk", t) for t in (0, 0.25, 0.5, 0.75)])
        feet = points[:, 1] < -0.8
        self.assertGreater(np.ptp(steps[:, feet, 2], axis=0).max(), 0.2)
        self.assertGreater(steps[..., 1].min(), -0.05)
        with self.assertRaisesRegex(ValueError, "idle, walk"):
            posed(glb, "fly", 0)

    def test_shift(self):
        np.testing.assert_array_equal(shift([1, 2, 3]) @ [0, 0, 0, 1], [1, 2, 3, 1])


if __name__ == "__main__":
    unittest.main()
