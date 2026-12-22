"""3D batches through the studio API, with a stand-in for the mesh pipeline."""

import json
import os
import shutil
from pathlib import Path
import sys
import textwrap
import time
import unittest
from unittest.mock import patch

from PIL import Image

from palette.mesh import cli
from palette.studio import batches
import test_web
from test_web import exchange

PIPELINE = textwrap.dedent("""
    import json, pathlib, sys, time
    folder, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
    options = json.loads((folder / "batch.json").read_text())["options"]
    def row(**data):
        with (folder / "report.jsonl").open("a") as f: f.write(json.dumps(dict(status="ok") | data) + chr(10))
    base = folder / options["model"] / "512"
    base.mkdir(parents=True, exist_ok=True)
    (folder / "cutouts").mkdir(exist_ok=True)
    images = sorted((folder / "images").iterdir())
    for i in images: row(stage="encode", item=str(i))
    if mode == "wait":
        (folder / "pid").write_text(str(__import__("os").getpid())); time.sleep(30)
    for n, i in enumerate(images):
        (folder / "cutouts" / f"{i.stem}.png").write_bytes(b"cutout")
        if mode == "partial" and n:
            row(stage="decode", item=str(i), resolution=512, status="error", error="ValueError: bad shape")
            continue
        (base / f"{i.stem}.fp4.svo.npz").write_bytes(b"octree")
        row(stage="decode", item=str(i), resolution=512)
        if options["texture"]:
            (base / f"{i.stem}.fp4.paint-1024.glb").write_bytes(b"glb")
            (base / f"{i.stem}.fp4.png").write_bytes(b"colored")
            row(stage="paint", item=str(i))
    if mode == "stall":
        (folder / "pid").write_text("ready"); time.sleep(30)
    if mode == "partial": sys.exit("palette mesh: Decoding failed")
""")


class BatchTests(unittest.TestCase):
    def setUp(self):
        test_web.StudioTests.setUp(self)
        self.mode = "ok"
        self.script = self.root / "pipeline.py"
        self.script.write_text(PIPELINE)
        self.enterContext(
            patch.object(
                batches, "command", lambda f, o: [sys.executable, str(self.script), str(f), self.mode]
            )
        )
        ready = {"shape": None, "texture": None}
        self.enterContext(patch("palette.studio.app.readiness", lambda: ready))
        self.ready = ready

    def library(self, *names):
        for name in names:
            Image.new("RGB", (8, 8), "red" if name < "b" else "green").save(self.app.inputs / name)
        items = exchange(self.app, "/api/gallery?group=input")[1]["items"]
        return [i["id"] for i in sorted(items, key=lambda i: i["name"])]

    def options(self, **change):
        settings = self.app.settings | {"mesh": self.app.settings["mesh"] | change}
        return exchange(self.app, "/api/settings", settings)[0]

    def build(self, **data):
        return exchange(self.app, "/api/assets", data)

    def wait(self):
        return test_web.StudioTests.wait(self)

    def builds(self):
        return exchange(self.app, "/api/assets")[1]["builds"]

    def assets(self):
        return exchange(self.app, "/api/assets")[1]["assets"]

    def work(self):
        return list(self.app.batches.work.iterdir())

    def ready_file(self, key):
        pid = self.app.batches.work / key / "pid"
        deadline = time.monotonic() + 5
        while not (pid.exists() and pid.read_text()) and time.monotonic() < deadline:
            time.sleep(0.02)
        return pid.read_text()

    def test_one_folder_per_image_and_no_leftovers(self):
        code, status = self.build(ids=self.library("a.png", "b.png"))
        self.assertEqual(code, 202, status)
        result = self.wait()
        self.assertEqual((result["state"], result["completed"], result["fraction"]), ("done", 2, 1.0))
        self.assertEqual(sorted(a["id"] for a in self.assets()), ["a", "b"])
        self.assertEqual((self.builds(), self.work()), ([], []))
        self.assertEqual(
            sorted(p.name for p in (self.app.assets / "a").iterdir()),
            ["a-preview.png", "a.glb", "a.png", "a.svo.npz", "asset.json"],
        )
        (asset,) = [a for a in self.assets() if a["id"] == "a"]
        for kind, expected in (("octree", b"octree"), ("image", b"cutout"), ("preview", b"colored")):
            self.assertEqual(exchange(self.app, f"/asset/a/{asset[kind]['path']}"), (200, expected))
        self.assertEqual(exchange(self.app, "/api/gallery")[1]["asset_count"], 2)

    def test_assets_inherit_and_edit_tags(self):
        (picture,) = self.library("a.png")
        self.mode = "wait"
        status = self.build(ids=[picture])[1]
        key = self.builds()[0]["id"]
        self.ready_file(key)
        # Tagged while the build is running.
        self.assertEqual(exchange(self.app, "/api/tags", {"id": picture, "tags": ["dwarf"]})[0], 200)
        exchange(self.app, "/api/cancel", {"id": status["id"]})
        self.wait()
        self.mode = "ok"
        self.build(batch=key)
        self.wait()
        self.assertEqual(self.assets()[0]["tags"], ["dwarf"])
        gallery = exchange(self.app, "/api/gallery?tag=dwarf")[1]
        self.assertEqual((gallery["asset_count"], gallery["tags"]), (1, [{"name": "dwarf", "count": 2}]))
        reply = exchange(self.app, "/api/assets/tags", {"id": "a", "tags": ["Hero ", "dwarf"]})
        self.assertEqual(reply, (200, {"tags": ["dwarf", "hero"]}))
        self.assertEqual(self.assets()[0]["tags"], ["dwarf", "hero"])
        self.assertEqual(self.app.picture(picture) and exchange(self.app, f"/api/picture/{picture}")[1]["tags"], ["dwarf"])
        self.assertEqual(exchange(self.app, "/api/assets/tags", {"id": "../a", "tags": []})[0], 400)
        self.assertEqual(exchange(self.app, "/api/gallery?tag=other")[1]["asset_count"], 0)

    def test_rebuild_replaces_only_the_same_image(self):
        trashed = []
        self.enterContext(
            patch.object(batches, "trash", lambda paths: [trashed.append(p.name) or shutil.rmtree(p) for p in paths])
        )
        self.build(ids=self.library("a.png"))
        self.wait()
        self.build(ids=self.library("a.png"))
        self.wait()
        self.assertEqual((trashed, [a["id"] for a in self.assets()]), (["a"], ["a"]))
        Image.new("RGB", (9, 9), "blue").save(self.app.inputs / "a.png")
        items = exchange(self.app, "/api/gallery?group=input")[1]["items"]
        self.build(ids=[items[0]["id"]])
        self.wait()
        self.assertEqual((trashed, sorted(a["id"] for a in self.assets())), (["a"], ["a", "a-2"]))
        self.assertEqual(exchange(self.app, "/api/assets/delete", {"id": "a-2"})[0], 200)
        self.assertEqual([a["id"] for a in self.assets()], ["a"])

    def test_rebuild_finds_a_renamed_copy_and_keeps_tags(self):
        (first,) = self.library("a.png")
        self.build(ids=[first])
        self.wait()
        self.app.batches.tag("a", ["final"])
        shutil.copyfile(self.app.inputs / "a.png", self.app.inputs / "copy.png")
        copy = self.library()[1]
        # Without a desktop trash the old asset is set aside, never lost.
        with patch.object(batches, "trash", side_effect=ValueError("no trash")):
            self.build(ids=[copy])
            self.assertEqual(self.wait()["state"], "done")
        (asset,) = self.app.batches.list()
        self.assertEqual((asset["id"], asset["tags"]), ("a", ["final"]))
        self.assertEqual(len(list(self.app.assets.glob(".replaced-a-*/a.glb"))), 1)

    def test_rename_moves_the_folder_and_its_files(self):
        ids = self.library("a.png", "b.png")
        self.build(ids=ids)
        self.wait()
        self.app.batches.tag("a", ["final"])
        code, asset = exchange(self.app, "/api/assets/rename", {"id": "a", "name": " Red  dwarf "})
        self.assertEqual((code, asset["id"], asset["tags"], asset["source"]), (200, "Red dwarf", ["final"], "a.png"))
        folder = self.app.assets / "Red dwarf"
        self.assertEqual(
            sorted(p.name for p in folder.iterdir()),
            ["Red dwarf-preview.png", "Red dwarf.glb", "Red dwarf.png", "Red dwarf.svo.npz", "asset.json"],
        )
        self.assertFalse((self.app.assets / "a").exists())
        self.assertEqual(exchange(self.app, "/asset/Red%20dwarf/Red%20dwarf.glb"), (200, b"glb"))
        # Building the image again keeps the chosen name.
        with patch.object(batches, "trash", lambda paths: shutil.rmtree(paths[0])):
            self.build(ids=ids[:1])
            self.wait()
        self.assertEqual(sorted(a["id"] for a in self.assets()), ["Red dwarf", "b"])

    def test_a_refused_rename_changes_nothing(self):
        self.build(ids=self.library("a.png", "b.png"))
        self.wait()
        (self.app.assets / "a" / "c.png").write_bytes(b"mine")
        before = sorted(self.app.assets.rglob("*"))
        for name in ("b", "c", "", ".hidden", "../x", "x/y", "x.", "_x", "x" * 81, None, 5):
            with self.subTest(name=name):
                self.assertEqual(exchange(self.app, "/api/assets/rename", {"id": "a", "name": name})[0], 400)
        self.assertEqual(exchange(self.app, "/api/assets/rename", {"id": "../a", "name": "x"})[0], 400)
        self.assertEqual(sorted(self.app.assets.rglob("*")), before)
        self.assertEqual((self.app.assets / "a" / "c.png").read_bytes(), b"mine")

    def test_a_failed_save_keeps_the_old_asset_and_the_new_files(self):
        ids = self.library("a.png")
        self.build(ids=ids)
        self.wait()
        save = batches.save_record

        def full_disk(path, data):
            if path.name == "asset.json":
                raise OSError("disk full")
            save(path, data)

        with patch.object(batches, "save_record", full_disk):
            self.build(ids=ids)
            self.assertEqual(self.wait()["state"], "error")
        self.assertEqual(len(self.app.batches.list()), 1)
        (build,) = self.app.batches.builds({})
        self.assertEqual(self.build(ids=ids)[0], 409)  # Still pending, so no second copy.
        with patch.object(batches, "trash", lambda p: shutil.rmtree(p[0])):
            self.assertEqual(self.app.batches.collect(build["id"]), [])
        self.assertEqual(len(self.app.batches.list()), 1)

    def test_missing_ply_is_not_finished(self):
        self.options(ply=True)
        self.build(ids=self.library("a.png"))
        self.wait()
        self.assertEqual(self.app.batches.list(), [])
        self.assertEqual(len(self.app.batches.builds({})), 1)

    def test_starred_images_build_once(self):
        ids = self.library("a.png", "b.png")
        self.assertEqual(self.build(starred=True)[0], 400)
        exchange(self.app, "/api/star", {"ids": ids, "starred": True})
        self.build(ids=ids[:1])
        self.wait()
        gallery = exchange(self.app, "/api/gallery")[1]
        self.assertEqual({i["name"]: i["asset"] for i in gallery["items"]}, {"a.png": "a", "b.png": None})
        self.assertEqual(gallery["to_build"], 1)
        code, status = self.build(starred=True)
        self.assertEqual((code, status["count"], status["label"]), (202, 1, "b.png"))
        self.assertEqual(exchange(self.app, "/api/gallery")[1]["to_build"], 0)
        self.wait()
        self.assertEqual(self.build(starred=True)[0], 400)

    def test_saved_options_are_validated_and_used(self):
        ids = self.library("a.png")
        for bad in ({"steps": 0}, {"texture": 1}, {"model": 2.0}, {"simplify": True}, {"output": "/"}):
            with self.subTest(bad=bad):
                self.assertEqual(self.options(**bad), 400)
        self.assertEqual(self.build(ids=ids, options={})[0], 400)
        self.assertEqual(self.build(ids=ids, starred=True)[0], 400)
        self.assertEqual(self.build(ids=[])[0], 400)
        self.ready["texture"] = "Build the rasterizer"
        self.assertEqual(self.build(ids=ids)[0], 400)
        self.assertEqual((self.builds(), self.assets()), ([], []))
        self.assertEqual(self.options(texture=False), 200)
        self.assertEqual(self.build(ids=ids)[0], 202)
        self.assertEqual(self.wait()["state"], "done")
        # Without a texture the card falls back to the cut-out, never to a gray render.
        (asset,) = self.assets()
        self.assertEqual((asset["textured"], asset["preview"], asset["image"]["path"]), (None, None, "a.png"))

    def test_partial_batch_explains_and_continues(self):
        self.mode = "partial"
        self.build(ids=self.library("a.png", "b.png"))
        result = self.wait()
        self.assertEqual((result["state"], result["completed"]), ("partial", 1))
        self.assertIn("bad shape", result["message"])
        (batch,) = self.builds()
        self.assertEqual((batch["items"], [a["id"] for a in self.assets()]), (["b.png"], ["a"]))
        self.assertIn(b"palette mesh", exchange(self.app, "/build/" + batch["id"])[1])
        self.mode = "ok"
        self.assertEqual(self.build(batch=batch["id"])[0], 202)
        self.assertEqual(self.wait()["state"], "done")
        self.assertEqual((self.builds(), self.work()), ([], []))
        self.assertEqual(len(self.assets()), 2)

    def test_cancel_stops_process_and_blocks_discard(self):
        self.mode = "wait"
        status = self.build(ids=self.library("a.png"))[1]
        batch = self.builds()[0]
        pid = self.ready_file(batch["id"])
        self.assertEqual(batch["state"], "running")
        self.assertEqual(exchange(self.app, "/api/assets/discard", {"id": batch["id"]})[0], 409)
        self.assertEqual(self.build(batch=batch["id"], enqueue=True)[0], 409)
        exchange(self.app, "/api/cancel", {"id": status["id"]})
        self.assertEqual(self.wait()["state"], "cancelled")
        self.assertRaises(ProcessLookupError, os.kill, int(pid), 0)
        self.assertEqual(self.builds()[0]["state"], "cancelled")
        self.assertEqual(exchange(self.app, "/api/assets/discard", {"id": batch["id"]})[0], 200)
        self.assertEqual((self.builds(), self.work()), ([], []))
        self.assertTrue((self.app.inputs / "a.png").is_file())

    def test_cancel_keeps_finished_assets(self):
        self.mode = "stall"
        status = self.build(ids=self.library("a.png"))[1]
        self.ready_file(self.builds()[0]["id"])
        exchange(self.app, "/api/cancel", {"id": status["id"]})
        self.assertEqual(self.wait()["state"], "cancelled")
        self.assertEqual(([a["id"] for a in self.assets()], self.work()), (["a"], []))

    def test_image_engine_unloads_before_shapes(self):
        ids = self.library("a.png")
        order = []
        run = self.app.batches.run
        with (
            patch.object(self.app.engine, "close", side_effect=lambda: order.append("unload")),
            patch.object(self.app.batches, "run", side_effect=lambda *a: order.append("3d") or run(*a)),
        ):
            self.build(ids=ids)
            self.wait()
        self.assertEqual(order, ["unload", "3d"])

    def test_paths_stay_inside_the_asset(self):
        self.build(ids=self.library("a.png"))
        self.wait()
        key = self.assets()[0]["id"]
        (self.root / "secret.txt").write_text("no")
        (self.app.assets / key / "link.png").symlink_to(self.root / "secret.txt")
        for path in (f"{key}/../../secret.txt", f"{key}/%2e%2e/%2e%2e/secret.txt", f"{key}/link.png",
                     f"{key}/asset.json", ".work/a.png", "../secret.txt", f"{key}//etc/passwd.txt"):
            with self.subTest(path=path):
                self.assertEqual(exchange(self.app, "/asset/" + path)[0], 400)

    def test_interrupted_batch_is_reported(self):
        key = self.app.batches.create([self.app.picture(i) for i in self.library("a.png")], {})
        self.assertEqual([(b["id"], b["state"]) for b in self.builds()], [(key, "stopped")])


class CommandTests(unittest.TestCase):
    def test_every_choice_is_a_valid_pipeline_command(self):
        # The class above replaces the command. Parse the real one with the real CLI.
        for change in (
            {}, {"model": "mini"}, {"model": "2.1", "quant": "fp8"}, {"texture": False}, {"remove_background": False},
            {"texture": False, "ply": True},
        ):  # fmt: skip
            with self.subTest(change=change):
                options = batches.check_options(change)
                args = cli.parse(batches.command(Path("/batch"), options)[3:])
                self.assertEqual(args.resolution, [512])
                self.assertEqual(args.preview, 0)
                if options["texture"]:
                    self.assertEqual(args.size, batches.TEXTURE_SIZE)
                self.assertEqual(args.texture, options["texture"])
                self.assertIsNone(args.lod)

    def test_failed_items_leave_later_stages(self):
        options = batches.check_options({})
        rows = [
            {"stage": "encode", "item": "a", "status": "ok"},
            {"stage": "encode", "item": "b", "status": "error"},
            {"stage": "decode", "item": "a", "resolution": 512, "status": "ok"},
        ]
        result = batches.outcome(rows, options, 2)
        self.assertEqual((result["stage"], result["position"]), ("texture", "1/1"))
        self.assertLess(result["fraction"], 1)
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
