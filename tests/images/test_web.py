"""Loopback HTTP protocol and generation tests without opening a listening socket."""

from contextlib import redirect_stdout
from http.client import HTTPResponse
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from maquette.cli import main
from maquette.images.models import MODELS
from maquette.studio.app import DEFAULTS, Studio
from maquette.studio.web import ASSETS, Handler


class Wire:
    def __init__(self, data):
        self.data = data
        self.sent = bytearray()

    def makefile(self, *args):
        return BytesIO(self.data)

    def sendall(self, value):
        self.sent.extend(value)


def exchange(
    app,
    path,
    body=None,
    host="127.0.0.1:7860",
    origin="http://127.0.0.1:7860",
    revision=None,
    mime="application/json",
    secret=None,
    cookie="",
):
    verb = "POST" if body is not None else "GET"
    data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    headers = (
        f"{verb} {path} HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n"
        f"X-Maquette-Revision: {app.revision if revision is None else revision}\r\nCookie: {cookie}\r\nContent-Type: {mime}\r\nContent-Length: {len(data)}\r\n\r\n"
    )
    wire = Wire(headers.encode() + data)
    Handler(wire, ("127.0.0.1", 100), SimpleNamespace(server_port=7860, studio=app, secret=secret))
    response = HTTPResponse(Wire(wire.sent))
    response.begin()
    payload = response.read()
    if response.getheader("Content-Type") == "application/json":
        payload = json.loads(payload)
    return response.status, payload


BINARY = """
from PIL import Image
from pathlib import Path
import sys,time,json
def option(flag):
    return sys.argv[sys.argv.index(flag)+1]
if option("--prompt") == "wait":
    time.sleep(20)
if option("--prompt") == "error":
    sys.exit(7)
root=Path(__file__).parent
(root / "args.json").write_text(json.dumps(sys.argv))
path=Path(option("--output"))
n=int(option("--batch-count"))
size=int(option("--width"))
for i in range(n):
    dest=path if n==1 else path.with_name("candidate_%d.png" % i)
    image=Image.new("RGB",(size,size),(i+1, 200, 99))
    if "--ref-image" in sys.argv:
        with Image.open(option("--ref-image")) as ref:
            image.putpixel((0,0),ref.getpixel((0,0)))
    image.save(dest)
"""


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("MAQUETTE_DEVICE", None)  # Assertions expect the default cuda0.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / "sd-cli"
        self.binary.write_text(f"#!{sys.executable}\n" + BINARY)
        self.binary.chmod(0o700)
        self.opts = {
            "binary": str(self.binary),
            **{key: self.root / key for key in ("inputs", "output", "assets", "weights")},
        }
        for model in MODELS.values():
            for asset in model.files:
                path = self.opts["weights"] / asset.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")
        self.app = Studio(**self.opts)
        self.addCleanup(self.app.close)

    def generate(self, **params):
        with redirect_stdout(StringIO()):
            code, status = exchange(self.app, "/api/generate", params)
            self.assertEqual(code, 202, status)
            return self.wait()

    def wait(self):
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            status = exchange(self.app, "/api/status")[1]
            if status["state"] != "running":
                return status
            time.sleep(0.025)
        self.fail("Generator did not finish")

    def test_assets_and_loopback(self):
        for path in ASSETS:
            status, data = exchange(self.app, path)
            self.assertEqual(status, 200)
            self.assertTrue(data)
        self.assertEqual(exchange(self.app, "/api/gallery", host="other.site:7860")[0], 403)
        self.assertEqual(
            exchange(self.app, "/api/generate", {"prompt": "cow"}, origin="https://other.site")[0], 403
        )
        self.assertEqual(exchange(self.app, "/../pyproject.toml")[0], 404)
        self.assertEqual(exchange(self.app, "/image/../../file")[0], 400)
        with (
            patch("maquette.studio.web.ThreadingHTTPServer") as server,
            patch("maquette.studio.web.Studio"),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(main(["web", "--no-open", "--port", "8172"]), 0)
            server.assert_called_once_with(("127.0.0.1", 8172), Handler)

    def test_six_then_edit_one_and_star(self):
        settings = DEFAULTS | {"system": "white background"}
        self.assertEqual(exchange(self.app, "/api/settings", settings)[0], 200)
        result = self.generate(prompt="cow", count=6, profile="staged", seed=0)
        self.assertEqual(result["state"], "done", result)
        argv = json.loads((self.root / "args.json").read_text())
        self.assertIn("white background\n\ncow", argv)
        self.assertIn("te=cpu,vae=cpu", argv)
        self.assertIn("cuda0", argv)
        gallery = exchange(self.app, "/api/gallery")[1]
        self.assertEqual(len(gallery["items"]), 6)
        item = next(i for i in gallery["items"] if i["batch_index"] == 4)
        self.assertEqual(item["prompt"], "cow")
        self.assertEqual(item["seed"], 0)
        self.assertEqual(item["system"], settings["system"])
        original = exchange(self.app, "/image/" + item["id"])[1]
        self.assertTrue(original.startswith(b"\x89PNG"))
        self.assertEqual(exchange(self.app, "/thumb/" + item["id"])[1][8:12], b"WEBP")
        edit = self.generate(prompt="extend horns", reference=item["id"], model="klein-q5")
        self.assertEqual(edit["state"], "done")
        argv = json.loads((self.root / "args.json").read_text())
        self.assertIn("--ref-image", argv)
        self.assertIn("extend horns", argv)
        edited = self.app.snapshot()["items"][0]
        self.assertEqual(edited["reference"], item["id"])
        self.assertEqual(edited["system"], "")
        self.assertEqual(edited["model"], "klein-q5")
        self.assertEqual(exchange(self.app, "/image/" + item["id"])[1], original)
        with Image.open(BytesIO(exchange(self.app, "/image/" + edited["id"])[1])) as image:
            self.assertEqual(image.getpixel((0, 0)), (5, 200, 99))
        self.assertFalse(edited["starred"])
        self.assertEqual(exchange(self.app, "/api/star", {"ids": [edited["id"]], "starred": True})[0], 200)
        reopened = Studio(**self.opts)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.settings, settings)
        self.assertEqual([i["id"] for i in reopened.snapshot(starred=True)["items"]], [edited["id"]])

    def test_input_image_and_system_on_edits(self):
        image = self.app.inputs / "one cow.JPG"
        Image.new("RGB", (32, 32), "white").save(image)
        self.app.configure(DEFAULTS | {"system": "3D", "apply_edits": True})
        (item,) = self.app.snapshot()["items"]
        self.assertEqual(item["group"], "input")
        result = self.generate(prompt="horns", reference=item["id"])
        self.assertEqual(result["state"], "done", result)
        self.assertIn("3D\n\nhorns", json.loads((self.root / "args.json").read_text()))
        image.write_bytes(b"changed")
        self.assertEqual(exchange(self.app, "/image/" + item["id"])[0], 400)

    def test_no_paths_from_browser(self):
        outside = self.root / "secret.png"
        Image.new("RGB", (8, 8)).save(outside)
        (self.app.inputs / "link.png").symlink_to(outside)
        self.assertFalse(self.app.snapshot()["items"])
        for key, value in [("max_batch", 0), ("system", 1), ("input_folder", "..")]:
            self.assertEqual(exchange(self.app, "/api/settings", DEFAULTS | {key: value})[0], 400)
        for invalid in [
            {"prompt": ""},
            {"count": 7},
            {"output": "tmp"},
            {"size": 128},
            {"model": "fake"},
            {"reference": str(outside)},
            {"seed": -1},
            {"profile": "bad"},
            {"sd_cli": "evil"},
        ]:
            self.assertEqual(exchange(self.app, "/api/generate", {"prompt": "cow"} | invalid)[0], 400)

    def test_busy_cancel_and_recover(self):
        status = self.app.submit({"prompt": "wait"})
        self.assertEqual(exchange(self.app, "/api/generate", {"prompt": "second"})[0], 409)
        exchange(self.app, "/api/cancel", {"id": status["id"]})
        self.assertEqual(self.wait()["state"], "cancelled")
        self.assertEqual(self.generate(prompt="error")["state"], "error")
        self.assertEqual(self.generate(prompt="ok")["state"], "done")

    def test_missing_dependencies_still_allow_browsing(self):
        self.binary.unlink()
        self.assertFalse(self.app.snapshot()["binary"])
        code, result = exchange(self.app, "/api/generate", {"prompt": "cow"})
        self.assertEqual(code, 400)
        self.assertIn("setup", result["error"])

    def test_mask_upload_replay_and_original_archive(self):
        def upload(image, query=""):
            stream = BytesIO()
            image.save(stream, format="PNG")
            code, reply = exchange(
                self.app, "/api/upload?ext=.png" + query, stream.getvalue(), mime="image/png"
            )
            self.assertEqual(code, 200, reply)
            return reply

        pic = upload(Image.new("RGB", (512, 512), "red"))
        selection = Image.new("L", (512, 512), 0)
        selection.putpixel((15, 15), 255)
        key = upload(selection, "&feather=0")["mask"]
        self.assertEqual(exchange(self.app, "/mask/" + key)[0], 200)
        self.app.configure(DEFAULTS | {"system": "original", "apply_edits": True})
        status = self.generate(
            prompt="longer",
            reference=pic["id"],
            mask=key,
            seed=65,
            count=2,
            sequential=True,
            ram_gib=7,
            vram_gib=4.5,
            threads=3,
            profile="low",
        )
        self.assertEqual(status["state"], "done", status)
        args = json.loads((self.root / "args.json").read_text())
        self.assertIn("66", args)
        self.assertIn("7", args)
        self.assertIn("4.5", args)
        self.assertIn("original\n\nlonger", args)
        Image.new("RGB", (512, 512), "blue").save(self.app.inputs / pic["name"])
        self.app.configure(DEFAULTS | {"system": "changed", "apply_edits": True})
        page = exchange(self.app, "/api/gallery?group=generated&limit=1&offset=1")[1]
        self.assertEqual(page["total"], 2)
        (item,) = page["items"]
        self.assertEqual(item["batch_index"], 1)
        self.assertEqual(item["original"]["group"], "archive")
        self.assertIn("archived", item["warning"])
        data = exchange(self.app, "/image/" + item["id"])[1]
        with Image.open(BytesIO(data)) as img:
            self.assertEqual(img.getpixel((4, 4))[:3], (255, 0, 0))
            self.assertNotEqual(img.getpixel((15, 15))[:3], (255, 0, 0))
        with redirect_stdout(StringIO()):
            code, replay = exchange(self.app, "/api/replay", {"id": item["id"]})
            self.assertEqual(code, 202, replay)
            self.assertEqual(self.wait()["state"], "done")
        self.assertEqual(exchange(self.app, "/api/status?id=" + status["id"])[1]["id"], status["id"])
        self.assertIn("original\n\nlonger", json.loads((self.root / "args.json").read_text()))

    def test_tags_and_stars_filter(self):
        self.assertEqual(self.generate(prompt="cow", count=3, seed=0)["state"], "done")
        items = exchange(self.app, "/api/gallery")[1]["items"]
        first, second = items[0], items[1]
        status, saved = exchange(self.app, "/api/tags", {"id": first["id"], "tags": ["Cow ", "red  horns", "cow"]})
        self.assertEqual((status, saved), (200, {"tags": ["cow", "red horns"]}))
        self.assertEqual(exchange(self.app, "/api/tags", {"id": second["id"], "tags": ["cow"]})[0], 200)
        for bad in (["a/b"], ["x" * 33], [""], "cow", [1], ["t%d" % i for i in range(17)]):
            with self.subTest(bad=bad):
                self.assertEqual(exchange(self.app, "/api/tags", {"id": first["id"], "tags": bad})[0], 400)
        gallery = exchange(self.app, "/api/gallery")[1]
        self.assertEqual(gallery["tags"], [{"name": "cow", "count": 2}, {"name": "red horns", "count": 1}])
        self.assertEqual(next(i for i in gallery["items"] if i["id"] == first["id"])["tags"], ["cow", "red horns"])
        filtered = exchange(self.app, "/api/gallery?tag=red%20horns")[1]
        self.assertEqual([i["id"] for i in filtered["items"]], [first["id"]])
        self.assertEqual((filtered["total"], filtered["counts"], filtered["tag"]), (1, {"generated": 1, "starred": 0}, "red horns"))
        self.assertEqual(exchange(self.app, "/api/gallery?tag=a/b")[0], 400)
        self.assertEqual(exchange(self.app, "/api/picture/" + first["id"])[1]["tags"], ["cow", "red horns"])
        # Stars and tags filter together and survive a restart.
        ids = [first["id"], second["id"]]
        self.assertEqual(exchange(self.app, "/api/star", {"ids": ids, "starred": True})[0], 200)
        self.assertEqual(exchange(self.app, "/api/star", {"ids": [second["id"]], "starred": False})[0], 200)
        for bad in ({"ids": ids}, {"ids": [], "starred": True}, {"ids": ["f" * 24], "starred": True}):
            with self.subTest(bad=bad):
                self.assertEqual(exchange(self.app, "/api/star", bad)[0], 400)
        page = exchange(self.app, "/api/gallery?starred=1&tag=cow")[1]
        self.assertEqual([i["id"] for i in page["items"]], [first["id"]])
        self.assertEqual(page["counts"], {"generated": 2, "starred": 1})
        reopened = Studio(**self.opts)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.snapshot("generated", tag="cow")["total"], 2)
        self.assertEqual(reopened.snapshot(starred=True)["total"], 1)
        self.assertEqual(exchange(self.app, "/api/tags", {"id": first["id"], "tags": []})[1], {"tags": []})
        self.assertEqual(self.app.snapshot("generated", tag="red horns")["total"], 0)

    def test_approved_copies_become_stars_once(self):
        self.assertEqual(self.generate(prompt="cow", count=2, seed=0)["state"], "done")
        kept, other = self.app.snapshot("generated")["items"]
        approved = self.root / "approved"
        approved.mkdir()
        copy = f"{Path(kept['name']).stem}-{kept['id'][:12]}.png"
        Image.new("RGB", (8, 8)).save(approved / copy)
        Image.new("RGB", (8, 8), "blue").save(approved / "mine.png")
        (approved / "final").mkdir()
        Image.new("RGB", (8, 8)).save(approved / "final" / copy)
        # Same stem as another picture, but not a copy of it.
        Image.new("RGB", (8, 8), "red").save(self.app.inputs / "horse.png")
        Image.new("RGB", (8, 8), "blue").save(approved / "horse-2.png")
        tags = self.app.gallery.tags
        tags.update({f"approved/{copy}": ["cow"], f"approved/final/{copy}": ["hero"]})
        fresh = Studio(**self.opts | {"output": self.root / "fresh"}, approved=approved)
        self.addCleanup(fresh.close)
        self.assertEqual([p.name for p in self.app.inputs.iterdir()], ["horse.png"])
        (self.app.output / ".review").mkdir()
        upgraded = Studio(**self.opts, approved=approved)
        self.addCleanup(upgraded.close)
        starred = {i["name"]: i for i in upgraded.snapshot(starred=True)["items"]}
        self.assertEqual(starred.keys(), {kept["name"], "mine.png", "horse-2.png"})
        self.assertEqual((starred[kept["name"]]["tags"], starred["mine.png"]["group"]), (["cow", "hero"], "input"))
        self.assertEqual(len(list(approved.iterdir())), 4)
        # Removing every star must not bring them back at the next start.
        upgraded.star([i["id"] for i in starred.values()], False)
        again = Studio(**self.opts, approved=approved)
        self.addCleanup(again.close)
        self.assertEqual(again.snapshot(starred=True)["total"], 0)

    def test_bulk_tags(self):
        self.assertEqual(self.generate(prompt="cow", count=3, seed=0)["state"], "done")
        ids = [i["id"] for i in exchange(self.app, "/api/gallery")[1]["items"]]
        self.assertEqual(exchange(self.app, "/api/tags", {"id": ids[0], "tags": ["keep", "old"]})[0], 200)
        status, result = exchange(self.app, "/api/tags", {"ids": ids, "add": ["Herd"], "remove": ["old"]})
        self.assertEqual(status, 200)
        self.assertEqual(result["tags"], {ids[0]: ["herd", "keep"], ids[1]: ["herd"], ids[2]: ["herd"]})
        self.assertEqual(self.app.snapshot("generated", tag="herd")["total"], 3)
        self.assertEqual(self.app.snapshot("generated", tag="old")["total"], 0)
        for bad in ({"ids": []}, {"ids": "x"}, {"ids": [ids[0], "f" * 24]}, {"ids": ids, "add": ["a/b"]}):
            with self.subTest(bad=bad):
                self.assertEqual(exchange(self.app, "/api/tags", bad)[0], 400)
        many = {"ids": [ids[1]], "add": ["t%d" % i for i in range(16)]}
        self.assertEqual(exchange(self.app, "/api/tags", many)[0], 400)
        self.assertEqual(self.app.snapshot("generated", tag="herd")["total"], 3)

    def test_unreadable_tag_file_is_never_overwritten(self):
        self.assertEqual(self.generate(prompt="cow", seed=0)["state"], "done")
        tags = self.app.output / ".refgen-tags.json"
        tags.write_text("{not json")
        reopened = Studio(**self.opts)
        self.addCleanup(reopened.close)
        item = reopened.snapshot()["items"][0]
        self.assertEqual(item["tags"], [])
        self.assertEqual(exchange(reopened, "/api/tags", {"id": item["id"], "tags": ["cow"]})[0], 400)
        self.assertEqual(tags.read_text(), "{not json")

    def test_delete_moves_image_and_record_to_trash(self):
        trashed = []

        def fake_trash(paths):
            for path in paths:
                trashed.append(path.name)
                path.unlink()

        self.enterContext(patch("maquette.images.gallery.trash", fake_trash))
        self.assertEqual(self.generate(prompt="cow", count=2, seed=0)["state"], "done")
        item = exchange(self.app, "/api/gallery")[1]["items"][0]
        self.assertEqual(exchange(self.app, "/api/tags", {"id": item["id"], "tags": ["cow"]})[0], 200)
        self.assertEqual(exchange(self.app, "/api/delete", {"id": item["id"]}, revision="stale")[0], 409)
        status, result = exchange(self.app, "/api/delete", {"id": item["id"]})
        self.assertEqual((status, result), (200, {"name": item["name"]}))
        stem = Path(item["name"]).stem
        self.assertEqual(sorted(trashed), [stem + ".json", stem + ".png"])
        gallery = exchange(self.app, "/api/gallery")[1]
        self.assertEqual([i["id"] for i in gallery["items"] if i["id"] == item["id"]], [])
        self.assertEqual((gallery["counts"], gallery["tags"]), ({"generated": 1, "starred": 0}, []))
        self.assertEqual(exchange(self.app, "/api/delete", {"id": item["id"]})[0], 400)
        source = self.app.inputs / "photo.png"
        Image.new("RGB", (8, 8)).save(source)
        upload = self.app.snapshot("input")["items"][0]
        self.assertEqual(exchange(self.app, "/api/delete", {"id": upload["id"]})[0], 200)
        self.assertFalse(source.exists())

    def test_invalid_images(self):
        src = self.app.inputs / "original.png"
        Image.new("RGB", (8, 8)).save(src, format="JPEG")
        bad = self.app.snapshot("input")["items"][0]
        self.assertEqual(exchange(self.app, "/thumb/" + bad["id"])[0], 400)
        self.assertEqual(
            exchange(self.app, "/api/upload?ext=.png", src.read_bytes(), mime="image/png")[0], 400
        )
        self.assertEqual(exchange(self.app, "/api/upload?ext=.png", b"bad", mime="image/png")[0], 400)

    def test_revision_and_private_link(self):
        old = self.app.revision
        src = self.app.inputs / "reference.png"
        Image.new("RGB", (4, 4)).save(src)
        (pic,) = self.app.snapshot()["items"]
        self.app.configure(DEFAULTS | {"system": "different"})
        for route, data in [
            ("settings", DEFAULTS),
            ("generate", {"prompt": "x"}),
            ("delete", {"id": pic["id"]}),
        ]:
            for revision in (old, ""):
                self.assertEqual(exchange(self.app, "/api/" + route, data, revision=revision)[0], 409)
        self.assertTrue(src.is_file())
        self.assertEqual(exchange(self.app, "/api/gallery", secret="private")[0], 403)
        self.assertEqual(exchange(self.app, "/?access=private", secret="private")[0], 303)
        self.assertEqual(
            exchange(self.app, "/api/gallery", secret="private", cookie="maquette=private")[0], 200
        )

    def test_unavailable_models_or_corrupt_record(self):
        (self.app.weights / MODELS["klein-q4"].diffusion.filename).write_bytes(b"")
        self.assertIn("klein-q4", self.app.snapshot()["missing"])
        self.assertEqual(exchange(self.app, "/api/generate", {"prompt": "cow"})[0], 400)
        pic = self.app.output / "orphan.png"
        Image.new("RGB", (32, 32)).save(pic)
        self.assertIn("warning", self.app.snapshot()["items"][0])
        pic.with_suffix(".json").write_text('{"seconds_for_batch":1e500,"model":"klein-q4"}')
        self.assertIn("warning", exchange(self.app, "/api/gallery")[1]["items"][0])
        self.assertFalse(exchange(self.app, "/api/unload", {})[1]["available"])

    def test_persistent_smoke_and_studio_reuse(self):
        import textwrap
        from maquette.images.engine import mark_worker

        protocol = """
import sys,os
def field():
    data=bytearray()
    while True:
        char=sys.stdin.buffer.read(1)
        if not char: sys.exit(0)
        if char==b'\\0': return data.decode()
        data.extend(char)
reply=int(sys.argv[2])
while True:
    sys.argv=[field() for _ in range(int(field()))]
"""
        self.binary.write_text(
            f"#!{sys.executable}\n"
            + protocol
            + textwrap.indent(BINARY, "    ")
            + "    os.write(reply,b'1')\n"
        )
        mark_worker(self.binary)
        with redirect_stdout(StringIO()):
            self.assertEqual(
                main(
                    [
                        "image",
                        "smoke",
                        "--sd-cli",
                        str(self.binary),
                        "--output",
                        str(self.root / "smoke"),
                        "--weights",
                        str(self.app.weights),
                        "--profile",
                        "cpu",
                    ]
                ),
                0,
            )
        self.assertTrue((self.root / "smoke" / "review.png").is_file())
        self.app.close()
        self.app = Studio(**self.opts)
        self.addCleanup(self.app.close)
        status = self.generate(prompt="a", profile="cpu")
        self.assertEqual(status["cache"], "cold")
        worker = self.app.engine.process
        self.assertEqual(
            self.generate(prompt="b", profile="cpu", count=2, sequential=True)["cache"], "warm"
        )
        self.assertIs(self.app.engine.process, worker)
        self.assertIsNone(exchange(self.app, "/api/unload", {})[1]["loaded"])
        self.assertIsNotNone(worker.poll())

    def test_prepared_reference_reuse(self):
        from maquette.images.runner import prepare

        image = self.app.inputs / "reference.png"
        Image.new("RGB", (640, 640)).save(image)
        (item,) = self.app.snapshot()["items"]
        with patch("maquette.images.runner.prepare", wraps=prepare) as prepare_image:
            for size in (512, 512, 640):
                self.assertEqual(
                    self.generate(prompt="change", size=size, reference=item["id"])["state"], "done"
                )
            self.assertEqual(prepare_image.call_count, 2)

    def test_cancel_before_publication(self):
        import threading
        import maquette.studio.app as studio

        entered = threading.Event()
        leave = threading.Event()
        real = studio.run_job

        def delayed(*args, **kwargs):
            publish = kwargs["before_save"]

            def pause():
                entered.set()
                leave.wait(5)
                publish()

            return real(*args, **(kwargs | {"before_save": pause}))

        with patch("maquette.studio.app.run_job", side_effect=delayed):
            status = self.app.submit({"prompt": "test"})
            try:
                self.assertTrue(entered.wait(4))
                self.assertEqual(self.app.cancel(status["id"])["phase"], "cancelling")
            finally:
                leave.set()
            self.assertEqual(self.wait()["state"], "cancelled")
            self.assertEqual(self.app.snapshot("generated")["total"], 0)

    def test_maximum_batch_persistence_replay_and_settings_migration(self):
        for invalid in [True, 0, -1, 65, 1.5, "6"]:
            code, _ = exchange(self.app, "/api/settings", DEFAULTS | {"max_batch": invalid})
            self.assertEqual(code, 400)
        self.assertEqual(self.app.settings["max_batch"], 6)
        # Settings files from before the folder and unload options were removed still load.
        old = {"system": "kept", "apply_edits": True, "idle_minutes": 5, "input_folder": "x", "collection": "y"}
        self.app.settings_path.write_text(json.dumps(old))
        migrated = Studio(**self.opts)
        self.addCleanup(migrated.close)
        self.assertEqual(migrated.settings, {"system": "kept", "apply_edits": True, "max_batch": 6, "mesh": DEFAULTS["mesh"]})
        for limit in [64, 8]:
            self.assertEqual(exchange(self.app, "/api/settings", DEFAULTS | {"max_batch": limit})[0], 200)
        self.assertEqual(exchange(self.app, "/api/gallery")[1]["settings"]["max_batch"], 8)
        reopened = Studio(**self.opts)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.settings["max_batch"], 8)
        batch = self.generate(prompt="a cow", count=8, low_ram=True)
        self.assertEqual(batch["state"], "done", batch)
        gallery = self.app.snapshot("generated")
        self.assertEqual(gallery["total"], 8)
        self.assertTrue(all(i["low_ram"] and i["effective_ram_gib"] == 4 for i in gallery["items"]))
        self.assertEqual(exchange(self.app, "/api/generate", {"prompt": "cow", "count": 9})[0], 400)
        self.assertEqual(exchange(self.app, "/api/settings", DEFAULTS | {"max_batch": 2})[0], 200)
        self.assertEqual(exchange(self.app, "/api/replay", {"id": batch["first"]})[0], 400)
        ref = batch["first"]
        self.assertEqual(
            exchange(self.app, "/api/generate", {"prompt": "edit", "count": 3, "reference": ref})[0], 400
        )
        self.assertEqual(self.generate(prompt="horns", count=2, reference=ref)["state"], "done")
        self.assertEqual(self.app.snapshot("generated")["total"], 10)

    def test_full_studio_probe_through_generation_api(self):
        from maquette.studio.app import OPTIONS
        from maquette.images.workflow import load_workflow

        config = Path(__file__).resolve().parents[2] / "tests/images/examples/gpu-10-studio.yaml"
        source = self.app.inputs / "cow.png"
        Image.new("RGB", (512, 512), "white").save(source)
        reference = self.app.snapshot("input")["items"][0]["id"]
        observed = []
        for job in load_workflow(config, {}).jobs:
            payload = {key: getattr(job, key) for key in OPTIONS}
            payload.update(prompt=job.prompt, reference=reference if job.reference else None, mask=None)
            self.assertEqual(job.count, self.app.settings["max_batch"])
            status = self.generate(**payload)
            self.assertEqual(status["state"], "done", status)
            argv = json.loads((self.root / "args.json").read_text())
            self.assertEqual(argv[argv.index("--batch-count") + 1], "6")
            self.assertEqual("--ref-image" in argv, job.reference is not None)
            self.assertEqual("--max-ram" in argv, job.low_ram)
            if job.low_ram:
                self.assertEqual(argv[argv.index("--max-ram") + 1], "4")
            self.assertIn("diffusion=cuda0,te=cpu,vae=cpu", argv)
            self.assertIn("--vae-tiling", argv)
            for flag, expected in [
                ("--threads", "4"),
                ("--steps", "4"),
                ("--seed", "42"),
                ("--cfg-scale", "1"),
                ("--max-vram", "5"),
            ]:
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            page = self.app.snapshot("generated", limit=6)
            self.assertEqual([x["batch_index"] for x in page["items"]], list(range(6)))
            self.assertTrue(all(x["low_ram"] == job.low_ram for x in page["items"]))
            observed.append((bool(job.reference), job.low_ram))
        self.assertEqual(observed, [(False, False), (False, True), (True, False), (True, True)])
        self.assertEqual(self.app.snapshot("generated")["total"], 24)
