"""One local image workspace. Keep model work off the HTTP threads."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
import os
import hashlib
import secrets
import shutil
import threading
import time
from collections import Counter

from PIL import Image, ImageFilter

from ..images.engine import Engine
from ..images.gallery import MAX_TAGS, Gallery, Picture, identifier, known_digest, metadata, pictures
from ..images.memory import MemoryMonitor
from ..images.images import FORMATS, digest, opened, read_record, save_record, staged
from ..images.models import MODELS
from ..images.runner import PreparedReference, run_job
from .batches import DEFAULTS as MESH, MAX_IMAGES, Batches, check_options, readiness
from ..images.workflow import Job, LOW_RAM_GIB, MAX_BATCH, SIZES

DEFAULTS = {
    "system": "",
    "apply_edits": False,
    "max_batch": 6,
    "mesh": MESH,
}
OPTIONS = {
    "model",
    "profile",
    "seed",
    "size",
    "count",
    "vram_gib",
    "ram_gib",
    "low_ram",
    "measure",
    "cache",
    "tile_vae",
    "threads",
    "sequential",
    "chunk_size",
    "auto_split",
    "steps",
    "cfg",
    "reference_size",
}


class Busy(Exception):
    pass


def text(value, limit=4000):
    if not isinstance(value, str) or "\0" in value or len(value) > limit:
        raise ValueError(f"Expected text of at most {limit} characters.")
    value.encode("utf-8")
    return value.strip()


class Studio:
    def __init__(self, *, binary, weights, output, inputs, assets, approved=None):
        self.binary = binary
        self.weights = weights.resolve()
        roots = self.output, self.inputs, self.assets = [
            p.expanduser().resolve() for p in (output, inputs, assets)
        ]
        if any(
            a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1 :]
        ):
            raise ValueError("Use separate, non-nested folders for inputs, generated images and 3D assets.")
        for path in roots:
            path.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.output / ".refgen-web.json"
        saved = read_record(self.settings_path)
        self.settings = DEFAULTS.copy()
        self.revision = secrets.token_hex(12)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="palette")
        self.cancelled = threading.Event()
        self.status = {"state": "idle"}
        self.history = {}
        self.pending = {}
        self.closing = False
        self.memory = MemoryMonitor()
        self.gallery = Gallery(self.output, self.folders())
        if approved:
            self._import_approved(approved.expanduser().resolve())
        self.batches = Batches(self.assets, self._source_tags)
        self.prepared = PreparedReference()
        self.engine = Engine(self.binary, self.weights, self.cancelled)
        if saved:
            self.configure({k: saved.get(k, v) for k, v in DEFAULTS.items()}, save=False)

    def validate(self, revision):
        if revision is not None and revision != self.revision:
            raise Busy("Settings changed in another tab. Review the refreshed settings and try again.")

    def configure(self, data, *, save=True, revision=None):
        if data.keys() != DEFAULTS.keys() or type(data["apply_edits"]) is not bool:
            raise ValueError("Invalid settings.")
        if type(data["max_batch"]) is not int or not 1 <= data["max_batch"] <= MAX_BATCH:
            raise ValueError(f"Maximum batch must be a whole number from 1 to {MAX_BATCH}.")
        settings = {
            "max_batch": data["max_batch"],
            "system": text(data["system"], 2000),
            "apply_edits": data["apply_edits"],
            "mesh": check_options(data["mesh"]),
        }
        with self.lock:
            self.validate(revision)
            if save:
                save_record(self.settings_path, settings)
            self.settings = settings
            self.revision = secrets.token_hex(12)

    def folders(self):
        return {"generated": self.output, "input": self.inputs}

    def snapshot(self, group=None, offset=0, limit=None, tag=None, starred=False):
        with self.lock:
            folders, settings, revision = self.folders(), self.settings, self.revision
        result = self.gallery.scan(folders, group, offset, limit, tag, starred)
        # Assets keep their own tags. Count them with the images, so one filter covers every tab.
        saved = self.batches.index()
        built = {sha: name for name, sha, _ in saved}
        for item in result["items"]:
            pic = self.gallery.index.get(item["id"])
            item["asset"] = built.get(self._digest(pic)) if pic else None
        assets = [tags for *_, tags in saved]
        labels = Counter({t["name"]: t["count"] for t in result["tags"]})
        labels.update(name for tags in assets for name in tags)
        return result | {
            "tags": [{"name": k, "count": n} for k, n in sorted(labels.items())],
            "settings": settings,
            "limits": {"max_batch": MAX_BATCH, "low_ram_gib": LOW_RAM_GIB},
            "workspace": hashlib.sha256(os.fsencode(self.output)).hexdigest()[:16],
            "revision": revision,
            "asset_count": sum(not result["tag"] or result["tag"] in tags for tags in assets),
            "status": self.progress(),
            "inputs": str(self.inputs),
            "generated": str(self.output),
            "to_build": len(self._to_build(built)),
            "assets": str(self.assets),
            "binary": bool(shutil.which(self.binary)),
            "missing": [k for k, m in MODELS.items() if not all(f.present(self.weights) for f in m.files)],
        }

    def picture(self, key):
        return self.gallery.picture(text(key, 24), self.folders())

    def describe(self, key):
        pic = self.picture(key)
        with self.gallery.lock:
            return self.gallery.describe(pic)

    @staticmethod
    def _digest(pic):
        try:
            return known_digest(pic.path, pic.stamp)
        except (OSError, ValueError):
            return None  # It changed or vanished since the scan.

    def _to_build(self, built):
        """Starred images without an asset or an unfinished build."""
        done = built.keys() | self.batches.pending()
        return [pic for pic in self.gallery.starred() if self._digest(pic) not in done | {None}]

    def star(self, keys, on):
        if not isinstance(keys, list) or not 1 <= len(keys) <= 1000 or type(on) is not bool:
            raise ValueError("Select between 1 and 1000 images.")
        pics = [self.picture(key) for key in dict.fromkeys(keys)]
        with self.gallery.lock:
            self.gallery.tags.star(pics, on)
        return {}

    def _import_approved(self, folder):
        """Earlier versions copied approved images to a folder. Star their originals once instead."""
        tags = self.gallery.tags
        # Only a workspace of that version has approval records. A new output folder has no originals.
        if tags.stars is not None or tags.broken or not folder.is_dir() or not (self.output / ".review").is_dir():
            return

        def pixels(path):
            with Image.open(path) as image:
                return image.size, image.convert("RGBA").tobytes()

        def same(first, second):
            try:
                return pixels(first) == pixels(second)
            except (OSError, ValueError):
                return False

        originals = [p for group, root in self.folders().items() for p in pictures(root, group)]
        found, labels = [], {}
        for path in sorted(folder.rglob("*")):
            if path.name.startswith(".") or path.suffix.lower() not in FORMATS or not path.is_file():
                continue
            # Copies were named after the original's first 48 characters and its ID.
            stem, _, key = path.stem.rpartition("-")
            match = [p for p in originals if len(key) == 12 and p.key.startswith(key)]
            match = match or [p for p in originals if stem and p.path.stem[:48] == stem and same(p.path, path)]
            if not match:
                dest, n = self.inputs / path.name, 1
                while dest.exists() and dest.read_bytes() != path.read_bytes():
                    n += 1
                    dest = self.inputs / f"{path.stem}-{n}{path.suffix}"
                if not dest.exists():
                    shutil.copyfile(path, dest)
                match = [Picture.from_path(dest, "input")]
            found.append(match[0])
            old = tags.data.get("approved/" + path.relative_to(folder).as_posix(), [])
            name = tags.key(match[0].group, match[0].path)
            if merged := sorted({*tags.get(match[0]), *labels.get(name, []), *old})[:MAX_TAGS]:
                labels[name] = merged
        tags.update(labels, {tags.key(pic.group, pic.path) for pic in found})
        if found:
            print(f"Starred {len(found)} images from {folder}. That folder is no longer used.")

    def delete(self, key, revision=None):
        """Move one gallery image (and a generated image's job record) to the desktop trash."""
        self.validate(revision)
        pic = self.picture(key)
        with self.lock:
            self.validate(revision)
        with self.gallery.lock:
            self.gallery.delete(pic)
        return {"name": pic.path.name}

    def tag(self, key, tags):
        pic = self.picture(key)
        with self.gallery.lock:
            return {"tags": self.gallery.tags.set(pic, tags)}

    def retag(self, keys, add, remove):
        if not isinstance(keys, list) or not 1 <= len(keys) <= 1000:
            raise ValueError("Select between 1 and 1000 images.")
        pics = [self.picture(key) for key in dict.fromkeys(keys)]
        with self.gallery.lock:
            return {"tags": self.gallery.tags.retag(pics, add, remove)}

    def upload(self, stream, size, suffix, revision, feather=None):
        if suffix not in FORMATS or (feather is not None and (suffix != ".png" or not 0 <= feather <= 32)):
            raise ValueError("Invalid image format or mask feather.")
        with self.lock:
            self.validate(revision)
            folder = self.gallery.masks if feather is not None else self.folders()["input"]
        with staged(folder, suffix) as tmp:
            with tmp.open("wb") as target:
                while size:
                    chunk = stream.read(min(size, 65536))
                    if not chunk:
                        raise ValueError("Incomplete upload.")
                    target.write(chunk)
                    size -= len(chunk)
            with opened(tmp, decode=True) as image:
                if feather is not None:
                    if image.width != image.height or image.width not in SIZES:
                        raise ValueError("The mask must match a supported output size.")
                    mask = image.convert("L")
                    if not mask.getbbox():
                        raise ValueError("Paint a region before applying a mask.")
                    if feather:
                        mask = mask.filter(ImageFilter.GaussianBlur(feather))
                    mask.info.clear()
            if feather is not None:
                mask.save(tmp, format="PNG")
            key = digest(tmp)
            dest = folder / ((key if feather is not None else "reference-" + key[:16]) + suffix)
            try:
                os.link(tmp, dest)
            except FileExistsError:
                if digest(dest) != key:
                    raise ValueError("A different image already exists here.")
        if feather is not None:
            return {"mask": key}
        pic = Picture.from_path(dest, "input")
        self.gallery.archive(pic)
        with self.gallery.lock:
            self.gallery.index[pic.key] = pic
        return pic.basic()

    def progress(self, uid=None):
        with self.lock:
            if uid and uid != self.status.get("id"):
                if uid in self.pending:
                    state = self.pending[uid][0].copy()
                elif uid in self.history:
                    state = self.history[uid].copy()
                else:
                    raise ValueError("Unknown job. Refresh to see the current batch.")
            else:
                state = self.status.copy()
            if "started" in state:
                state["elapsed"] = round(time.monotonic() - state.pop("started"), 1)
            state["engine"] = self.engine.status()
            state["queue"] = [s for s, _ in self.pending.values()]
            state["recent"] = list(self.history.values())[-8:][::-1]
            return state

    def mask_file(self, key):
        if key is None:
            return None
        path = self.gallery.masks / (identifier(key) + ".png")
        if not path.is_file() or digest(path) != key:
            raise ValueError("Saved mask unavailable. Paint the region again.")
        return path

    def replay(self, key, revision, *, enqueue=False, resume=False):
        self.validate(revision)
        pic = self.picture(key)
        if pic.group != "generated" or type(resume) is not bool:
            raise ValueError("Choose a generated batch.")
        info = metadata(pic.path)
        if not info or not info.get("batch") or info.get("image_hash") != digest(pic.path, pic.stamp):
            raise ValueError("Complete, matching generation metadata is required for replay.")
        with self.gallery.lock:
            source = self.gallery.original(info)
        if (info.get("reference") or info.get("kind") == "edit") and not source:
            raise ValueError("No matching original. Import the original file to relink this edit.")
        if info.get("mask") and not info.get("mask_hash"):
            raise ValueError("Missing mask identity.")
        data = {k: info[k] for k in OPTIONS if k in info}
        data["cache"] = info.get("cache_enabled", True)
        data["prompt"] = text(info.get("prompt"), 16000)
        data["mask"] = info.get("mask_hash")
        data["enqueue"] = enqueue
        if source:
            data["reference"] = source.key
        if resume and not (info.get("call_count") and info.get("count")):
            raise ValueError("This batch does not support resuming.")
        return self.submit(
            data,
            revision,
            replay=info.get("web", {"prompt": data["prompt"], "system": ""}),
            resume=(pic, info) if resume else None,
        )

    def submit(self, data, revision=None, *, replay=None, resume=None):
        self.validate(revision)
        if data.keys() - OPTIONS - {"prompt", "reference", "mask", "enqueue", "system_override"}:
            raise ValueError("Unknown generation option.")
        prompt = text(data.get("prompt"), 16000 if replay is not None else 4000)
        if not prompt:
            raise ValueError("Enter a prompt or edit instruction.")
        pic = self.picture(data["reference"]) if data.get("reference") is not None else None
        mask = self.mask_file(data.get("mask"))
        with self.lock:
            self.validate(revision)
            prefix = self.settings["system"] if not pic or self.settings["apply_edits"] else ""
            if "system_override" in data:
                prefix = text(data["system_override"], 2000)
            uid = secrets.token_hex(5)
            options = {k: v for k, v in data.items() if k in OPTIONS}
            if options.get("seed") is None:
                options["seed"] = secrets.randbelow(2**31)
            job = Job(
                name=("edit-" if pic else "image-") + uid,
                reference=pic.path if pic else None,
                output=self.output,
                mask=mask,
                prompt=prompt if replay is not None else "\n\n".join(filter(None, (prefix, prompt))),
                **options,
            )
            if resume:
                folder = resume[0].path.parent
                if folder.parts[-2:] != job.directory.parts[-2:] or not folder.is_relative_to(self.output):
                    raise ValueError("This batch moved. Replay it to start over.")
                job = replace(job, output=folder.parent.parent)
            limit = self.settings["max_batch"]
            if job.count > limit:
                raise ValueError(
                    f"This batch needs {job.count} images. Maximum batch in Settings is {limit}."
                )
            if job.size not in SIZES or job.seed > 2**32 - 1:
                raise ValueError("Choose a supported size and a seed between 0 and 4294967295.")
            if job.directory.resolve() != job.directory:
                raise ValueError("The output folder contains a link.")
            if not shutil.which(self.binary):
                raise ValueError("sd-cli is missing. Run uv run palette image setup in the project folder.")
            if any(not f.present(self.weights) for f in MODELS[job.model].files):
                raise ValueError(f"Missing weights. Run uv run palette image fetch --model {job.model}")
            info = replay if replay is not None else {"prompt": prompt, "system": prefix}
            state = dict(
                id=uid,
                count=job.count,
                kind="edit" if pic else "create",
                label=info["prompt"][:86],
                model=job.model,
                completed=0,
            )
            return self._schedule(
                state, lambda: self._generate(job, info, pic, resume), data.get("enqueue", False)
            )

    def active_batches(self):
        with self.lock:
            states = [self.status, *(state for state, _ in self.pending.values())]
            return {s["batch"]: s["state"] for s in states if "batch" in s and s["state"] in ("running", "queued")}

    def asset_snapshot(self):
        return {
            "assets": self.batches.list(),
            "builds": self.batches.builds(self.active_batches()),
            "ready": readiness(),
        }

    def _picture_tags(self, pic):
        return self.gallery.tags.key(pic.group, pic.path) or "", self.gallery.tags.get(pic)

    def _source_tags(self, item):
        """An asset inherits the tags its image has when the build finishes."""
        group, _, name = item["picture"].partition("/")
        root = self.folders().get(group)
        if root and (root / name).is_file():
            return self.gallery.tags.data.get(item["picture"], [])
        return item["tags"]

    def build_assets(self, data, revision):
        """Queue images for 3D with the saved options, or continue an unfinished build.

        `starred` takes every starred image that has no asset yet.
        """
        self.validate(revision)
        if len(data.keys() & {"ids", "starred", "batch"}) != 1 or data.keys() - {"ids", "starred", "batch", "enqueue"}:
            raise ValueError("Choose images or an unfinished 3D build.")
        pics = []
        if "ids" in data:
            if not isinstance(data["ids"], list) or not data["ids"]:
                raise ValueError("Choose images.")
            pics = [self.picture(key) for key in dict.fromkeys(data["ids"])]
            if any(pic.group == "archive" for pic in pics):
                raise ValueError("Choose an image from the library.")
        elif "starred" in data:
            self.gallery.scan(self.folders(), None, 0, 1)
            built = {sha: name for name, sha, _ in self.batches.index()}
            pics = self._to_build(built)[:MAX_IMAGES]
            if not pics:
                raise ValueError("Every starred image already has a 3D asset.")
        with self.lock:
            self.validate(revision)
            if "batch" not in data:
                # Checked under the lock, so a double click cannot build an image twice.
                pending = self.batches.pending()
                pics = [pic for pic in pics if self._digest(pic) not in pending]
                if not pics:
                    raise Busy("Already in an unfinished 3D build. Continue or discard it under 3D assets.")
                options = self.settings["mesh"]
            else:
                options = self.batches.record(data["batch"])["options"]
                if data["batch"] in self.active_batches():
                    raise Busy("This 3D build is already queued.")
            problem = readiness()
            if problem["shape"]:
                raise ValueError(problem["shape"])
            if options["texture"] and problem["texture"]:
                raise ValueError(problem["texture"] + " Or turn off Textured mesh in Settings.")
            enqueue = data.get("enqueue", False)
            self._check_queue(enqueue)
            key = self.batches.create(pics, options, self._picture_tags) if "batch" not in data else data["batch"]
            record = self.batches.record(key)
            state = dict(
                id=secrets.token_hex(5),
                kind="3d",
                batch=key,
                count=len(record["items"]),
                label=", ".join(item["name"] for item in record["items"])[:86],
                model="Hunyuan3D " + record["options"]["model"],
                completed=0,
            )
            return self._schedule(state, lambda: self._build(key), enqueue)

    def _build(self, key):
        # The image model must leave the GPU and RAM before the first 3D stage loads.
        self.engine.close()
        self.prepared = PreparedReference()

        def progress(summary):
            with self.lock:
                if self.status.get("phase") != "cancelling":
                    self.status.update(summary, phase="building")

        return self.batches.run(key, self.cancelled, progress)

    def delete_asset(self, name, revision):
        self.validate(revision)
        self.batches.delete(name)
        return {}

    def rename_asset(self, name, new, revision):
        self.validate(revision)
        return self.batches.describe(self.batches.rename(name, new))

    def discard_build(self, key, revision):
        self.validate(revision)
        with self.lock:
            if key in self.active_batches():
                raise Busy("Cancel this 3D build before discarding it.")
            self.batches.discard(key)
        return {}

    def _schedule(self, state, task, enqueue):
        self._check_queue(enqueue)
        if self.status["state"] == "running":
            self.pending[state["id"]] = (state | {"state": "queued"}, task)
        else:
            self._start(state, task)
        return self.progress(state["id"])

    def _check_queue(self, enqueue):
        if type(enqueue) is not bool:
            raise ValueError("Invalid queue option.")
        if self.closing:
            raise Busy("The studio is closing.")
        if self.status["state"] == "running":
            if not enqueue:
                raise Busy("A batch is already running.")
            if len(self.pending) >= 16:
                raise Busy("The queue is full. Wait or remove a batch.")

    def _start(self, state, task):
        self.cancelled.clear()
        self.status = state | {"state": "running", "phase": "preparing", "started": time.monotonic()}
        self.pool.submit(self._work, task)

    def _phase(self, phase):
        with self.lock:
            self.engine.check()
            self.status["phase"] = phase

    def _generate(self, job, info, pic, resume):
        if job.directory.resolve() != job.directory:
            raise ValueError("The output folder contains a link.")
        source_hash = self.gallery.archive(pic)[1] if pic else None
        continuation = None
        if resume:
            old, record = resume
            if source_hash != record.get("reference_hash") or (
                job.mask and digest(job.mask) != record.get("mask_hash")
            ):
                raise ValueError("The source or mask changed. Replay the batch to start over.")
            continuation = record["batch"], self.gallery.resume_offset(old, record)
        metrics = {}

        def progress(done, chunk):
            with self.lock:
                self.status.update(completed=done, chunk=chunk, retries=metrics.get("retries", 0))
                if chunk:
                    self._phase("generating")

        try:
            records = run_job(
                job,
                self.binary,
                self.weights,
                execute=lambda args: self.engine.execute(args, job, measurements=metrics),
                reference_hash=source_hash,
                prepared=self.prepared,
                web_info=info,
                resume=continuation,
                metrics=metrics,
                progress=progress,
                before_save=lambda: self._phase("saving"),
            )
        finally:
            with self.lock:
                self.status.update(metrics)
        first = records[int(job.reference is not None)][1]
        return {"state": "done", "first": Picture.from_path(first, "generated").key}

    def _remember(self, state):
        self.history[state["id"]] = state
        if len(self.history) > 40:
            self.history.pop(next(iter(self.history)))

    def _work(self, task):
        try:
            result = task()
        except CancelledError:
            self.engine.close()
            result = {"state": "cancelled"}
        except Exception as exc:
            self.engine.close()
            result = {"state": "error", "message": str(exc)}
        with self.lock:
            self.status.update(result)
            self.status["elapsed"] = round(time.monotonic() - self.status.pop("started"), 1)
            self.status.pop("phase", None)
            self._remember(self.status)
            if self.pending and not self.closing:
                self._start(*self.pending.pop(next(iter(self.pending))))

    def cancel(self, uid):
        uid = text(uid, 10)
        with self.lock:
            if uid in self.pending:
                state, _ = self.pending.pop(uid)
                self._remember(state | {"state": "cancelled"})
            elif (
                uid == self.status.get("id")
                and self.status["state"] == "running"
                and self.status["phase"] != "saving"
            ):
                self.status["phase"] = "cancelling"
                self.cancelled.set()
            return self.progress(uid)

    def unload(self):
        with self.lock:
            if self.status["state"] == "running":
                raise Busy("Cancel or finish the active batch before unloading.")
            self.engine.close()
            self.prepared = PreparedReference()
            return self.engine.status()

    def close(self):
        with self.lock:
            self.closing = True
            self.pending.clear()
            self.cancelled.set()
        self.pool.shutdown()
        self.engine.close()
