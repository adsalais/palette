"""Images in, one folder of finished files per source image out.

    assets/<image>/        asset.json, the textured GLB, the octree, the cut-out and a colored preview
    assets/.work/<build>/  record, log and intermediate files of an unfinished build

The mesh pipeline runs in a child process group. Its stages load one model at a time, and
matching outputs are reused, so running an unfinished build again continues where it stopped.
Finished images leave the work folder, which is deleted once it is empty.
"""

from concurrent.futures import CancelledError
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import threading

from ..images.gallery import MAX_TAGS, clean_tags, trash
from ..images.images import digest, file_for, opened, read_record, save_record, signature

MAX_IMAGES = 64
RESOLUTION = 512
# The painter draws six 512 px views. A 512 atlas loses part of them, 2048 adds nothing visible.
TEXTURE_SIZE = 1024
ASSET_NAME = re.compile(r"[^\W_](?:[\w .-]{0,78}[\w-])?")
BATCH = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".glb": "model/gltf-binary",
    ".ply": "application/octet-stream",
    ".npz": "application/octet-stream",
}
DEFAULTS = {
    "model": "2.0",
    "quant": "fp4",
    "steps": 30,
    "seed": 42,
    "remove_background": True,
    "texture": True,
    "max_faces": 60000,
    "ply": False,
}
CHOICES = {
    "model": ("mini", "2.0", "2.1"),
    "quant": ("fp4", "fp8"),
}
RANGES = {"steps": (1, 200), "seed": (0, 2**32 - 1), "max_faces": (1000, 1000000)}


def check_options(data):
    if not isinstance(data, dict) or data.keys() - DEFAULTS.keys():
        raise ValueError("Unknown 3D option.")
    result = DEFAULTS | data
    for key, value in result.items():
        if key in CHOICES:
            valid = type(value) is type(DEFAULTS[key]) and value in CHOICES[key]
        elif key in RANGES:
            low, high = RANGES[key]
            valid = type(value) is int and low <= value <= high
        else:
            valid = type(value) is bool
        if not valid:
            raise ValueError(f"Invalid 3D option: {key.replace('_', ' ')}.")
    return result


def quant(options):
    return "fp16" if options["model"] == "mini" else options["quant"]


def command(folder, options):
    result = [sys.executable, "-m", "palette.mesh", "run", str(folder / "images")]
    result += ["--output", str(folder), "--report", str(folder / "report.jsonl")]
    result += ["--model", options["model"], "--steps", str(options["steps"]), "--seed", str(options["seed"])]
    if options["model"] != "mini":
        result += ["--quant", options["quant"]]
    # Placement tuned for a 6 GB GPU: CPU image encoder, bounded decoder calls.
    result += ["--cpu-conditioner", "--chunk", "2048", "--offset-bits", "0"]
    # The paint stage renders the only preview, in color.
    result += ["--resolution", str(RESOLUTION), "--seed-grid", "128", "--preview", "0"]
    if options["remove_background"]:
        result.append("--remove-background")
    if options["ply"]:
        result.append("--mesh")
    if options["texture"]:
        result += ["--texture", "--size", str(TEXTURE_SIZE)]
        result += ["--max-faces", str(options["max_faces"])]
    return result


def readiness():
    """Explain missing setup without importing PyTorch into the web process."""
    from importlib.util import find_spec

    from ..mesh.models import VENDOR

    shape = texture = None
    if not find_spec("torch") or not find_spec("diffusers"):
        shape = "Run ./install.sh to add the 3D dependencies."
    elif not (VENDOR / "Hunyuan3D-2").is_dir():
        shape = "Run ./install.sh to fetch the 3D sources."
    if not find_spec("custom_rasterizer_kernel"):
        texture = "Run ./install.sh to build the texture rasterizer."
    return {"shape": shape, "texture": shape or texture}


@lru_cache(maxsize=4096)
def glb_triangles(path, stamp):
    """Count triangles from the GLB header without reading its buffers."""
    try:
        with path.open("rb") as file:
            magic, _, _, length, kind = struct.unpack("<4sIIII", file.read(20))
            if magic != b"glTF" or kind != 0x4E4F534A or length > 2**24:
                return None
            data = json.loads(file.read(length))
        return sum(
            data["accessors"][part["indices"]]["count"] // 3
            for mesh in data["meshes"]
            for part in mesh["primitives"]
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        return None


def outcome(rows, options, total):
    """Summarize the stage report. Failed items leave the later stages."""
    done = {"encode": set(), "octree": set(), "texture": set()}
    failed = {key: set() for key in done}
    for row in rows:
        stage, item = row.get("stage"), str(row.get("item"))
        key = {"encode": "encode", "decode": "octree", "paint": "texture"}.get(stage)
        if not key or (stage == "decode" and row.get("resolution") != RESOLUTION):
            continue
        (failed if row.get("status") == "error" else done)[key].add(item)
    order = ["encode", "octree"] + ["texture"] * options["texture"]
    expected, steps = total, 0
    current = None
    for key in order:
        finished = len(done[key]) + len(failed[key])
        steps += min(1, finished / expected) if expected else 1
        if current is None and finished < expected:
            current = key, min(finished + 1, expected), expected
        if key in ("encode", "octree"):
            expected -= len(failed[key])
    return {
        "completed": len(done[order[-1]]),
        "fraction": round(steps / len(order), 3),
        "stage": current[0] if current else order[-1],
        "position": f"{current[1]}/{current[2]}" if current else "",
    }


def report(path):
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # The last line may still be in progress.
            if isinstance(row, dict):
                rows.append(row)
    except OSError:
        pass
    return rows


def stop_group(process):
    """The pipeline starts one worker per stage. Stop them together."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue
    process.wait()


def entry(path):
    """Describe one file for the interface. The version busts the browser cache."""
    try:
        stat = path.lstat()
    except OSError:
        return None
    return {"path": path.name, "size": stat.st_size, "version": stat.st_mtime_ns}


def filenames(name, suffix=".png"):
    """Files of an asset are named after its folder, so they stay recognizable once copied elsewhere."""
    return {
        "octree": f"{name}.svo.npz",
        "textured": f"{name}.glb",
        "ply": f"{name}.ply",
        "image": f"{name}{suffix}",
        "preview": f"{name}-preview.png",
    }


class Batches:
    def __init__(self, root, source_tags=None):
        self.root = root
        self.work = root / ".work"
        # Current tags of the source image. Tags can change while its build is running.
        self.source_tags = source_tags or (lambda item: item["tags"])
        self.lock = threading.RLock()

    # Unfinished builds

    def folder(self, key):
        if not isinstance(key, str) or not BATCH.fullmatch(key):
            raise ValueError("Invalid 3D build.")
        path = self.work / key
        if path.resolve() != path or not (path / "batch.json").is_file():
            raise ValueError("This 3D build is unavailable. Refresh and try again.")
        return path

    def record(self, key):
        data = read_record(self.folder(key) / "batch.json")
        try:
            options = check_options(data["options"])
            items = [
                {k: str(i[k]) for k in ("file", "name", "sha256", "picture")} | {"tags": clean_tags(i["tags"])}
                for i in data["items"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("The record of this 3D build is damaged.") from exc
        return data | {"options": options, "items": items}

    def create(self, pictures, options, describe=lambda pic: ("", [])):
        """Copy the images into a new work folder. `describe` returns a picture's tag key and tags."""
        options = check_options(options)
        if not 1 <= len(pictures) <= MAX_IMAGES:
            raise ValueError(f"Choose between 1 and {MAX_IMAGES} images.")
        now = datetime.now(timezone.utc)
        key = now.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        folder = self.work / key
        (folder / "images").mkdir(parents=True)
        try:
            items, used = [], set()
            for pic in pictures:
                with opened(pic.path, stamp=pic.stamp, decode=True):
                    pass
                # Outputs are named after the image, without its extension.
                stem, n = pic.path.stem, 1
                while stem.casefold() in used:
                    n += 1
                    stem = f"{pic.path.stem}-{n}"
                used.add(stem.casefold())
                dest = folder / "images" / (stem + pic.path.suffix.lower())
                with file_for(pic.path, pic.stamp) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)
                picture, tags = describe(pic)
                items.append(
                    {"file": dest.name, "name": pic.path.name, "sha256": digest(dest), "picture": picture, "tags": tags}
                )
            save_record(
                folder / "batch.json",
                {"version": 2, "created": now.isoformat(), "options": options, "items": items},
            )
        except BaseException:
            shutil.rmtree(folder)
            raise
        return key

    def finish(self, key, **result):
        path = self.folder(key) / "batch.json"
        save_record(path, read_record(path) | result)

    def run(self, key, cancelled, progress):
        """Run or continue a build. Raises CancelledError after stopping every stage worker."""
        folder, record = self.folder(key), self.record(key)
        options, total = record["options"], len(record["items"])
        rows = folder / "report.jsonl"
        rows.unlink(missing_ok=True)
        env = os.environ | {"PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with (folder / "log.txt").open("wb") as log:
            process = subprocess.Popen(
                command(folder, options),
                cwd=folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while process.poll() is None:
                    progress(outcome(report(rows), options, total))
                    if cancelled.wait(0.5):
                        raise CancelledError()
            except BaseException:
                stop_group(process)
                if self.collect(key):
                    self.finish(key, state="cancelled", message=None)
                raise
        progress(outcome(report(rows), options, total))
        remaining = self.collect(key)
        complete = total - len(remaining)
        if not remaining:
            return {"state": "done", "completed": complete, "message": None}
        message = self.explain(folder, process.returncode)
        started = any(self.outputs(folder, options, item)["octree"] for item in remaining)
        state = "partial" if complete or started else "error"
        self.finish(key, state=state, message=message)
        return {"state": state, "completed": complete, "message": message}

    @staticmethod
    def explain(folder, code):
        lines = (folder / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
        text = "\n".join(lines[-400:])
        if code and code < 0 or "signal 9" in text:
            return "A stage was killed, usually because RAM ran out. Close other programs and choose Continue."
        if re.search(r"out of memory", text, re.I):
            return "The GPU ran out of memory. Close other GPU programs or choose smaller settings, then continue."
        errors = [row for row in report(folder / "report.jsonl") if row.get("status") == "error"]
        if errors:
            return str(errors[0].get("error"))[:400]
        last = next((line for line in reversed(lines) if line.startswith("palette mesh:")), "")
        return last.removeprefix("palette mesh: ")[:400] or f"The pipeline stopped (exit {code}). Open the log."

    def outputs(self, folder, options, item):
        """Paths of everything worth keeping for one image. Missing files are None or left out."""
        stem = Path(item["file"]).stem
        name = f"{stem}.{quant(options)}"
        base = folder / options["model"] / str(RESOLUTION)

        def found(path):
            return path if path.is_file() else None

        painted = f"{name}.paint-{TEXTURE_SIZE}"
        return {
            "octree": found(base / f"{name}.svo.npz"),
            "textured": found(base / f"{painted}.glb") if options["texture"] else None,
            "preview": found(base / f"{name}.png") if options["texture"] else None,
            "ply": found(base / f"{name}.ply") if options["ply"] else None,
            "image": found(folder / "cutouts" / f"{stem}.png") or found(folder / "images" / item["file"]),
        }

    def collect(self, key):
        """Move finished images to their own folders and return the items still to build."""
        folder, record = self.folder(key), self.record(key)
        options, remaining = record["options"], list(record["items"])
        for item in record["items"]:
            files = self.outputs(folder, options, item)
            wanted = ["octree"] + ["textured", "preview"] * options["texture"] + ["ply"] * options["ply"]
            if not all(files[kind] for kind in wanted):
                continue
            with self.lock:
                self.publish(folder, options, item, files)
            # Without its image, Continue leaves this item alone.
            remaining.remove(item)
            save_record(folder / "batch.json", read_record(folder / "batch.json") | {"items": remaining})
            (folder / "images" / item["file"]).unlink(missing_ok=True)
        if not remaining:
            shutil.rmtree(folder)
        return remaining

    def publish(self, folder, options, item, files):
        """One folder per source image. Building the same image again replaces its asset."""
        stem, tags = Path(item["name"]).stem, self.source_tags(item)
        old = next((name for name, sha, _ in self.index() if sha == item["sha256"]), None)
        if old:
            # The new asset takes over what was added to the old one.
            tags = sorted({*tags, *read_record(self.root / old / "asset.json")["tags"]})[:MAX_TAGS]
        name, n = old or stem, 1
        while not old and (self.root / name).exists():
            n += 1
            name = f"{stem}-{n}"
        dest = self.root / name
        names = filenames(name, files["image"].suffix if files["image"] else "")
        moves = {names[k]: files[k] for k in names if files[k]}
        saved = {k: names[k] for k in names if files[k]}
        # The outputs stay in the build until the asset is complete, so a full disk loses nothing.
        staging = folder / "finished"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        for filename, path in moves.items():
            try:
                os.link(path, staging / filename)
            except OSError:
                shutil.copyfile(path, staging / filename)
        save_record(
            staging / "asset.json",
            {
                "version": 1,
                "created": datetime.now(timezone.utc).isoformat(),
                "source": {"name": item["name"], "sha256": item["sha256"]},
                "tags": tags,
                "options": options,
                "files": saved,
            },
        )
        if old:
            try:
                trash([dest])
            except (OSError, ValueError, subprocess.SubprocessError):
                # No trash on this disk. Set the old asset aside instead of deleting it.
                aside = self.root / f".replaced-{name}-{secrets.token_hex(3)}"
                dest.rename(aside)
        staging.rename(dest)
        for path in moves.values():
            path.unlink(missing_ok=True)

    def builds(self, active):
        """Unfinished work, newest first. `active` maps build keys to their queue state."""
        result = []
        names = [p.name for p in self.work.iterdir()] if self.work.is_dir() else []
        for key in sorted(filter(BATCH.fullmatch, names), reverse=True):
            try:
                folder, record = self.folder(key), self.record(key)
            except ValueError as exc:
                if (self.work / key / "batch.json").is_file():
                    result.append({"id": key, "state": "error", "message": str(exc), "items": [], "options": None})
                continue
            result.append(
                {
                    "id": key,
                    "created": record.get("created"),
                    # Without a live job or an outcome, the studio closed while this build was running.
                    "state": active.get(key) or record.get("state") or "stopped",
                    "message": None if key in active else record.get("message"),
                    "options": record["options"],
                    "items": [item["name"] for item in record["items"]],
                    "log": (folder / "log.txt").is_file(),
                }
            )
        return result

    def log(self, key):
        path = self.folder(key) / "log.txt"
        if not path.is_file() or path.is_symlink():
            raise ValueError("This build has no log yet.")
        return path

    def discard(self, key):
        """Delete the intermediate files of a build. Its source images live elsewhere."""
        shutil.rmtree(self.folder(key))

    # Finished assets

    def asset(self, name):
        if not isinstance(name, str) or not name or name.startswith(".") or "/" in name or "\0" in name:
            raise ValueError("Invalid 3D asset.")
        path = self.root / name
        if path.resolve() != path or not (path / "asset.json").is_file():
            raise ValueError("This 3D asset is unavailable. Refresh and try again.")
        return path

    @staticmethod
    def source(folder):
        source = (read_record(folder / "asset.json") or {}).get("source")
        return source.get("sha256") if isinstance(source, dict) else None

    def describe(self, name):
        folder = self.asset(name)
        data = read_record(folder / "asset.json")
        try:
            files = data["files"]

            def file(kind):
                value = files.get(kind)
                return entry(folder / value) if value and Path(value).name == value else None

            result = {k: file(k) for k in ("octree", "textured", "ply", "image", "preview")}
            result |= {
                "id": name,
                "created": str(data["created"]),
                "source": str(data["source"]["name"]),
                "tags": clean_tags(data["tags"]),
            }
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("The record of this 3D asset is damaged.") from exc
        if textured := result["textured"]:
            path = folder / textured["path"]
            textured["triangles"] = glb_triangles(path, signature(path.stat()))
        return result

    def list(self):
        """Finished assets, newest first. Other folders are ignored."""
        result = []
        for path in self.root.iterdir() if self.root.is_dir() else ():
            try:
                result.append(self.describe(path.name))
            except (OSError, ValueError):
                continue
        return sorted(result, key=lambda asset: (asset["created"], asset["id"]), reverse=True)

    def pending(self):
        """SHA-256 of every image in an unfinished build."""
        result = set()
        for path in self.work.iterdir() if self.work.is_dir() else ():
            try:
                result.update(item["sha256"] for item in self.record(path.name)["items"])
            except (OSError, ValueError):
                continue
        return result

    def index(self):
        """Name, source SHA-256 and tags of every asset without inspecting its files."""
        result = []
        for path in self.root.iterdir() if self.root.is_dir() else ():
            try:
                data = read_record(self.asset(path.name) / "asset.json")
                result.append((path.name, data["source"]["sha256"], clean_tags(data["tags"])))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return result

    def tag(self, name, tags):
        tags = clean_tags(tags)
        with self.lock:
            path = self.asset(name) / "asset.json"
            save_record(path, read_record(path) | {"tags": tags})
        return tags

    def rename(self, name, new):
        """Rename an asset with its folder and files. Building its image again keeps the new name."""
        new = " ".join(new.split()) if isinstance(new, str) else ""
        if not ASSET_NAME.fullmatch(new):
            raise ValueError("Use up to 80 letters, digits, spaces, dots, dashes or underscores, starting with a letter or digit.")
        with self.lock:
            folder = self.asset(name)
            if new == name:
                return new
            if (self.root / new).exists():
                raise ValueError(f"There is already a 3D asset named {new}.")
            record = read_record(folder / "asset.json")
            files = {k: v for k, v in record["files"].items() if v and Path(v).name == v and (folder / v).is_file()}
            wanted = filenames(new, Path(files.get("image", "")).suffix)
            moves = {files[k]: wanted[k] for k in files if k in wanted and files[k] != wanted[k]}
            linked = []
            # Both names exist until the record is saved, so an interruption leaves a working asset.
            try:
                for old, target in moves.items():
                    os.link(folder / old, folder / target)
                    linked.append(folder / target)
                save_record(folder / "asset.json", record | {"files": files | {k: wanted[k] for k in files if k in wanted}})
            except BaseException as exc:
                for path in linked:
                    path.unlink(missing_ok=True)
                if isinstance(exc, FileExistsError):
                    raise ValueError(f"The folder already contains {Path(exc.filename2).name}.") from exc
                raise
            for old in moves:
                (folder / old).unlink(missing_ok=True)
            folder.rename(self.root / new)
        return new

    def file(self, name, filename):
        folder = self.asset(name)
        path = folder / filename
        mime = MIME.get(path.suffix.lower())
        if not mime or path.resolve() != path or path.parent != folder or not path.is_file():
            raise ValueError("File unavailable. Refresh and try again.")
        return path, mime

    def delete(self, name):
        with self.lock:
            trash([self.asset(name)])
