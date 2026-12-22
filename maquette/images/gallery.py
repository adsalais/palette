"""Filesystem catalog. Only expose selected folders and immutable edit originals."""

from collections import Counter
from dataclasses import dataclass
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

from .images import (
    FORMATS,
    digest,
    file_for,
    read_record,
    save_record,
    signature,
    staged,
)
from .models import MODELS
from .workflow import PROFILES, SIZES

HASH = re.compile("[0-9a-f]{64}")
GROUPS = ("generated", "input")
TAG = re.compile(r"\w[\w .-]{0,31}")
MAX_TAGS = 16


def clean_tag(value):
    tag = " ".join(value.split()).lower() if isinstance(value, str) else ""
    if not TAG.fullmatch(tag):
        raise ValueError("A tag has up to 32 letters, numbers, spaces, dots, dashes or underscores.")
    return tag


def clean_tags(values):
    if not isinstance(values, list) or len(values) > MAX_TAGS:
        raise ValueError(f"Use at most {MAX_TAGS} tags per image.")
    return sorted({clean_tag(value) for value in values})


def trash(paths):
    """Move files to the desktop trash, so a mistaken delete can be restored from the file manager."""
    if not shutil.which("gio"):
        raise ValueError("Deleting needs the gio command (GLib) to move files to the trash.")
    result = subprocess.run(
        ["gio", "trash", "--", *map(str, paths)], capture_output=True, text=True, errors="replace", timeout=30
    )
    if result.returncode:
        raise ValueError("Could not move the image to the trash. " + result.stderr.strip())


class Tags:
    """Labels and stars per image file in one JSON record, keyed by the path inside its gallery root.
    Image files stay untouched. Renaming or moving a file outside the studio drops its tags."""

    def __init__(self, path, roots):
        self.path = path
        self.roots = roots
        self.data = {}
        self.stars = None  # None until this workspace has saved stars.
        self.broken = False
        self.lock = threading.Lock()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            entries = raw["tags"] if isinstance(raw, dict) and isinstance(raw.get("tags"), dict) else None
            if entries is None:
                raise ValueError("unexpected structure")
            for key, tags in entries.items():
                try:
                    if isinstance(key, str) and (tags := clean_tags(tags)):
                        self.data[key] = tags
                except ValueError:
                    continue
            if isinstance(raw.get("stars"), list):
                self.stars = {key for key in raw["stars"] if isinstance(key, str)}
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            # Never overwrite a file we could not read: that would erase every tag.
            self.broken = True
            print(f"Tags unavailable, fix or remove {path}: {exc}", file=sys.stderr)

    def key(self, group, path):
        root = self.roots.get(group)
        if root is None or not path.is_relative_to(root):
            return None
        return group + "/" + path.relative_to(root).as_posix()

    def get(self, pic):
        return self.data.get(self.key(pic.group, pic.path), [])

    def set(self, pic, values):
        key = self.key(pic.group, pic.path)
        if key is None:
            raise ValueError("This image cannot be tagged.")
        tags = clean_tags(values)
        self.update({key: tags})
        return tags

    def retag(self, pics, add, remove):
        """Add and remove tags on several images in one write. Returns the new tags by picture key."""
        add, remove = set(clean_tags(add)), set(clean_tags(remove))
        changes, result = {}, {}
        for pic in pics:
            key = self.key(pic.group, pic.path)
            if key is None:
                raise ValueError("This image cannot be tagged.")
            tags = sorted((set(self.data.get(key, [])) | add) - remove)
            if len(tags) > MAX_TAGS:
                raise ValueError(f"{pic.path.name} would have more than {MAX_TAGS} tags.")
            changes[key] = result[pic.key] = tags
        self.update(changes)
        return result

    def starred(self, pic):
        return self.key(pic.group, pic.path) in (self.stars or ())

    def star(self, pics, on):
        keys = {self.key(pic.group, pic.path) for pic in pics}
        if None in keys:
            raise ValueError("This image cannot be starred.")
        stars = self.stars or set()
        self.update({}, stars | keys if on else stars - keys)

    def forget(self, pic):
        key = self.key(pic.group, pic.path)
        if self.get(pic) or self.starred(pic):
            self.update({key: []}, (self.stars or set()) - {key})

    def update(self, changes, stars=None):
        if self.broken:
            raise ValueError(f"Tags are unavailable. Fix or remove {self.path} and restart the studio.")
        with self.lock:
            data = dict(self.data)
            for key, tags in changes.items():
                if key is None:
                    continue
                if tags:
                    data[key] = tags
                else:
                    data.pop(key, None)
            stars = self.stars if stars is None else stars
            record = {"version": 1, "tags": data}
            save_record(self.path, record if stars is None else record | {"stars": sorted(stars)})
            self.data, self.stars = data, stars


def child(root: Path, folder: str) -> Path:
    if folder and (folder.startswith(".") or "/" in folder or "\\" in folder):
        raise ValueError("Choose a single folder name, without slashes or leading dots.")
    path = root / folder
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Linked folders are not supported.")
    if path.exists() and not path.is_dir():
        raise ValueError("That name is already in use by a file.")
    return path


def private(root, name):
    path = root / name
    if path.resolve() != path:
        raise ValueError("Linked folders are not supported.")
    path.mkdir(exist_ok=True)
    return path


def identifier(value):
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise ValueError("Invalid asset ID.")
    return value


def metadata(path):
    data = read_record(path.with_suffix(".json"))
    if not data:
        return {}
    for key in (
        "seed",
        "count",
        "size",
        "batch_index",
        "call_count",
        "call_index",
        "call_seed",
        "chunk_size",
        "steps",
        "threads",
        "reference_size",
    ):
        if data.get(key) is not None and (type(data[key]) is not int or not 0 <= data[key] < 2**63):
            return {}
    for key in (
        "seconds_for_batch",
        "engine_peak_mib",
        "gpu0_peak_mib",
        "cfg",
        "vram_gib",
        "ram_gib",
        "effective_ram_gib",
    ):
        if key in data and (type(data[key]) not in (int, float) or not 0 <= data[key] < 2**63):
            return {}
    for key in ("prompt", "batch", "model", "profile", "reference", "cache", "mask", "kind"):
        if data.get(key) is not None and not isinstance(data[key], str):
            return {}
    for key in ("image_hash", "reference_hash", "mask_hash"):
        if data.get(key) is not None and (not isinstance(data[key], str) or not HASH.fullmatch(data[key])):
            return {}
    for key in ("tile_vae", "measure", "sequential", "cache_enabled", "low_ram", "auto_split"):
        if key in data and type(data[key]) is not bool:
            return {}
    web = data.get("web", {})
    if not isinstance(web, dict) or any(not isinstance(web.get(k, ""), str) for k in ("system", "prompt")):
        return {}
    if data.get("model", "klein-q4") not in MODELS or data.get("profile", "balanced") not in PROFILES:
        return {}
    return data


@dataclass(frozen=True)
class Picture:
    path: Path
    group: str
    stamp: tuple
    key: str

    @classmethod
    def from_path(cls, path, group, file_stat=None):
        stamp = signature(file_stat or path.stat())
        key = hashlib.sha256(os.fsencode(str(path) + repr(stamp))).hexdigest()[:24]
        return cls(path, group, stamp, key)

    def basic(self):
        return {
            "id": self.key,
            "group": self.group,
            "name": self.path.name,
        }


@lru_cache(maxsize=16384)
def batch_order(path, stamp):
    # Retain just two sort keys for large libraries. The full record cache is bounded separately.
    info = metadata(path)
    return info.get("batch"), info.get("batch_index") or 0


@lru_cache(maxsize=8192)
def known_digest(path, stamp):
    return digest(path, stamp)


def pictures(root, group):
    # Directory entries already know their file type on most local filesystems.
    if not root.is_dir():
        return
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name.startswith(".") or entry.is_symlink():
                continue
            if group == "generated":
                if entry.is_dir(follow_symlinks=False):
                    yield from pictures(Path(entry.path), group)
                    continue
                if not entry.name.endswith(".png") or re.fullmatch(r"review(?:-v\d+)?\.png", entry.name):
                    continue
            elif os.path.splitext(entry.name)[1].lower() not in FORMATS:
                continue
            if entry.is_file(follow_symlinks=False):
                try:
                    yield Picture.from_path(Path(entry.path), group, entry.stat(follow_symlinks=False))
                except OSError:
                    continue


class Gallery:
    def __init__(self, output, roots=None):
        self.sources = private(output, ".sources")
        self.masks = private(output, ".masks")
        self.tags = Tags(output / ".refgen-tags.json", roots or {"generated": output})
        self.lock = threading.RLock()
        self.index = {}
        self.paths = {}

    def archive(self, pic):
        key = known_digest(pic.path, pic.stamp)
        dest = self.sources / (key + pic.path.suffix.lower())
        if not dest.exists():
            with staged(self.sources) as tmp:
                with file_for(pic.path, pic.stamp) as stream, tmp.open("wb") as target:
                    shutil.copyfileobj(stream, target)
                if digest(tmp) != key:
                    raise ValueError("Source changed during import.")
                try:
                    os.link(tmp, dest)
                except FileExistsError:
                    pass
        if known_digest(dest, signature(dest.stat())) != key:
            raise ValueError("Archived source changed.")
        return dest, key

    def original(self, info):
        key = info.get("reference_hash")
        ref = info.get("reference")
        if not key:
            return None
        current = self.paths.get(ref)
        if current:
            try:
                if known_digest(current.path, current.stamp) == key:
                    return current
            except (OSError, ValueError):
                pass
        for ext in FORMATS:
            path = self.sources / (identifier(key) + ext)
            if path.is_file() and path.resolve() == path:
                try:
                    pic = Picture.from_path(path, "archive")
                    if known_digest(path, pic.stamp) == key:
                        self.index[pic.key] = pic
                        return pic
                except (ValueError, OSError):
                    continue
        return None

    def picture(self, key, folders):
        with self.lock:
            pic = self.index.get(key)
            if pic:
                root = self.sources if pic.group == "archive" else folders[pic.group]
                if (
                    pic.path.resolve() == pic.path
                    and pic.path.parent.is_relative_to(root)
                    and (pic.group == "generated" or pic.path.parent == root)
                    and pic.path.is_file()
                    and Picture.from_path(pic.path, pic.group) == pic
                ):
                    return pic
        raise ValueError("Image changed or unavailable. Refresh the gallery.")

    def delete(self, pic):
        if pic.group not in GROUPS:
            raise ValueError("Choose a generated or input image.")
        files = [pic.path]
        if pic.group == "generated":
            record = pic.path.with_suffix(".json")
            if record.is_file() and not record.is_symlink():
                files.append(record)
        trash(files)
        self.index.pop(pic.key, None)
        self.paths.pop(str(pic.path), None)
        try:
            self.tags.forget(pic)
        except (OSError, ValueError):
            pass  # The file is gone. A stale tag entry is harmless.

    def describe(self, pic):
        data = pic.basic() | {"tags": self.tags.get(pic), "starred": self.tags.starred(pic)}
        if pic.group != "generated":
            return data
        info = metadata(pic.path)
        if not info:
            data["warning"] = "Missing or invalid job record. Replay unavailable."
            return data
        web = info.get("web", {})
        for k in (
            "model",
            "size",
            "count",
            "batch_index",
            "batch",
            "seed",
            "profile",
            "seconds_for_batch",
            "engine_peak_mib",
            "gpu0_peak_mib",
            "cache",
            "sequential",
            "call_seed",
            "call_count",
            "call_index",
            "chunk_size",
            "auto_split",
            "low_ram",
            "effective_ram_gib",
        ):
            if k in info:
                data[k] = info[k]
        data.update(
            prompt=web.get("prompt", info.get("prompt", "")),
            system=web.get("system", ""),
            kind="edit" if info.get("reference") or info.get("kind") == "edit" else "create",
            masked=bool(info.get("mask")),
            reference=None,
        )
        if data["kind"] == "edit":
            original = self.original(info)
            if original:
                data["reference"] = original.key
                data["original"] = original.basic()
                if original.group == "archive":
                    data["warning"] = "Using the archived original. The live source changed or moved."
            else:
                data["warning"] = (
                    "Original unavailable or unverified. Drop the exact original to relink by hash."
                )
        if info.get("batch"):
            reason = None
            if info.get("size") not in SIZES or (info.get("seed") or 0) > 2**32 - 1:
                reason = "This CLI size or seed is outside the studio range."
            elif data["kind"] == "edit" and not data["reference"]:
                reason = "The original image is unavailable."
            elif info.get("mask"):
                mask = self.masks / (str(info.get("mask_hash")) + ".png")
                try:
                    if (
                        not info.get("mask_hash")
                        or known_digest(mask, signature(mask.stat())) != info["mask_hash"]
                    ):
                        reason = "The saved mask is unavailable."
                except (ValueError, OSError):
                    reason = "The saved mask is unavailable."
            if not info.get("image_hash"):
                reason = "The saved image identity is unavailable."
            if reason:
                data["replay_problem"] = reason
        return data

    def resume_offset(self, pic, info):
        """Recheck the prefix when queued work actually starts."""
        indices = set()
        for candidate in pictures(pic.path.parent, "generated"):
            record = metadata(candidate.path)
            if record.get("batch") != info["batch"]:
                continue
            index = record.get("batch_index")
            if (
                index is None
                or index in indices
                or any(
                    record.get(k) != info.get(k)
                    for k in ("count", "seed", "model", "size", "prompt", "mask_hash", "reference_hash")
                )
                or known_digest(candidate.path, candidate.stamp) != record.get("image_hash")
            ):
                raise ValueError("This batch changed. Replay it to start over.")
            indices.add(index)
        if not indices or indices != set(range(len(indices))) or len(indices) >= info["count"]:
            raise ValueError("No uninterrupted partial batch to resume.")
        return len(indices)

    def starred(self):
        """Starred pictures of the last scan, newest first."""
        with self.lock:
            pics = [p for p in self.index.values() if p.group in GROUPS and self.tags.starred(p)]
        return sorted(pics, key=lambda p: -p.stamp[3])

    def scan(self, folders, group, offset, limit, tag=None, starred=False):
        if group and group not in GROUPS:
            raise ValueError("Unknown gallery.")
        if offset < 0 or (limit is not None and not 1 <= limit <= 100):
            raise ValueError("Invalid page.")
        tag = clean_tag(tag) if tag else None
        with self.lock:
            entries = []
            order = {}
            batches = Counter()
            counts = Counter()
            labels = Counter()
            for source, root in folders.items():
                for pic in pictures(root, source):
                    tags = self.tags.get(pic)
                    labels.update(tags)
                    if not tag or tag in tags:
                        counts[source] += 1
                        counts["starred"] += self.tags.starred(pic)
                    batch, index = pic.key, 0
                    if source == "generated" and group in (None, "generated"):
                        try:
                            record = pic.path.with_suffix(".json").lstat()
                            batch, index = batch_order(pic.path, signature(record))
                            batch = batch or pic.key
                        except OSError:
                            pass
                    batches[batch] += 1
                    order[batch] = max(order.get(batch, 0), pic.stamp[3])
                    entries.append((pic, source, index, batch, tags))
            archives = {k: p for k, p in self.index.items() if p.group == "archive"}
            self.index = archives | {p.key: p for p, *_ in entries}
            self.paths = {str(p.path): p for p, *_ in entries}
            filtered = [
                entry
                for entry in entries
                if (not group or group == entry[1]) and (not tag or tag in entry[4])
                and (not starred or self.tags.starred(entry[0]))
            ]
            filtered.sort(key=lambda e: (-order[e[3]], e[3], e[2]))
            items = []
            for pic, *_ in filtered[offset : offset + limit if limit else None]:
                item = self.describe(pic)
                if (
                    item.get("call_count")
                    and item.get("batch")
                    and batches[item["batch"]] < (item.get("count") or 1)
                ):
                    item["remaining"] = item["count"] - batches[item["batch"]]
                items.append(item)
            return {
                "items": items,
                "counts": dict(counts),
                "total": len(filtered),
                "tags": [{"name": k, "count": n} for k, n in sorted(labels.items())],
                "tag": tag,
            }
