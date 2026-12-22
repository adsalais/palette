"""Lossless sparse branch encoding and optional compact surface attributes."""

from contextlib import contextmanager
from io import BytesIO

import numpy as np


def branches(codes, levels):
    """Emit mixed child masks and a uniform-sibling flag, breadth first."""
    if not len(codes):
        return dict(mixed=np.empty(0, np.uint8), full=np.empty(0, np.uint8))
    groups = []
    for parents, _ in levels:
        prefix = codes >> 3
        first = np.flatnonzero(np.r_[True, prefix[1:] != prefix[:-1]])
        children = np.uint8(1) << (codes & 7).astype(np.uint8)
        groups.append(np.bitwise_or.reduceat(children, first))
        codes = parents
    flags = np.concatenate([mask != 0 for _, mask in reversed(levels)])
    return dict(mixed=np.concatenate(groups[::-1]), full=np.packbits(flags, bitorder="little"))


def read_branches(n, mixed, full, count):
    """Recover Morton addresses from child slots. No serialized leaf positions."""
    if (
        mixed.dtype != np.uint8
        or mixed.ndim != 1
        or full.dtype != np.uint8
        or full.ndim != 1
        or len(full) != (len(mixed) + 7) // 8
        or (mixed == 0).any()
    ):
        raise ValueError("Invalid octree branches")
    if not count and not len(mixed):
        return np.empty(0, np.uint32), np.empty(0, np.uint8)
    flags = np.unpackbits(full, bitorder="little")
    if flags[len(mixed) :].any():
        raise ValueError("Invalid full-bit padding")
    codes = np.zeros(1, np.uint32)
    cursor = 0
    levels = []
    for _ in range((n - 1).bit_length()):
        end = cursor + len(codes)
        if end > len(mixed) or len(codes) > count:
            raise ValueError("Missing or excessive octree branches")
        slots = np.flatnonzero(np.unpackbits(mixed[cursor:end], bitorder="little")).astype(np.uint32)
        codes = (codes[slots >> 3] << 3) | (slots & 7)
        levels.append(flags[cursor:end])
        cursor = end
    if cursor != len(mixed) or len(codes) != count:
        raise ValueError("Inconsistent octree leaf count")
    return codes, np.concatenate(levels[::-1])


# The quick midpoint method uses only signs. All leaves with the same corner
# signs use the same local vertex, so a tiny lookup suffices.
def midpoint_table():
    corners = np.arange(8, dtype=np.uint8)
    xyz = (corners[:, None] >> np.arange(3)) & 1
    signs = (np.arange(256)[:, None] >> corners) & 1
    total = np.zeros((256, 3))
    count = np.zeros(256)
    for axis in (1, 2, 4):
        for i in corners[(corners & axis) == 0]:
            j = i | axis
            cut = signs[:, i] != signs[:, j]
            total[cut] += (xyz[i] + xyz[j]) * 0.5
            count += cut
    return np.rint(255 * total / np.maximum(count, 1)[:, None]).clip(1, 254).astype(np.uint8)


MIDPOINTS = midpoint_table()
# Endpoints stay inside the voxel, so adjacent vertices remain distinct.
SIX = np.rint((np.arange(256).clip(1, 254) - 1) * 63 / 253).astype(np.uint8)
EIGHT = np.rint(1 + np.arange(64) * 253 / 63).astype(np.uint8)


def pack_offsets(offsets, bits):
    if bits == 0:
        return {}
    if bits == 8:
        return dict(offset=offsets)
    if bits != 6:
        raise ValueError("Choose 0, 6 or 8 bits per offset axis")
    # Four consecutive 6-bit components fit in three bytes.
    flat = SIX[offsets.ravel()]
    a, b, c, d = np.pad(flat, (0, (-len(flat)) % 4)).reshape(-1, 4).T
    stream = np.column_stack((a | b << 6, b >> 2 | c << 4, c >> 4 | d << 2))
    return dict(offset=stream.ravel()[: (len(flat) * 6 + 7) // 8])


def read_offsets(data, masks, bits):
    if bits == 0:
        return MIDPOINTS[masks]
    values = data["offset"]
    if bits == 8 and values.dtype == np.uint8 and values.shape == (len(masks), 3):
        return values
    if bits != 6 or values.dtype != np.uint8 or values.shape != ((len(masks) * 18 + 7) // 8,):
        raise ValueError("Invalid vertex offsets")
    a, b, c = np.pad(values, (0, (-len(values)) % 3)).reshape(-1, 3).T
    flat = np.column_stack((a & 63, a >> 6 | (b & 15) << 2, b >> 4 | (c & 3) << 4, c >> 2)).ravel()
    return EIGHT[flat[: len(masks) * 3]].reshape(-1, 3)


def pack_rgb(rgb, rgb565=False):
    if rgb565:
        r, g, b = rgb.astype(np.uint16).T
        return dict(rgb565=(r >> 3) << 11 | (g >> 2) << 5 | b >> 3)
    # Quickly rule out photographic colors before sorting an entire large mesh.
    if len(rgb) > 512:
        sample = rgb[:: max(1, len(rgb) // 4096)]
        if len(np.unique(sample, axis=0)) <= 256:
            colors = rgb.astype(np.uint32) @ np.array([1, 256, 65536], np.uint32)
            palette, index = np.unique(colors, return_inverse=True)
            if len(palette) <= 256:
                table = (palette[:, None] >> np.array([0, 8, 16], np.uint32)).astype(np.uint8)
                return dict(palette=table, rgb=index.astype(np.uint8))
    return dict(rgb=rgb)


def read_rgb(data, count):
    if "rgb565" in data:
        words = data["rgb565"]
        if words.dtype != np.uint16 or words.shape != (count,):
            raise ValueError("Invalid RGB565 colors")
        r, g, b = words >> 11, (words >> 5) & 63, words & 31
        return np.column_stack((r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2)).astype(np.uint8)
    if "rgb" not in data:
        return None
    rgb = data["rgb"]
    if "palette" in data:
        palette = data["palette"]
        if (
            palette.ndim != 2
            or palette.shape[1] != 3
            or palette.dtype != np.uint8
            or rgb.shape != (count,)
            or rgb.dtype != np.uint8
            or (rgb >= len(palette)).any()
        ):
            raise ValueError("Invalid surface palette")
        rgb = palette[rgb]
    if rgb.shape != (count, 3) or rgb.dtype != np.uint8:
        raise ValueError("Invalid surface colors")
    return rgb


def zstd_module():
    try:
        from backports import zstd
    except ImportError as exc:
        raise RuntimeError(
            "Zstandard needs the storage extra. Add --extra storage to your uv sync command."
        ) from exc
    return zstd


def payload(arrays, compression):
    if compression == "deflate":
        return arrays
    level = {"zstd": 19, "zstd-fast": 3}[compression]
    with BytesIO() as buffer:
        np.savez(buffer, **arrays)
        compressed = zstd_module().compress(buffer.getbuffer(), level=level)
    return dict(payload=np.frombuffer(compressed, np.uint8))


@contextmanager
def open_payload(header, compression):
    if compression == "deflate":
        yield header
    elif compression in ("zstd", "zstd-fast"):
        raw = zstd_module().decompress(header["payload"])
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            yield data
    else:
        raise ValueError("Unknown compression")
