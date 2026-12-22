"""Paint a part of the model a second time, large, so that a face gets more than a few pixels.

A close-up is (x, y, z, size): the cube of half-width `size` around a point of the model.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .finish import texels

# In the painter's camera the cube spans 1.0 of the 1.2 wide frame.
FRAME = 1.2


def cut(points, faces, closeup):
    """The faces that lie entirely inside the cube."""
    center, size = np.asarray(closeup[:3]), closeup[3]
    inside = (np.abs(points - center) <= size).all(1)
    return faces[inside[faces].all(1)]


def fade(points, closeup):
    """1 in the middle of the cube, 0 before its cut edges."""
    away = np.abs(points - np.asarray(closeup[:3])).max(1) / closeup[3]
    t = np.clip((0.92 - away) / 0.22, 0, 1)
    return t * t * (3 - 2 * t)


def crop_reference(image, points, closeup, side=768):
    """The same part of the source picture, framed like the painter's front view.

    The picture shows the model from the front, so their outlines give the scale.
    """
    box = image.getchannel("A").point(lambda a: 255 * (a > 30)).getbbox()
    if box is None:
        raise ValueError("The reference image is fully transparent")
    low, high = points.min(0), points.max(0)
    scale = np.array([box[2] - box[0], box[3] - box[1]]) / (high - low)[:2]
    x = box[0] + (closeup[0] - low[0]) * scale[0]
    y = box[1] + (high[1] - closeup[1]) * scale[1]
    half = closeup[3] * scale
    region = (x - half[0], y - half[1], x + half[0], y + half[1])
    inner = round(side / FRAME)
    flat = Image.new("RGBA", image.size, "white")
    flat.alpha_composite(image)
    # Pad first: the part can reach over the border of the picture.
    pad = int(np.ceil(half.max())) + 2
    wide = Image.new("RGB", (image.width + 2 * pad, image.height + 2 * pad), "white")
    wide.paste(flat.convert("RGB"), (pad, pad))
    part = wide.resize((inner, inner), Image.Resampling.BICUBIC, box=tuple(v + pad for v in region))
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(part, ((side - inner) // 2,) * 2)
    return canvas


def blend(texture, detail, seen, points, faces, uv, closeup):
    """Fade the close-up into a complete texture."""
    from scipy.ndimage import distance_transform_edt

    texture = texture.copy()
    weight = fade(points, closeup)
    # The projection misses the outermost texels of a chart, which would show as a line.
    away, nearest = distance_transform_edt(~seen, return_indices=True)
    seen, detail = away <= 3, detail[tuple(nearest)]
    for (y, x), f, w in texels(uv, faces, len(texture)):
        share = ((weight[faces[f]] * w).sum(1) * seen[y, x])[:, None]
        texture[y, x] = texture[y, x] * (1 - share) + detail[y, x] * share
    return texture


def stamp(texture, strokes, points, faces, uv):
    """Paint ellipsoids of color on the model: x, y, z, three radii, red, green, blue, softness."""
    texture = texture.copy()
    for stroke in np.reshape(strokes, (-1, 10)):
        center, radii, color, soft = stroke[:3], stroke[3:6], stroke[6:9], max(stroke[9], 1e-3)
        corners = points[faces]
        near = ((corners.min(1) <= center + radii) & (corners.max(1) >= center - radii)).all(1)
        for (y, x), f, w in texels(uv, faces[near], len(texture)):
            place = np.einsum("ij,ijk->ik", w, points[faces[near][f]])
            away = np.linalg.norm((place - center) / radii, axis=1)
            share = np.clip((1 - away) / soft, 0, 1)[:, None]
            texture[y, x] = texture[y, x] * (1 - share) + color * share
    return texture


@contextmanager
def starting_from(pipe, pictures, skip):
    """Make the painter improve these pictures instead of inventing the colors.

    It adds noise to them and runs without its first `skip` of 10 steps. Alone, it confuses
    skin and hair when a cropped head fills the frame.
    """
    import torch

    solver, scheduler = pipe.solver, pipe.scheduler

    class Later:
        def __getitem__(self, index):
            return solver.ddim_timesteps[index][skip:]

    def noisy(*args):
        generator = next(a for a in args if isinstance(a, torch.Generator))
        images = np.stack([np.asarray(p, np.float32) for p in pictures]) / 255
        start = pipe.encode_images(torch.from_numpy(images).permute(0, 3, 1, 2)[None].cuda())[0]
        noise = torch.randn(start.shape, generator=generator, device=generator.device, dtype=start.dtype)
        noise = noise.to(start.device)
        return scheduler.add_noise(start, noise, scheduler.timesteps[:1])

    pipe.solver, pipe.prepare_latents = SimpleNamespace(ddim_timesteps=Later()), noisy
    try:
        yield
    finally:
        pipe.solver = solver
        del pipe.prepare_latents
