"""Optional separate batch texture stage using Hunyuan3D Paint 2.0 Turbo."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from . import storage
from .clean import clean
from .files import OCTREE, metadata, needs_export
from .metrics import measure, recover
from .models import VENDOR, digest
from .preview import render, render_textured
from .surface import Surface, chunks


PAINT_REPO = "tencent/Hunyuan3D-2"
DELIGHT = "hunyuan3d-delight-v2-0"
PAINT = "hunyuan3d-paint-v2-0-turbo"
# The painter was trained at 512 px. At 768 faces and ornaments come out much sharper;
# at 1024 the back starts to fall apart.
VIEW_SIZE = 768
# Of 10 painting steps, how many a close-up leaves out. More keeps more of the first paint.
CLOSEUP_SKIP = 5


def paint_weights(delight=False):
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            PAINT_REPO,
            allow_patterns=[f"{PAINT}/*"] + [f"{DELIGHT}/*"] * delight,
            # The multi-view model reads its .bin weights and has no image encoder.
            ignore_patterns=[f"{PAINT}/unet/*.safetensors", f"{PAINT}/image_encoder/*"],
        )
    )


def _paint_config(size, delight=False):
    """Resolve only the files the two texture models read, without loading either."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Paint requires CUDA and the compiled custom rasterizer.")
    vendor = str(VENDOR / "Hunyuan3D-2")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    from hy3dgen.texgen.pipelines import Hunyuan3DTexGenConfig

    root = paint_weights(delight)
    config = Hunyuan3DTexGenConfig(str(root / DELIGHT), str(root / PAINT), PAINT)
    config.texture_size = size
    config.render_size = max(size, 1024)
    return config


def load_delight():
    """Remove baked-in lighting from references. Runs without the multi-view model."""
    config = _paint_config(512, delight=True)
    from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline
    from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover

    # The stock constructor moves everything to config.device. Load on the CPU,
    # then let Accelerate move individual components.
    config.device = "cpu"
    model = Light_Shadow_Remover(config)
    model.device = "cuda"
    model.pipeline.enable_model_cpu_offload()
    return lambda image: model(Hunyuan3DPaintPipeline.recenter_image(None, image))


def plain_reference(image):
    """Center the subject on white, as the painter expects, and leave its colors alone."""
    if image.mode != "RGBA":
        return image.convert("RGB")
    box = image.getchannel("A").point(lambda a: 255 * (a > 30)).getbbox()
    if box is None:
        raise ValueError("The reference image is fully transparent")
    subject = image.crop(box)
    side = round(max(subject.size) * 1.4)
    canvas = Image.new("RGBA", (side, side), "white")
    canvas.alpha_composite(subject, ((side - subject.width) // 2, (side - subject.height) // 2))
    return canvas.convert("RGB")


def _stay_on_disk(module, saved):
    """Make `module.to` copy the weights from their mapped file to the GPU, and drop them after.

    Otherwise a network that waits for its turn fills the memory, and every move to the GPU and
    back makes another copy. Mapped pages are only a cache that the system can take back.
    """
    import torch

    class Mapped(type(module)):
        # Accelerate deletes a `to` that is set on the module itself.
        def to(self, device=None, *args, **kwargs):
            on_gpu = torch.device(device).type == "cuda"
            for name, weight in self.named_parameters():
                weight.data = saved[name].to(device, torch.float16) if on_gpu else saved[name]
            for buffer in self.buffers():
                buffer.data = buffer.data.to(device)
            return self

    module.__class__ = Mapped
    return module


def _read_reference_once(unet):
    """Run the reference network once per image instead of at every step, then free its memory.

    Its inputs never change between steps, so the result is identical. The network is kept
    out of the module tree, because offloading would otherwise bring it back to the GPU.
    """
    import torch

    reader = unet.unet_dual
    del unet.unet_dual
    seen = {}

    def forward(sample, timestep, encoder_hidden_states, *args, **cond):
        (views,), (latents,) = sample, cond["ref_latents"]
        if seen.get("latents") is not cond["ref_latents"]:
            unet.to("cpu")
            reader.to("cuda")
            features = {}
            text = unet.unet.learned_text_clip_ref.to("cuda", torch.float16)
            reader(
                latents,
                0,
                encoder_hidden_states=text.repeat(len(latents), 1, 1),
                class_labels=cond["camera_info_ref"][0],
                return_dict=False,
                cross_attention_kwargs=dict(
                    mode="w", num_in_batch=len(latents), condition_embed_dict=features
                ),
            )
            reader.to("cpu")
            torch.cuda.empty_cache()
            unet.to("cuda")
            seen.update(latents=cond["ref_latents"], features=features)
        return unet.unet(
            torch.cat((views, cond["normal_imgs"][0], cond["position_imgs"][0]), dim=1),
            timestep,
            encoder_hidden_states.repeat(len(views), 1, 1),
            class_labels=cond["camera_info_gen"][0] + unet.max_num_ref_image,
            return_dict=False,
            cross_attention_kwargs=dict(
                mode="r",
                num_in_batch=len(views),
                condition_embed_dict=seen["features"],
                mva_scale=1.0,
                ref_scale=1.0,
            ),
        )

    unet.forward = forward
    return unet


def _multiview_unet(folder):
    """Tencent's loader holds two FP32 copies (about 14.6 GB). Map the file and hold none."""
    import json

    import torch
    from accelerate import init_empty_weights
    from diffusers import UNet2DConditionModel
    from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel

    config = json.loads((folder / "config.json").read_text())
    with init_empty_weights(include_buffers=False):
        unet = UNet2p5DConditionModel(UNet2DConditionModel(**config))
    saved = torch.load(
        folder / "diffusion_pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True
    )
    unet.load_state_dict(saved, strict=True, assign=True)
    unet = unet.requires_grad_(False).eval()
    prefix = "unet_dual."
    reader = {name.removeprefix(prefix): tensor for name, tensor in saved.items() if name.startswith(prefix)}
    _stay_on_disk(unet.unet_dual, reader)
    return _stay_on_disk(_read_reference_once(unet), saved)


def load_painter(size):
    """Paint prepared references. Never loads the light remover too.

    Set `strokes` on the result to paint colors by hand, and `closeups` with `source` (the RGBA
    picture) to paint parts again, larger. With `surface`, painted shadows are taken out.
    """
    config = _paint_config(size)
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, LCMScheduler
    from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
    from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline
    from hy3dgen.texgen.utils.multiview_utils import Multiview_Diffusion_Net
    from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

    from .closeup import blend, crop_reference, cut, stamp, starting_from
    from .occlusion import lift_shadows, spread
    from .finish import fill_unpainted, pad

    class StagedPaint(Hunyuan3DPaintPipeline):
        source, closeups, strokes, surface = None, (), (), None

        def load_models(self):
            root = Path(self.config.multiview_ckpt_path)
            half = {"torch_dtype": torch.float16}
            pipe = HunyuanPaintPipeline(
                vae=AutoencoderKL.from_pretrained(root, subfolder="vae", **half),
                text_encoder=CLIPTextModel.from_pretrained(root, subfolder="text_encoder", **half),
                tokenizer=CLIPTokenizer.from_pretrained(root, subfolder="tokenizer"),
                unet=_multiview_unet(root / "unet"),
                scheduler=DDIMScheduler.from_pretrained(root, subfolder="scheduler"),
                feature_extractor=CLIPImageProcessor.from_pretrained(root, subfolder="feature_extractor"),
            )
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
            pipe.set_turbo(True)
            pipe.set_progress_bar_config(disable=True)
            pipe.vae.enable_slicing()
            pipe.enable_model_cpu_offload()
            views = Multiview_Diffusion_Net.__new__(Multiview_Diffusion_Net)
            views.device, views.view_size, views.pipeline = "cuda", VIEW_SIZE, pipe
            self.models = {"delight_model": lambda image: image, "multiview_model": views}

        def texture_inpaint(self, texture, mask):
            # The stock version loops over every triangle corner in Python (20 s at 2048 px).
            points, faces, uv, uv_faces = self.render.get_mesh()
            if not np.array_equal(faces, uv_faces):
                raise RuntimeError("The painter returned separate UV indices")
            uv = uv * [1, -1] + [0, 1]
            image = fill_unpainted(texture.cpu().numpy(), mask > 0, points, faces, uv)
            model = np.asarray(self.render.mesh_copy.vertices)
            openness = None
            if self.surface is not None:
                openness = spread(self.surface.openness, self.surface.points, model, faces, uv, len(image))
                image = lift_shadows(image, openness, model, faces, uv)
            # First as a hint for the close-ups, then again because they wash out small things.
            image = stamp(image, self.strokes, model, faces, uv)
            for closeup in self.closeups:
                detail, seen = self.paint_closeup(image, model, faces, closeup)
                image = blend(image, detail, seen, model, faces, uv, closeup)
            if len(self.closeups):
                if openness is not None:
                    image = lift_shadows(image, openness, model, faces, uv)
                image = stamp(image, self.strokes, model, faces, uv)
            if len(self.closeups) or len(self.strokes):
                image = pad(image, faces, uv).astype(np.float32)
            return torch.from_numpy(image).float().to(texture.device)

        def views_of(self, texture, elevations, azimuths):
            """The current paint, seen by the painter's cameras on its usual gray."""
            render, pictures = self.render, []
            colors = torch.from_numpy(texture).float().to("cuda").permute(2, 0, 1)[None]
            for elevation, azimuth in zip(elevations, azimuths):
                _, clip = render.get_pos_from_mvp(elevation, azimuth, None, None)
                hits, _ = render.raster_rasterize(clip, render.pos_idx, resolution=[VIEW_SIZE] * 2)
                at, _ = render.raster_interpolate(render.vtx_uv[None], hits, render.uv_idx)
                view = torch.nn.functional.grid_sample(colors, at * 2 - 1, align_corners=False)[0]
                view = torch.where(hits[0, ..., -1] > 0, view, 0.5).permute(1, 2, 0)
                pictures.append(Image.fromarray((view.clamp(0, 1) * 255).round().byte().cpu().numpy()))
            return pictures

        def paint_closeup(self, texture, model, faces, closeup):
            part = cut(model, faces, closeup)
            if not len(part):
                raise ValueError(f"The close-up {tuple(closeup)} is empty")
            render, config = self.render, self.config
            whole = render.vtx_pos, render.pos_idx, render.uv_idx
            elevations, azimuths = config.candidate_camera_elevs, config.candidate_camera_azims
            # The renderer's axes are -x, z, -y of the model.
            place = (model - closeup[:3]) * [-1, -1, 1] / closeup[3] * 0.5
            try:
                render.vtx_pos = torch.from_numpy(place[:, [0, 2, 1]]).float().to(whole[0]).contiguous()
                render.pos_idx = render.uv_idx = torch.from_numpy(part).to(whole[1]).contiguous()
                maps = self.render_normal_multiview(elevations, azimuths)
                maps += self.render_position_multiview(elevations, azimuths)
                cameras = [
                    {0: 12 + (a // 30 + 9) % 12, -90: 36 + (a // 30 + 9) % 12 // 3, 90: 40 + (a // 30 + 9) % 12 // 3}[e]
                    for a, e in zip(azimuths, elevations)
                ]
                part = [crop_reference(self.source, model, closeup, VIEW_SIZE)]
                now = self.views_of(texture, elevations, azimuths)
                painter = self.models["multiview_model"]
                with starting_from(painter.pipeline, now, CLOSEUP_SKIP):
                    views = painter(part, maps, cameras)
                views = [view.resize((config.render_size,) * 2) for view in views]
                texture, seen = self.bake_from_multiview(
                    views, elevations, azimuths, config.candidate_view_weights, method=config.merge_method
                )
            finally:
                render.vtx_pos, render.pos_idx, render.uv_idx = whole
            return texture.cpu().numpy(), seen.squeeze(-1).cpu().numpy()

    return StagedPaint(config)


def reference(tree_path, directory, sources=None):
    meta = metadata(tree_path)
    if "source" not in meta:
        raise ValueError(f"{tree_path} has no reference image")
    name = Path(meta["source"]).name
    src = directory / name if directory else (sources or {}).get(name)
    if src is None or not src.is_file() or digest(src) != meta["sha256"]:
        raise ValueError(f"Original image is missing or changed: {src}")
    return src


def mesh_for_paint(surface, max_faces):
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=surface.points,
        faces=surface.faces,
        vertex_normals=surface.normals,
        process=False,
    )
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces, aggression=4)
    return mesh


def closest_uv(points, triangles, uv, *, distances=False, penalty=None):
    """Project each point onto its nearest candidate face, including edge cases."""
    a, b, c = np.moveaxis(triangles, 2, 0)
    p = points[:, None, :]

    def dot(u, v):
        return np.einsum("...i,...i->...", u, v)

    e, f, d = b - a, c - a, p - a
    ee, ef, ff = dot(e, e), dot(e, f), dot(f, f)
    de, df = dot(d, e), dot(d, f)
    det = ee * ff - ef * ef
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (de * ff - df * ef) / det
        t = (df * ee - de * ef) / det
    valid = (det > 0) & (s >= 0) & (t >= 0) & (s + t <= 1)
    weights = np.stack((1 - s - t, s, t), axis=-1)
    residual = d - np.where(valid, s, 0)[..., None] * e - np.where(valid, t, 0)[..., None] * f
    dist = np.where(valid, dot(residual, residual), np.inf)
    # A projection outside the triangle must land on one of the three segments.
    for i, (start, end) in enumerate(((a, b), (b, c), (c, a))):
        edge, v = end - start, p - start
        u = np.clip(dot(v, edge) / np.maximum(dot(edge, edge), 1e-30), 0, 1)
        diff = v - u[..., None] * edge
        dsq = dot(diff, diff)
        take = dsq < dist
        weights[take] = 0
        weights[..., i][take] = 1 - u[take]
        weights[..., (i + 1) % 3][take] = u[take]
        dist[take] = dsq[take]
    if penalty is not None:
        dist += penalty
    index = np.arange(len(points)), dist.argmin(axis=1)
    result = np.einsum("ij,ijk->ik", weights[index], uv[index])
    return (result, np.sqrt(dist[index])) if distances else result


def face_index(triangles):
    from scipy.spatial import cKDTree

    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    # A few long triangles must not inflate the search radius for the whole mesh.
    bands = np.frexp(radii)[1]
    groups = []
    for band in np.unique(bands):
        faces = np.flatnonzero(bands == band)
        groups.append((faces, cKDTree(centers[faces]), np.nextafter(radii[faces].max(), np.inf)))
    return sorted(groups, key=lambda group: -len(group[0]))


def nearest_uv(points, triangles, texcoords, groups, *, facing=None):
    best = np.full(len(points), np.inf)
    result = np.empty((len(points), 2))
    for faces, index, radius in groups:
        nearest, _ = index.query(points)
        active = np.flatnonzero(nearest < best + radius)
        k = min(8, len(faces))
        while len(active):
            more = []
            for part in chunks(len(active), max(1, 65536 // k)):
                rows = active[part]
                distance, local = index.query(points[rows], k=k)
                ids = faces[local.reshape(len(rows), k)]
                penalty = None
                if facing is not None:
                    normals, directions, radius2 = facing
                    # A back-facing patch across a narrow gap may be slightly
                    # closer. Nonnegative costs preserve the distance bound.
                    dot = np.einsum("ij,ikj->ik", normals[rows], directions[ids])
                    penalty = (dot < 0) * radius2
                uv, d = closest_uv(
                    points[rows], triangles[ids], texcoords[ids], distances=True, penalty=penalty
                )
                take = d < best[rows]
                best[rows[take]] = d[take]
                result[rows[take]] = uv[take]
                # Any unseen face is at least d_k - radius away from this point.
                if k < len(faces):
                    more.append(rows[distance.reshape(len(rows), k)[:, -1] < best[rows] + radius])
            if not more:
                break
            active = np.concatenate(more)
            k = min(2 * k, len(faces))
    return result


def bake_colors(points, mesh):
    """Transfer the painted UV atlas to the original, unsimplified surface vertices."""
    faces = np.asarray(mesh.faces)
    if not len(faces) or mesh.visual.uv is None or mesh.visual.material.image is None:
        raise ValueError("The painter returned no textured geometry")
    triangles = np.asarray(mesh.vertices, dtype=np.float64)[faces]
    texcoords = np.asarray(mesh.visual.uv, dtype=np.float64)[faces]
    groups = face_index(triangles)
    image = np.asarray(mesh.visual.material.image.convert("RGB"))
    h, w = image.shape[:2]
    rgb = np.empty((len(points), 3), np.uint8)
    for sl in chunks(len(points), 8192):
        part = points[sl]
        uv = nearest_uv(part, triangles, texcoords, groups).clip(0, 1)
        x, y = uv[:, 0] * (w - 1), (1 - uv[:, 1]) * (h - 1)
        i, j = x.astype(int), y.astype(int)
        i1, j1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
        dx, dy = (x - i)[:, None], (y - j)[:, None]
        top = image[j, i] * (1 - dx) + image[j, i1] * dx
        bottom = image[j1, i] * (1 - dx) + image[j1, i1] * dx
        rgb[sl] = np.rint(top * (1 - dy) + bottom * dy)
    return rgb


def export_painted(path, surface, mesh):
    from .finish import save_painted

    # trimesh keeps the UV origin at the bottom left.
    uv = np.asarray(mesh.visual.uv) * [1, -1] + [0, 1]
    save_painted(path, surface, mesh.vertices, mesh.faces, uv, mesh.visual.material.image)


def paint_settings(args, tree):
    settings = dict(
        size=args.size,
        max_faces=args.max_faces,
        model="paint-2.0-turbo",
        transfer_version=2,
        # Changes when the exported geometry or its shading does.
        export_version=4,
        view_size=VIEW_SIZE,
        remove_light=args.remove_light,
        rgb565=args.rgb565 and args.store_voxel_colors,
    )
    if not args.store_voxel_colors:
        settings["store_voxel_colors"] = False
    if tree.offset_bits == 0:
        settings["reconstruction"] = args.reconstruction
    return settings


def paint_output(args, path):
    return path.with_name(f"{path.name.removesuffix(OCTREE)}.paint-{args.size}.glb")


def is_painted(args, path, tree):
    return (
        not args.force
        and paint_output(args, path).is_file()
        and (tree.rgb is not None) == args.store_voxel_colors
        and tree.paint == paint_settings(args, tree)
    )


def _references(args, paths, sources):
    """Unique references of the trees that still need paint. Errors resurface per tree later."""
    pending = {}
    for path in paths:
        try:
            tree = Surface.load(path, reconstruction="midpoint")
            if len(tree.ids) and not is_painted(args, path, tree):
                src = reference(path, args.references, sources)
                pending[digest(src)] = src
        except Exception as exc:
            print(f"{path}: {exc}", file=sys.stderr)
    return pending


def delight_batch(args, pending, folder):
    clean = load_delight() if args.remove_light else plain_reference
    for i, (key, src) in enumerate(pending.items(), 1):
        if args.remove_light:
            print(f"Removing light {i}/{len(pending)}  {src}", flush=True)
        try:
            with measure(args, "delight", item=src):
                with Image.open(src) as image:
                    rgba = ImageOps.exif_transpose(image).convert("RGBA")
                cleaned = clean(rgba)
                cleaned.save(folder / f"{key}.tmp", format="PNG")
                (folder / f"{key}.tmp").replace(folder / f"{key}.png")
        except Exception as exc:
            print(f"{src}: {exc}", file=sys.stderr)
            recover()


def paint_batch(args, paths, sources=None):
    """Run each texture model in its own process, so its memory is returned before the next stage."""
    from .pipeline import isolated

    pending = _references(args, paths, sources)
    with TemporaryDirectory() as tmp:
        if pending:
            if args.remove_light:
                isolated(delight_batch, args, pending, Path(tmp))
            else:
                delight_batch(args, pending, Path(tmp))
        isolated(paint_trees, args, paths, sources, Path(tmp))


def paint_trees(args, paths, sources, cleaned):
    pipe = None

    def paint_one(path, row):
        nonlocal pipe
        meta = metadata(path)
        row.update(model=meta.get("model"), quant=meta.get("quant"))
        name = path.name.removesuffix(OCTREE)
        out = paint_output(args, path)
        tree = Surface.load(path, reconstruction=args.reconstruction)
        settings = paint_settings(args, tree)
        row["resolution"] = tree.n
        if not len(tree.ids):
            print(f"Skipping {path} (uniform volume)")
            row["status"] = "uniform"
            return
        src = reference(path, args.references, sources)
        if is_painted(args, path, tree):
            row["status"] = "cached"
            print(f"Reusing {out}")
        else:
            unlit = cleaned / f"{digest(src)}.png"
            if not unlit.is_file():
                raise RuntimeError("This reference could not be prepared. See the earlier error.")
            if pipe is None:
                pipe = load_painter(args.size)
            print(f"Painting {path}", flush=True)
            with Image.open(unlit) as image:
                rgb = image.convert("RGB")
            vertices = tree.vertices()
            surface = clean(vertices, np.concatenate(list(tree.triangles())))
            print(f"Cleaned: {surface.dropped} loose pieces removed, {surface.split} joints separated")
            mesh = mesh_for_paint(surface, args.max_faces)
            pipe.surface = surface
            textured = pipe(mesh=mesh, image=rgb)
            tree.rgb = bake_colors(vertices, textured) if args.store_voxel_colors else None
            tree.rgb565 = settings["rgb565"]
            if tree.rgb565:
                tree.rgb = storage.read_rgb(storage.pack_rgb(tree.rgb, True), len(tree.ids))
            tree.paint = settings
            # A stopped build must never leave half a file behind under the final name.
            partial = out.with_name(out.stem + ".partial.glb")
            export_painted(partial, surface, textured)
            partial.replace(out)
            tree.save(path, meta)
            print(f"Saved {out} and updated {path}", flush=True)
            del mesh, textured, vertices, surface
        png, ply = path.with_name(name + ".png"), path.with_name(name + ".ply")
        if png.exists() and png.samefile(src):
            # A standalone reference can live next to a tree with the same stem.
            png = path.with_name(name + ".preview.png")
        if tree.rgb is not None:
            if (getattr(args, "preview", True) or png.exists()) and (
                not tree.offset_bits or needs_export(path, png)
            ):
                render(tree, png)
        elif not tree.offset_bits or needs_export(out, png):
            render_textured(out, png)
        if (getattr(args, "mesh", False) or ply.exists()) and (
            not tree.offset_bits or needs_export(path, ply)
        ):
            tree.ply(ply)

    errors = []
    for path in paths:
        try:
            with measure(args, "paint", item=path) as row:
                paint_one(path, row)
        except Exception as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            errors.append(path.name)
        else:
            continue
        recover()
    if errors:
        raise RuntimeError(f"Painting failed for {', '.join(errors)}")
