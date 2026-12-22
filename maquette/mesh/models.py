"""Load only the stage being executed, using Tencent's own model implementations."""

import os
import subprocess
import sys
import tempfile
from hashlib import file_digest, sha256
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .surface import chunks

# (HF repository, checkpoint subfolder suffix, number of latent tokens)
MODELS = {
    "mini": ("Hunyuan3D-2mini", "mini", 512),
    "2.0": ("Hunyuan3D-2", "0", 3072),
    "2.1": ("Hunyuan3D-2.1", "1", 4096),
}
REVISIONS = {
    "Hunyuan3D-2": "f8db63096c8282cb27354314d896feba5ba6ff8a",
    "Hunyuan3D-2.1": "82920d643c0dc2f7bfd7255f45f62d386edfe60c",
}
WEIGHT_REVISIONS = {
    "mini": "bdaa271fdf61380fb75a45078778cce6d949c333",
    "2.0": "5866e6437f9a382e3d8691c61fda0c36a5b4f5d0",
    "2.1": "07d6dc9694e0ea942683bf6e3e374887d9f5b054",
}
PACK_VERSION = 1


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def checkpoint_id(model, local):
    revision = REVISIONS["Hunyuan3D-2.1" if model == "2.1" else "Hunyuan3D-2"]
    if local:
        filename = "model.fp16.ckpt" if model == "2.1" else "model.fp16.safetensors"
        weights = digest(local / "config.yaml") + digest(local / filename)
    else:
        weights = WEIGHT_REVISIONS[model]
    return sha256(f"{model}:{revision}:{weights}".encode()).hexdigest()


def vendor_directory():
    """Keep editable checkouts compatible and installed packages read-only."""
    override = os.environ.get("MAQUETTE_VENDOR_DIR")
    if override:
        return Path(override).expanduser().resolve()
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file() and (root / "tests/mesh/examples").is_dir():
        return root / ".vendor"
    return Path.home() / ".cache" / "maquette" / "vendor"


VENDOR = vendor_directory()


def setup(projects=None):
    VENDOR.mkdir(parents=True, exist_ok=True)
    for project in projects or REVISIONS:
        revision = REVISIONS[project]
        dest = VENDOR / project
        if dest.exists():
            print(f"Keeping existing checkout {dest}")
            continue
        with tempfile.TemporaryDirectory(dir=VENDOR) as tmp:
            src = Path(tmp) / project
            subprocess.run(["git", "init", "-q", src], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    src,
                    "fetch",
                    "--depth=1",
                    f"https://github.com/Tencent-Hunyuan/{project}.git",
                    revision,
                ],
                check=True,
            )
            subprocess.run(["git", "-C", src, "checkout", "--detach", "FETCH_HEAD"], check=True)
            src.rename(dest)


def upstream(model):
    path = VENDOR / ("Hunyuan3D-2.1" if model == "2.1" else "Hunyuan3D-2")
    if not path.is_dir():
        raise RuntimeError(f"Missing Tencent source at {path}. Run 'maquette mesh setup' first.")
    sys.path.insert(0, str(path / "hy3dshape" if model == "2.1" else path))
    return import_module("hy3dshape.pipelines" if model == "2.1" else "hy3dgen.shapegen.pipelines")


def checkpoint(model, components, local=None):
    """Read just the required components, backed by memory-mapped checkpoint storage."""
    import torch
    import yaml

    repo, tag, _ = MODELS[model]
    folder = f"hunyuan3d-dit-v2-{tag}"

    def get(file):
        if local:
            return str(Path(local) / file)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(f"tencent/{repo}", f"{folder}/{file}", revision=WEIGHT_REVISIONS[model])

    config = yaml.safe_load(Path(get("config.yaml")).read_text())
    prefix = "hy3dshape." if model == "2.1" else "hy3dgen.shapegen."
    for entry in config.values():
        if isinstance(entry, dict) and "target" in entry and not entry["target"].startswith(prefix):
            raise ValueError("Unexpected configuration target")
    if model == "2.1":
        ckpt = torch.load(get("model.fp16.ckpt"), map_location="cpu", mmap=True, weights_only=True)
        weights = {name: ckpt[name] for name in components}
    else:
        from safetensors import safe_open

        weights = {name: {} for name in components}
        with safe_open(get("model.fp16.safetensors"), framework="pt", device="cpu") as f:
            for key in f.keys():
                name, _, param = key.partition(".")
                if name in weights:
                    weights[name][param] = f.get_tensor(key)
    return config, weights


def component(api, config, weights, name):
    from accelerate import init_empty_weights

    # Assign checkpoint storage directly. Initializing a second FP32 DiT would exhaust RAM.
    with init_empty_weights(include_buffers=False):
        net = api.instantiate_from_config(config[name])
    state = weights.pop(name)
    if name == "vae":
        # Point cloud encoding and KL estimation aren't used for decoding.
        del net.encoder, net.pre_kl
        state = {k: v for k, v in state.items() if not k.startswith(("encoder.", "pre_kl."))}
    missing, extra = net.load_state_dict(state, strict=False, assign=True)
    if missing or (extra and name != "vae"):
        raise ValueError(f"{name} checkpoint mismatch: missing {missing[:5]}, extra {extra[:5]}")
    return net.requires_grad_(False).eval()


def pack(model, mode, cache_dir):
    """Download the shape model and write its packed denoiser on the CPU, as the first run would."""
    from huggingface_hub import hf_hub_download

    repo, tag, _ = MODELS[model]
    weights = "model.fp16.ckpt" if model == "2.1" else "model.fp16.safetensors"
    for file in ("config.yaml", weights):
        name = f"hunyuan3d-dit-v2-{tag}/{file}"
        hf_hub_download(f"tencent/{repo}", name, revision=WEIGHT_REVISIONS[model])
    if model == "mini":
        return
    cache = cache_dir / f"{model}-{mode}-v{PACK_VERSION}-{checkpoint_id(model, None)}.pt"
    if cache.is_file():
        print(f"  Keeping {cache}")
        return
    from .quant import quantize

    api = upstream(model)
    config, state = checkpoint(model, ["model"])
    quantize(component(api, config, state, "model"), mode, cache)
    print(f"  Packed {cache}")


class Backend:
    def __init__(self, model, args, mode=None):
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected. For CPU testing use --device cpu.")
        self.device = args.device
        self.dtype = torch.float16 if args.device == "cuda" else torch.float32
        self.tokens = MODELS[model][2]
        api = upstream(model)
        cfg, weights = checkpoint(model, ["model", "conditioner"] if mode else ["vae"], args.weights)
        if cfg["vae"]["params"]["num_latents"] != self.tokens:
            raise ValueError("Wrong model configuration for the selected latent size")
        if not mode:
            self.vae = component(api, cfg, weights, "vae").to(device=self.device, dtype=self.dtype)
            return
        from .quant import quantize

        denoiser = component(api, cfg, weights, "model")
        cache = None
        if mode != "fp16" and args.pack_cache:
            key = args.checkpoint_id
            cache = args.cache_dir / f"{model}-{mode}-v{PACK_VERSION}-{key}.pt"
        self.pack_status = quantize(denoiser, mode, cache, args.fused and self.device == "cuda")
        conditioner = component(api, cfg, weights, "conditioner")
        # In latent mode Tencent only reads vae.latent_shape.
        shape = torch.nn.Identity()
        shape.latent_shape = (self.tokens, 64)
        self.pipe = api.Hunyuan3DDiTFlowMatchingPipeline(
            model=denoiser,
            conditioner=conditioner,
            vae=shape,
            image_processor=api.instantiate_from_config(cfg["image_processor"]),
            scheduler=api.instantiate_from_config(cfg["scheduler"]),
            device="cpu" if args.cpu_conditioner else self.device,
            dtype=self.dtype,
        )
        if args.cpu_conditioner and self.device == "cuda":
            conditioner.float()
            self.pipe.device = torch.device(self.device)
            denoiser.to(self.device)
            encode = self.pipe.encode_cond

            def cpu_encode(*a, **kw):
                result = encode(*a, **kw)
                return {k: t.to(device=self.device, dtype=self.dtype) for k, t in result.items()}

            self.pipe.encode_cond = cpu_encode

    def generate(self, source, seed, steps):
        import torch

        with Image.open(source) as image:
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
        if not rgba.getbbox():
            raise ValueError(f"Empty foreground in {source}")
        with torch.inference_mode():
            latent = self.pipe(
                image=rgba,
                generator=torch.Generator(device=self.device).manual_seed(seed),
                num_inference_steps=steps,
                output_type="latent",
            )
            if tuple(latent.shape) != (1, self.tokens, 64):
                raise ValueError(f"Unexpected latent shape {latent.shape}")
            data = latent.half().cpu().numpy()
            if not np.isfinite(data).all():
                raise ValueError("Non-finite latents. Try a higher precision.")
            return data

    def field(self, latent, chunk_size):
        import torch

        if latent.shape != (1, self.tokens, 64) or not np.isfinite(latent).all():
            raise ValueError("Invalid latent data")
        with torch.inference_mode():
            z = torch.from_numpy(latent).to(device=self.device, dtype=self.dtype)
            features = self.vae(z * (1.0 / self.vae.scale_factor))

        block = getattr(self.vae.geo_decoder, "cross_attn_decoder", None)
        attention = getattr(block, "attn", None)
        cached = None

        def evaluate(points):
            # Keep coordinates in FP32 through Fourier embedding, even on CUDA.
            q = torch.from_numpy(points).to(self.device)
            result = torch.empty(len(points), device=self.device, dtype=torch.float32)
            for sl in chunks(len(points), chunk_size):
                part = q[sl]
                length = len(part)
                # Shared corners can occur in two blocks. Use the same CUDA kernel
                # shape even for tails to keep near-zero signs consistent.
                if self.device == "cuda" and length < chunk_size:
                    part = torch.nn.functional.pad(part, (0, 0, 0, chunk_size - length))
                result[sl] = self.vae.geo_decoder(queries=part[None], latents=features).reshape(-1)[:length]
            return result.cpu().numpy()

        @torch.inference_mode()
        def query(points):
            nonlocal cached
            if attention is None or not hasattr(attention, "kv_cache"):
                return evaluate(points)
            # Tencent stores the projections on the module. Scope them to this
            # latent, even if a query fails or two fields are used alternately.
            previous = attention.kv_cache, attention.data
            attention.kv_cache, attention.data = True, cached
            try:
                result = evaluate(points)
                cached = attention.data
                return result
            finally:
                attention.kv_cache, attention.data = previous

        return query
