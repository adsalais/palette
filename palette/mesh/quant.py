"""Weight-only software quantization for GPUs without native FP4/FP8 arithmetic."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F


class PackedLinear(nn.Module):
    """E2M1 in groups of 32, or E4M3FN per row. Expand one layer per forward."""

    def __init__(self, layer, mode, saved=None, fused=False):
        super().__init__()
        w = layer.weight.detach()
        self.out_features, self.in_features = w.shape
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach())
        if mode == "fp4":
            if self.in_features % 32:
                raise ValueError("FP4 needs blocks of 32 input channels")
            table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
            thresholds = (table[1:] + table[:-1]) / 2
            table = torch.cat((table, -table))
            idx = torch.arange(256)
            lut = torch.stack((table[idx & 15], table[idx >> 4]), -1)
            block, maximum = 32, 6.0
        elif mode == "fp8":
            lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()[:, None]
            block, maximum = self.in_features, 448.0
        else:
            raise ValueError(mode)

        self.register_buffer("lut", lut.to(w.dtype))
        self.fused = fused
        if saved is not None:
            packed, scales = saved
            if (
                packed.dtype != torch.uint8
                or packed.shape != (w.numel() // lut.shape[1],)
                or scales.shape != (w.numel() // block, 1)
                or scales.dtype != w.dtype
                or not packed.is_contiguous()
                or not scales.is_contiguous()
            ):
                raise ValueError("Invalid cached packed weights")
            self.register_buffer("packed", packed)
            self.register_buffer("scales", scales)
            return
        packed, scales = [], []
        for rows in w.split(256):
            x = rows.float().reshape(-1, block)
            scale = x.abs().amax(1, keepdim=True).div_(maximum).clamp_min_(2**-24)
            y = (x / scale).clamp_(-maximum, maximum)
            if mode == "fp4":
                code = torch.bucketize(y.abs(), thresholds).byte() | ((y < 0).byte() << 3)
                code = code[:, 0::2] | (code[:, 1::2] << 4)
            else:
                code = y.to(torch.float8_e4m3fn).view(torch.uint8)
            packed.append(code.flatten())
            scales.append(scale)
        self.register_buffer("packed", torch.cat(packed))
        self.register_buffer("scales", torch.cat(scales).to(w.dtype))

    def forward(self, inputs):
        # uint8 survives upstream pipeline.to(float16). int32 indexing also works on Ampere.
        if self.fused and self.packed.is_cuda:
            from .fused import unpack

            weight = unpack(self.packed, self.lut, self.scales)
        else:
            values = torch.index_select(self.lut, 0, self.packed.int())
            weight = values.view(len(self.scales), -1).mul_(self.scales)
        return F.linear(inputs, weight.view(self.out_features, self.in_features), self.bias)


def quantize(model, mode, cache=None, fused=False):
    if mode == "fp16":
        return "original"
    reuse = cache is not None and cache.is_file()
    state = torch.load(cache, weights_only=True, mmap=True, map_location="cpu") if reuse else {}
    count = params = 0
    # Keep time/condition projections, final prediction, normalization and MoE gates intact.
    for name, layer in list(model.named_modules()):
        if not name.startswith(("blocks.", "double_blocks.", "single_blocks.")):
            continue
        if isinstance(layer, nn.Linear) and layer.in_features % 32 == 0:
            parent, key = name.rsplit(".", 1)
            packed = PackedLinear(layer, mode, state.pop(name) if reuse else None, fused)
            setattr(model.get_submodule(parent), key, packed)
            if cache is not None and not reuse:
                state[name] = (packed.packed, packed.scales)
            params += layer.weight.numel()
            count += 1
    if not count:
        raise RuntimeError("No matching denoiser blocks. Check the upstream model version.")
    if reuse and state:
        raise ValueError(f"Unexpected layers in {cache}")
    status = "reused" if reuse else "packed"
    if cache is not None and not reuse:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
            try:
                torch.save(state, tmp)
                tmp.close()
                Path(tmp.name).replace(cache)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    print(f"{mode}: {status} {params:,} weights in {count} linear layers.", flush=True)
    return status


def probe(device, fused):
    """Check the actual math path with tiny deterministic layers before downloading models."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA unavailable with PyTorch {torch.__version__}. Check nvidia-smi and your PyTorch build."
        )
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"{torch.cuda.get_device_name()}  {free / 2**20:.0f} MiB free of {total / 2**20:.0f} MiB")
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(42)
    layer = nn.Linear(128, 97).eval()
    x = torch.randn(32, 128)
    expected = layer(x)
    for mode in ("fp16", "fp4", "fp8"):
        if mode == "fp16":
            net = nn.Linear(128, 97)
            net.load_state_dict(layer.state_dict())
        else:
            net = PackedLinear(layer, mode, fused=fused)
        net.to(device=device, dtype=dtype)
        got = net(x.to(device=device, dtype=dtype))
        error = float(((got.float().cpu() - expected).norm() / expected.norm()).detach())
        if not error < {"fp16": 0.01, "fp4": 0.16, "fp8": 0.05}[mode]:
            raise RuntimeError(f"{mode} probe failed with relative error {error:.4f}")
        if mode != "fp16" and fused and device == "cuda":
            net.fused = False
            torch.testing.assert_close(got, net(x.to(device=device, dtype=dtype)), atol=0, rtol=0)
        print(f"{mode} small layer passed  relative error {error:.4f}")
