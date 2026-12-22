"""Optional Triton unpack + scale. The matrix multiplication stays in PyTorch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(
    packed, lut, scales, output, length, ITEMS: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < length
    code = tl.load(packed + index // ITEMS, mask=valid, other=0).to(tl.int32)
    value = tl.load(lut + code * ITEMS + index % ITEMS)
    scale = tl.load(scales + index // GROUP, mask=valid, other=0.0)
    tl.store(output + index, value * scale, mask=valid)


def unpack(packed, lut, scales):
    items = lut.shape[1]
    length = packed.numel() * items
    output = torch.empty(length, device=packed.device, dtype=lut.dtype)
    _unpack[(triton.cdiv(length, 1024),)](
        packed, lut, scales, output, length, items, length // scales.numel(), 1024
    )
    return output
