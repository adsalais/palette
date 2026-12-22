import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from maquette.mesh.models import Backend, checkpoint


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs the inference extra")
class TestWeights(unittest.TestCase):
    def test_packed(self):
        import torch

        from maquette.mesh.quant import PackedLinear, quantize

        torch.manual_seed(8)
        x = torch.randn(32, 128)
        for group in ["blocks", "single_blocks", "double_blocks"]:
            for mode in ["fp4", "fp8", "fp16"]:
                net = torch.nn.Module()
                layer = torch.nn.Linear(128, 96)
                layer.weight.data[2].zero_()
                setattr(net, group, torch.nn.Sequential(layer))
                net.final_layer = torch.nn.Linear(96, 32)
                quantize(net, mode)
                packed = getattr(net, group)[0]
                self.assertIsInstance(net.final_layer, torch.nn.Linear)
                if mode == "fp16":
                    self.assertIs(packed, layer)
                    continue
                self.assertIsInstance(packed, PackedLinear)
                self.assertEqual(packed.packed.numel(), 128 * 96 // (2 if mode == "fp4" else 1))
                self.assertEqual(packed.packed.dtype, torch.uint8)
                for dtype in [torch.float32, torch.float16]:
                    packed.to(dtype)
                    expected = layer.to(dtype)(x.to(dtype))
                    got = packed(x.to(dtype))
                    err = (got - expected).norm() / expected.norm()
                    self.assertLess(float(err.detach()), 0.15 if mode == "fp4" else 0.04)
                    self.assertTrue(torch.equal(got[:, 2], expected[:, 2]))

    def test_fp4_encoding(self):
        import torch

        from maquette.mesh.quant import PackedLinear

        layer = torch.nn.Linear(32, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(
                torch.tensor(
                    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
                    * 2
                )
            )
        packed = PackedLinear(layer, "fp4")
        self.assertEqual(packed.packed[:8].tolist(), [0x10, 0x32, 0x54, 0x76, 0x90, 0xBA, 0xDC, 0xFE])
        torch.testing.assert_close(packed(torch.eye(32)), layer(torch.eye(32)))

    def test_read_only_requested_stage(self):
        import torch
        from safetensors.torch import save_file

        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.yaml").write_text("vae: {}\n")
            weight = torch.tensor([12.5])
            torch.save({"vae": {"w": weight}, "model": {"w": -weight}}, root / "model.fp16.ckpt")
            save_file({"vae.w": weight, "model.w": -weight}, root / "model.fp16.safetensors")
            for family in ("2.0", "2.1", "mini"):
                _, state = checkpoint(family, ["vae"], d)
                self.assertEqual(list(state), ["vae"])
                torch.testing.assert_close(state["vae"]["w"], weight)

    def test_chunking_and_vae_scaling(self):
        import torch

        calls = []

        class VAE:
            scale_factor = 2.0

            def __call__(self, z):
                calls.append("prepare")
                return z

            def geo_decoder(self, queries, latents):
                calls.append(queries.shape[1])
                return queries[:, :, :1] + latents[0, 0, 0]

        api = SimpleNamespace(vae=VAE(), dtype=torch.float32, device="cpu", tokens=512)
        query = Backend.field(api, np.ones((1, 512, 64), np.float16), 4)
        p = np.arange(30, dtype=np.float32).reshape(-1, 3)
        np.testing.assert_allclose(query(p), p[:, 0] + 0.5)
        np.testing.assert_allclose(query(p[:1]), [0.5])
        self.assertEqual(calls, ["prepare", 4, 4, 2, 1])

    def test_reuse_packed_model(self):
        import copy

        import torch

        from maquette.mesh.quant import quantize

        with TemporaryDirectory() as d:
            for mode in ("fp4", "fp8"):
                net = torch.nn.Module()
                net.blocks = torch.nn.Sequential(torch.nn.Linear(64, 96), torch.nn.Linear(96, 32))
                net2 = copy.deepcopy(net)
                path = Path(d) / f"model-{mode}.pt"
                self.assertEqual(quantize(net, mode, path), "packed")
                # A warm run must not reread any of the replaced FP16 tensors.
                for layer in net2.blocks:
                    layer.weight.data.fill_(float("nan"))
                self.assertEqual(quantize(net2, mode, path), "reused")
                x = torch.randn(4, 64)
                torch.testing.assert_close(net.blocks(x), net2.blocks(x), rtol=0, atol=0)

    def test_latent_scoped_cache(self):
        import torch

        projections = []
        attn = SimpleNamespace(kv_cache=False, data=None)

        class Decoder:
            cross_attn_decoder = SimpleNamespace(attn=attn)

            def __call__(self, queries, latents):
                if attn.data is None:
                    projections.append(float(latents[0, 0, 0]))
                    attn.data = latents
                return queries[:, :, :1] + attn.data[0, 0, 0]

        class VAE:
            geo_decoder = Decoder()
            scale_factor = 1

            def __call__(self, z):
                return z

        backend = SimpleNamespace(vae=VAE(), dtype=torch.float32, device="cpu", tokens=512)
        data = np.ones((1, 512, 64), np.float16)
        fields = [Backend.field(backend, data * i, 2) for i in (1, 2)]
        for idx in (0, 1, 0, 1):
            np.testing.assert_equal(fields[idx](np.zeros((5, 3), np.float32)), np.full(5, idx + 1))
            self.assertFalse(attn.kv_cache)
            self.assertIsNone(attn.data)
        self.assertEqual(projections, [1.0, 2.0])

    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
    def test_triton_unpacked_weights(self):
        import os

        import torch

        from maquette.mesh.quant import PackedLinear

        if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
            self.skipTest("requires CUDA or TRITON_INTERPRET=1")
        from maquette.mesh.fused import unpack

        for mode in ("fp4", "fp8"):
            layer = PackedLinear(torch.nn.Linear(96, 53).half(), mode)
            if torch.cuda.is_available():
                layer.cuda()
            expected = torch.index_select(layer.lut, 0, layer.packed.int()).view(len(layer.scales), -1)
            got = unpack(layer.packed, layer.lut, layer.scales)
            torch.testing.assert_close(got, (expected * layer.scales).flatten(), atol=0, rtol=0)
