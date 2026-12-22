"""Compile the actual worker loop against a tiny stand-in for the upstream API."""

from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest

from maquette.images.backend import worker_source
from maquette.images.engine import Engine, mark_worker
from maquette.images.models import MODELS
from maquette.images.workflow import Job

STUB = r"""
#include <iostream>
#include <vector>
#include <memory>
#include <fstream>
#include <unistd.h>
struct Context { int calls = 0; };
using SDCtxPtr = std::unique_ptr<Context>;
struct Params { bool run_once = false; int to_image_opt(){ return 0; } };
Context* create_sd_context(int) { return new Context; }
void generate_sd_image(Context* c, int, int* output) { *output=++c->calls; }
void sd_set_prompt_image_callback(Context*, void*, void*) {}
int main(int argc, const char* argv[]) {
    Params ctx_params, gen_params;
    int generated = 0, sd_ctx_params = 0;
    ctx_params.run_once = true;
    SDCtxPtr sd_ctx(create_sd_context(sd_ctx_params));
    generate_sd_image(sd_ctx.get(), gen_params.to_image_opt(), &generated);
    if(std::string(argv[2])=="hang") sleep(20);
    if(std::string(argv[2])=="fail") return 7;
    std::ofstream(argv[1]) << generated << ":" << ctx_params.run_once << ":" << argv[2];
    return 0;
}
"""


@unittest.skipUnless(shutil.which("g++"), "g++ required")
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.binary = cls.root / "sd-cli"
        subprocess.run(
            ["g++", "-x", "c++", "-std=c++17", "-o", cls.binary, "-"],
            input=worker_source(STUB),
            text=True,
            check=True,
        )
        for model in MODELS.values():
            for asset in model.files:
                path = cls.root / asset.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"test")
        mark_worker(cls.binary)

    def setUp(self):
        self.engine = Engine(str(self.binary), self.root)
        self.addCleanup(self.engine.close)
        self.job = Job(prompt="prompt", measure=True)

    def call(self, prompt, **overrides):
        path = self.root / "result"
        stats = self.engine.execute([str(self.binary), str(path), prompt], replace(self.job, **overrides))
        return stats["cache"], path.read_text()

    def test_persistent_context_and_compatibility(self):
        self.assertEqual(self.call("café\n--seed"), ("cold", "1:0:café\n--seed"))
        first = self.engine.process
        self.assertEqual(self.call("new", size=768, seed=12, count=6), ("warm", "2:0:new"))
        self.assertIs(self.engine.process, first)
        self.assertEqual(self.call("edit", reference=Path("test.png")), ("warm", "3:0:edit"))
        self.assertEqual(self.call("other", model="klein-q5"), ("cold", "1:0:other"))
        self.assertIsNotNone(first.poll())
        self.assertEqual(self.call("low", model="klein-q5", profile="low"), ("cold", "1:0:low"))
        self.assertEqual(
            self.call("budget", model="klein-q5", profile="low", ram_gib=6), ("cold", "1:0:budget")
        )
        self.assertEqual(self.call("single", cache=False), ("off", "1:1:single"))
        self.assertIsNone(self.engine.status()["loaded"])

    def test_low_ram_changes_only_the_effective_budget(self):
        self.assertEqual(self.call("auto")[0], "cold")
        self.assertEqual(self.call("cap", low_ram=True)[0], "cold")
        self.assertEqual(self.call("same cap", ram_gib=4)[0], "warm")
        self.assertEqual(self.call("smaller", ram_gib=3, low_ram=True)[0], "cold")
        self.assertEqual(self.call("same smaller", ram_gib=3)[0], "warm")

    def test_weights_death_cancel_shutdown(self):
        self.call("a")
        (self.root / MODELS["klein-q4"].diffusion.filename).write_bytes(b"new")
        self.assertEqual(self.call("b")[0], "cold")
        with self.assertRaises(RuntimeError):
            self.call("fail")
        self.assertIsNone(self.engine.status()["loaded"])
        self.assertEqual(self.call("restart")[0], "cold")
        worker = self.engine.process
        timer = threading.Timer(0.15, self.engine.cancelled.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(CancelledError):
            self.call("hang")
        self.assertIsNotNone(worker.poll())
        self.engine.cancelled.clear()
        self.call("c")
        worker = self.engine.process
        self.engine.close()
        self.assertIsNotNone(worker.poll())

    def test_adapter_refuses_incompatible_source(self):
        with self.assertRaises(RuntimeError):
            worker_source("int main(){}")
