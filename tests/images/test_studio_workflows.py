"""Integration coverage for studio work scheduling and failure recovery."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from PIL import Image

import test_probes
import test_web
from test_web import exchange
from maquette.images.engine import Engine, mark_worker
from maquette.images.runner import run_job
from maquette.studio.app import DEFAULTS, Studio
from maquette.images.workflow import Job, load_workflow


class StudioFlows(unittest.TestCase):
    def setUp(self):
        self.fixture = test_web.StudioTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.app = self.fixture.app
        self.enterContext(redirect_stdout(io.StringIO()))

    def send(self, route, **data):
        status, response = exchange(self.app, "/api/" + route, data)
        self.assertEqual(status, 202, response)
        return response

    def wait(self, job):
        for _ in range(300):
            state = self.app.progress(job["id"])
            if state["state"] not in ("running", "queued"):
                return state
            time.sleep(0.02)
        self.fail(self.app.progress())

    def test_fifo_cancel_and_frozen_prompts(self):
        first = self.send("generate", prompt="wait")
        second = self.send("generate", prompt="remove me", enqueue=True)
        third = self.send("generate", prompt="new", system_override="preset", enqueue=True)
        fourth = self.send("generate", prompt="next", enqueue=True)
        self.assertEqual(third["state"], "queued")
        self.assertEqual([j["label"] for j in self.app.progress()["queue"]], ["remove me", "new", "next"])
        self.app.configure(DEFAULTS | {"system": "changed"})
        self.app.cancel(second["id"])
        self.assertEqual(self.wait(second)["state"], "cancelled")
        self.app.cancel(first["id"])
        self.assertEqual(self.wait(first)["state"], "cancelled")
        self.assertEqual(self.wait(third)["state"], "done")
        self.assertEqual(self.wait(fourth)["state"], "done")
        images = self.app.snapshot("generated")["items"]
        self.assertEqual([(i["prompt"], i["system"]) for i in images], [("next", ""), ("new", "preset")])
        self.assertEqual(self.app.progress()["queue"], [])

    def test_partial_batch_survives_restart_and_resumes(self):
        run = self.app.engine.execute
        with patch.object(self.app.engine, "execute") as call:

            def fail_sixth(args, *a, **kwargs):
                if args[args.index("--seed") + 1] == "47":
                    raise RuntimeError("Simulated failure")
                return run(args, *a, **kwargs)

            call.side_effect = fail_sixth
            job = self.send("generate", prompt="cow", seed=42, count=6, sequential=True)
            result = self.wait(job)
        self.assertEqual(result["state"], "error")
        self.assertEqual(result["completed"], 5)
        self.app.close()
        self.app = Studio(**self.fixture.opts)
        self.addCleanup(self.app.close)
        page = self.app.snapshot("generated")
        self.assertEqual(page["total"], 5)
        image = page["items"][0]
        self.assertEqual(image["remaining"], 1)
        resumed = self.wait(self.send("replay", id=image["id"], resume=True))
        self.assertEqual(resumed["state"], "done", resumed)
        page = self.app.snapshot("generated")
        self.assertEqual([i["call_seed"] for i in page["items"]], list(range(42, 48)))
        self.assertTrue(all(i["batch"] == image["batch"] and "remaining" not in i for i in page["items"]))
        again = self.wait(self.send("replay", id=image["id"], resume=True))
        self.assertEqual(again["state"], "error")
        self.assertEqual(self.app.snapshot("generated")["total"], 6)

    def test_replay_warnings(self):
        source = self.app.inputs / "source.png"
        Image.new("RGB", (512, 512)).save(source)
        mask = self.fixture.root / "mask.png"
        Image.new("L", (512, 512), 255).save(mask)
        for opts in (dict(size=1024), dict(seed=2**32), dict(reference=source, mask=mask)):
            job = Job(output=self.app.output, prompt="cow", **opts)
            run_job(job, self.app.binary, self.app.weights)
        items = self.app.snapshot("generated")["items"]
        self.assertEqual(len(items), 3)
        self.assertTrue(all(i["replay_problem"] for i in items))

    def test_split_only_for_explicit_oom(self):
        self.enterContext(redirect_stderr(io.StringIO()))
        path = self.fixture.binary
        path.write_text(
            path.read_text().replace(
                'size=int(option("--width"))',
                """
with (root/"attempts").open("a") as f: print(n,option("--seed"),file=f)
if n>2:
    print("CUDA error: out of memory" if option("--prompt")=="cow" else "bad input",file=sys.stderr)
    sys.exit(7)
size=int(option("--width"))""",
            )
        )
        state = self.wait(
            self.send(
                "generate", prompt="cow", count=6, seed=30, auto_split=True, measure=True, profile="cpu"
            )
        )
        self.assertEqual(state["state"], "done", state)
        self.assertEqual(state["chunks"], [2] * 3)
        self.assertEqual(state["retries"], 2)
        self.assertGreater(state["engine_peak_mib"], 1)
        state = self.wait(self.send("generate", prompt="bowl", count=6, seed=40, auto_split=True))
        self.assertEqual(state["state"], "error")
        self.assertEqual(state["retries"], 0)
        self.assertEqual(
            (self.fixture.root / "attempts").read_text().splitlines(),
            ["6 30", "3 30", *[f"2 {i}" for i in range(30, 36, 2)], "6 40"],
        )

    def test_fixed_split_and_validation(self):
        state = self.wait(self.send("generate", prompt="edit", count=5, seed=80, chunk_size=2))
        self.assertEqual(state["chunks"], [2, 2, 1])
        self.assertEqual(
            [i["call_seed"] for i in self.app.snapshot("generated")["items"]], [80, 80, 82, 82, 84]
        )
        for opt in (
            dict(chunk_size=True),
            dict(chunk_size=65),
            dict(auto_split="1"),
            dict(enqueue=1),
            dict(system_override=1),
        ):
            self.assertEqual(exchange(self.app, "/api/generate", {"prompt": "a"} | opt)[0], 400)

    def test_memory_api_tolerates_unavailable_gpu(self):
        with patch("maquette.images.memory.subprocess.run", side_effect=FileNotFoundError) as run:
            for _ in range(2):
                code, data = exchange(self.app, "/api/memory")
                self.assertEqual(code, 200)
                self.assertNotIn("gpu_used", data)
                if Path("/proc/meminfo").exists():
                    self.assertGreater(data["ram_total"], data["ram_used"])
            self.assertEqual(run.call_count, 1)


class ReportTests(unittest.TestCase):
    def setUp(self):
        t = self.f = test_probes.ProbeTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        t.make_weights()
        self.app = Studio(
            binary=str(t.engine),
            weights=t.weights,
            output=t.root / "custom",
            inputs=t.root / "source",
            assets=t.root / "assets",
        )
        self.addCleanup(self.app.close)
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_inconclusive_reports(self):
        self.f.engine.with_name("sd-cli.refgen-v1").unlink()
        self.f.monitor.write_text("#!/bin/sh\nexit 1\n")
        self.f.invoke(self.f.configs[6], expected=2)
        rows = [
            json.loads(line)
            for line in load_workflow(self.f.configs[6], {}).report.read_text().splitlines()
        ]
        self.assertTrue(all(r["status"] == "inconclusive" for r in rows))
        self.assertIn("Expected cache warm", rows[1]["reason"])
        self.assertIn("No GPU", rows[3]["reason"])

    def test_cached_split_restarts_only_the_failed_worker(self):
        self.enterContext(redirect_stderr(io.StringIO()))
        self.f.engine.write_text(
            self.f.engine.read_text().replace(
                '    size = int(arg("--width"))',
                """    with (Path(__file__).parent / "calls").open("a") as fp:
        print(os.getpid(), n, arg("--seed"), file=fp)
    if n > 3:
        print("CUDA error: out of memory", file=sys.stderr)
        sys.exit(9)
    size = int(arg("--width"))""",
            )
        )
        mark_worker(self.f.engine)
        job = Job(prompt="cow", count=6, auto_split=True, output=self.app.output, size=32)
        metrics = {}
        records = run_job(job, str(self.f.engine), self.f.weights, metrics=metrics)
        self.assertEqual(len(records), 6)
        self.assertEqual(metrics["chunks"], [3, 3])
        self.assertEqual(metrics["retries"], 1)
        calls = [line.split() for line in (self.f.root / "calls").read_text().splitlines()]
        self.assertEqual([row[1:] for row in calls], [["6", "42"], ["3", "42"], ["3", "45"]])
        self.assertNotEqual(calls[0][0], calls[1][0])
        self.assertEqual(calls[1][0], calls[2][0])

    def test_missing_cache_is_distinct_from_explicit_uncached_run(self):
        self.f.engine.with_name("sd-cli.refgen-v1").unlink()
        config = self.f.configs[1]
        self.f.invoke(config, expected=2)
        self.f.invoke(config, "--no-cache")
        report = load_workflow(config, {}).report
        rows = [json.loads(line) for line in report.read_text().splitlines()]
        self.assertEqual([row["status"] for row in rows], ["inconclusive", "ok"])
        self.assertIn("cache", rows[0]["reason"])

    @unittest.skipUnless(Path("/proc/meminfo").exists(), "Linux peak measurement")
    def test_final_worker_peak(self):
        self.f.engine.write_text(
            f"#!{sys.executable}\n"
            + """import os,sys,time
os.read(0,4096)
mem=bytearray(48*1024*1024)
os.write(int(sys.argv[2]),b'1')
time.sleep(5)
"""
        )
        mark_worker(self.f.engine)
        engine = Engine(str(self.f.engine), self.f.weights)
        self.addCleanup(engine.close)
        stats = engine.execute([str(self.f.engine), "test"], Job(prompt="a", measure=True))
        self.assertGreater(stats["engine_peak_mib"], 48)
