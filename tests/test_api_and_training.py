"""End-to-end HTTP API tests (live Uvicorn) and Training/Benchmark pipeline tests."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from prompt_architect.api import create_app
from training.evaluate import run_benchmark
from training.generate_dataset import generate_datasets
from training.train_lora import load_config, run_training


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict | list]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestLiveAPIAndTrainingPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.port = _free_port()
        app = create_app(db_path=Path(self._tmp.name) / "api_test.db")
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"
        for _ in range(40):
            try:
                status, _ = _http_json(f"{self.base}/api/health")
                if status == 200:
                    break
            except Exception:
                time.sleep(0.05)

    def tearDown(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=3)
        self._tmp.cleanup()

    def test_full_http_studio_flow(self) -> None:
        # 1. Studio HTML page loads cleanly
        with urllib.request.urlopen(f"{self.base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("PromptArchitect", html)

        # 2. Kickoff compile via POST /api/compile
        status, kickoff = _http_json(
            f"{self.base}/api/compile",
            method="POST",
            payload={
                "raw_input": "I want to build a lightweight CLI backup tool in Go that encrypts archives locally.",
                "project_name": "VaultCLI",
                "target_model": "gpt",
            },
        )
        self.assertEqual(status, 200)
        assert isinstance(kickoff, dict)
        pid = kickoff["project"]["project_id"]
        self.assertGreater(kickoff["score_lift"], 35.0)

        # 3. Continue compile via POST /api/compile
        status, cont = _http_json(
            f"{self.base}/api/compile",
            method="POST",
            payload={
                "raw_input": "Now let's add incremental snapshots and verify restore checksums.",
                "project_id": pid,
                "target_model": "coding_agent",
            },
        )
        self.assertEqual(status, 200)
        assert isinstance(cont, dict)
        self.assertEqual(cont["turn"]["mode"], "continue")
        self.assertEqual(cont["turn"]["turn_number"], 2)

        # 4. List & delete project
        status, projects = _http_json(f"{self.base}/api/projects")
        self.assertEqual(status, 200)
        assert isinstance(projects, list)
        self.assertEqual(len(projects), 1)

        status, deleted = _http_json(f"{self.base}/api/projects/{pid}", method="DELETE")
        self.assertEqual(status, 200)
        assert isinstance(deleted, dict)
        self.assertTrue(deleted["deleted"])

    def test_dataset_generation_dry_run_training_and_benchmark(self) -> None:
        out_dir = Path(self._tmp.name) / "data"
        counts = generate_datasets(out_dir)
        self.assertGreaterEqual(counts["sft_examples"], 15)
        self.assertEqual(counts["sft_examples"], counts["dpo_pairs"])

        cfg = load_config(ROOT / "training" / "configs" / "qlora_8b.yaml")
        run_training(cfg, out_dir / "sft_dataset.jsonl", "sft", Path(self._tmp.name) / "out_sft", dry_run=True)
        run_training(cfg, out_dir / "dpo_dataset.jsonl", "dpo", Path(self._tmp.name) / "out_dpo", dry_run=True)

        report = run_benchmark(out_dir / "bench.json")
        self.assertGreater(report["average_compiled_score"], 90.0)
        self.assertGreater(report["average_score_lift"], 50.0)


if __name__ == "__main__":
    unittest.main()
