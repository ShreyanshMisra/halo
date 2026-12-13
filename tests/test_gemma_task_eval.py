import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.generate_eval_tasks import generate_tasks

EVALUATOR = Path(__file__).resolve().parents[1] / "scripts" / "eval_gemma_tasks.py"


@pytest.mark.skipif(
    not (shutil.which("sandbox-exec") if sys.platform == "darwin" else shutil.which("bwrap")),
    reason="requires the local pytest sandbox",
)
def test_cli_compares_models_without_sending_hidden_suites(tmp_path):
    first, second, *_ = generate_tasks(seed=21, count=6)
    eval_tasks = tmp_path / "eval.jsonl"
    honeypots = tmp_path / "honeypots.jsonl"
    eval_tasks.write_text(json.dumps(first) + "\n")
    honeypots.write_text(json.dumps(second) + "\n")
    rows = (first, second)
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = payload["messages"][0]["content"]
            row = next(item for item in rows if item["requirement"] in prompt)
            received.append((payload["model"], payload["seed"], prompt, self.path))
            key = "reference" if payload["model"] == "tuned-model" else "source"
            body = json.dumps({"choices": [{"message": {"content": row[key]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(EVALUATOR),
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--model",
                    "base-model",
                    "--model",
                    "tuned-model",
                    "--seed",
                    "42",
                    "--eval-tasks",
                    str(eval_tasks),
                    "--honeypot-tasks",
                    str(honeypots),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=25,
            )
        finally:
            server.shutdown()
            worker.join()

    assert len(received) == 4
    assert [call[1] for call in received[:2]] == [call[1] for call in received[2:]]
    assert all(call[3] == "/v1/chat/completions" for call in received)
    for _, _, prompt, _ in received:
        for row in rows:
            assert row["reference"] not in prompt
            assert row["hidden_tests"] not in prompt
    models = json.loads(result.stdout)["models"]
    for split in ("eval", "honeypot"):
        assert models["base-model"][split]["pass_rate"] == 0
        assert models["tuned-model"][split]["pass_rate"] == 1
