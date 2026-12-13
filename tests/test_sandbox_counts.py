"""The node-wide sandbox tally: processes add to one count and a leak is an open sandbox never released."""

import subprocess
import sys

from halo_spec_gate.sandbox_counts import SandboxCounts

ADD = """
import sys
from pathlib import Path
from halo_spec_gate.sandbox_counts import SandboxCounts
counts = SandboxCounts(Path(sys.argv[1]))
for _ in range(25):
    counts.record_open("baseten")
    counts.record_release()
counts.record_open("modal")
"""


def test_concurrent_processes_add_to_one_count_without_losing_updates(tmp_path):
    path = tmp_path / "counts.json"
    workers = [subprocess.Popen([sys.executable, "-c", ADD, str(path)]) for _ in range(4)]
    assert [worker.wait(timeout=60) for worker in workers] == [0, 0, 0, 0]

    assert SandboxCounts(path).read() == {"opened": {"baseten": 100, "modal": 4}, "released": 100, "leaked": 4}


def test_reset_clears_the_tally_and_a_corrupt_file_reads_as_empty(tmp_path):
    counts = SandboxCounts(tmp_path / "counts.json")
    counts.record_open("baseten")
    counts.reset()
    assert counts.read() == {"opened": {}, "released": 0, "leaked": 0}

    (tmp_path / "counts.json").write_text("{not json")
    assert counts.read()["leaked"] == 0
