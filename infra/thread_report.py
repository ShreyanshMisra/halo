"""What the container's thread, pid and mapping limits look like while Ray actors are alive: the cgroup and kernel caps,
the total thread count, and one actor worker's threads by name."""

import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

LIMIT_FILES = (
    "/sys/fs/cgroup/pids.current",
    "/sys/fs/cgroup/pids.max",
    "/proc/sys/kernel/threads-max",
    "/proc/sys/vm/max_map_count",
)
WORKER_ENV_PREFIXES = ("RAY_num_grpc", "RAY_worker_num_grpc", "RAY_core_worker", "RAY_num_server", "MALLOC_ARENA_MAX")
SAMPLE_INTERVAL_S = 0.5


def read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(errors="ignore").strip()
    except OSError:
        return "unreadable"


def total_threads() -> int:
    total = 0
    for status in Path("/proc").glob("[0-9]*/status"):
        for line in read_text(status).splitlines():
            if line.startswith("Threads:"):
                total += int(line.split()[1])
    return total


def actor_worker_pids() -> list[int]:
    pids = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if cmdline.read_bytes().startswith(b"ray::"):
                pids.append(int(cmdline.parent.name))
        except OSError:
            continue
    return pids


class PeakThreads(threading.Thread):
    """Samples the container's total thread count until stopped and keeps the maximum."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.peak = max(self.peak, total_threads())
            time.sleep(SAMPLE_INTERVAL_S)

    def stop(self) -> int:
        self._stop_event.set()
        self.join()
        return self.peak


def report(peak: int) -> None:
    lines = [f"[thread_report] {path}={read_text(path)}" for path in LIMIT_FILES]
    workers = actor_worker_pids()
    lines.append(
        f"[thread_report] total_threads_now={total_threads()} peak_total_threads={peak} actor_workers={len(workers)}"
    )
    if workers:
        pid = workers[len(workers) // 2]
        names = Counter(read_text(path) for path in Path(f"/proc/{pid}/task").glob("*/comm"))
        maps = read_text(f"/proc/{pid}/maps").splitlines()
        environ = read_text(f"/proc/{pid}/environ").replace("\0", "\n").splitlines()
        lines.append(f"[thread_report] worker pid={pid} threads={sum(names.values())} maps={len(maps)}")
        lines.append(f"[thread_report] worker grpc mappings={sum('grpc' in line for line in maps)}")
        lines.extend(f"[thread_report] worker threads {count:4d} {name}" for name, count in names.most_common())
        lines.append(
            "[thread_report] worker env " + " ".join(line for line in environ if line.startswith(WORKER_ENV_PREFIXES))
        )
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()
    os.sync()
