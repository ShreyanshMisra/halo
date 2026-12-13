"""One torchrun rank of the Ray registration check: initialise NCCL where a GPU is visible, connect to the Ray head, hold
``ACTORS_PER_RANK`` idle actors beside the other ranks', report the container's thread use, exit cleanly."""

import os
import sys
import time

import ray
import torch
import torch.distributed as dist
from thread_report import PeakThreads, report

ACTORS_PER_RANK = 32
SETTLE_S = 10


@ray.remote
class Idle:
    def pid(self) -> int:
        return os.getpid()


def main(address: str) -> None:
    rank = os.environ["RANK"]
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        total = torch.ones(1, device="cuda")
        dist.all_reduce(total)
        sys.stdout.write(f"[ray_rank_probe] rank={rank} nccl all_reduce={total.item():.0f}\n")
    peak = PeakThreads()
    if rank == "0":
        peak.start()
    ray.init(address=address)
    actors = [Idle.remote() for _ in range(ACTORS_PER_RANK)]
    pids = ray.get([actor.pid.remote() for actor in actors])
    sys.stdout.write(f"[ray_rank_probe] rank={rank} actors={len(set(pids))} nodes={len(ray.nodes())}\n")
    if dist.is_initialized():
        dist.barrier()
    if rank == "0":
        time.sleep(SETTLE_S)
        report(peak.stop())
    if dist.is_initialized():
        dist.barrier()
    ray.shutdown()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
