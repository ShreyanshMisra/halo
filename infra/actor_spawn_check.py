# ruff: noqa: F821
"""Spawn the run's environment actors against a live Ray head, as the trainer does. This script executes the hook's
source as ``__main__``, the way ``torchrun -m`` runs it, so Ray pickles the registered factory the same way."""

import asyncio
import os
import sys
import time
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from thread_report import PeakThreads, report

from halo.environments.registry import resolve_environment
from halo.environments.rollouts.ray_actors import EnvironmentActor

ACTORS = 128
SETTLE_S = 10
HOOK = Path(__file__).resolve().parents[1] / "halo_spec_gate/adapters/halo_hook.py"
GUARD = 'if __name__ == "__main__":'

source = HOOK.read_text()
assert GUARD in source
exec(compile(source.replace(GUARD, "if False:"), str(HOOK), "exec"), globals())  # noqa: S102


async def spawn(registered, env_config: dict) -> list:
    """The pool's start, as ``RolloutManager.start`` runs it: inside the event loop, with a soft node affinity."""
    strategy = NodeAffinitySchedulingStrategy(
        node_id=ray.get_runtime_context().get_node_id(), soft=True, _spill_on_unavailable=True
    )
    actor_cls = EnvironmentActor.options(scheduling_strategy=strategy)
    actors = [actor_cls.remote(index, registered, env_config, None) for index in range(ACTORS)]
    await asyncio.gather(*(actor.build_scorers.remote() for actor in actors))
    return actors


def main(config: str, address: str) -> None:
    halo_config, settings = load_spec_gate_config(config)
    register_python_tasks_environment(settings)
    key = os.environ.get("WHITECIRCLE_API_KEY", "")
    name = register_spec_gate_environment(halo_config["environment_type"], settings, key)
    ray.init(address=address)
    peak = PeakThreads()
    peak.start()
    actors = asyncio.run(spawn(resolve_environment(name), {"max_turns": halo_config["max_turns"]}))
    time.sleep(SETTLE_S)
    report(peak.stop())
    sys.stdout.write(f"[actor_spawn_check] {ACTORS} actors built {name} live={len(actors)} nodes={len(ray.nodes())}\n")
    ray.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:3])
