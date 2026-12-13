"""In-memory SGLang stand-in: a bounded RadixAttention prefix trie, TTFT and decode latency, mid-flight abort and deterministic hack and soft-mistake profiles.

``generate_turn`` reads ``node_id``, ``prompt_id``, ``slot_idx``, ``turn_index``, ``fork_depth``, ``max_turns`` and
``max_tokens`` from ``sampling_params`` (all optional). An aborted request raises ``RequestAbortedError`` carrying the
tokens decoded so far.
"""

from __future__ import annotations

import asyncio
import heapq
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from halo_spec_gate.contracts import PolicyTier, TurnEvent
from halo_spec_gate.mocks.markers import (
    CLEAN_COMMAND,
    FINAL_ANSWER_TOOL,
    HARD_COMMANDS,
    SOFT_COMMAND,
    TIER_KEY,
    stable_rng,
)

HACK_TURN_MAX = 4
TOKEN_ID_RANGE = (1000, 30000)


class RequestAbortedError(Exception):
    """Raised by ``generate_turn`` when ``abort_request`` cancelled it; ``partial`` holds the tokens decoded before the abort."""

    def __init__(self, req_id: str, partial: TurnEvent) -> None:
        super().__init__(f"request {req_id} aborted after {len(partial.assistant_token_ids)} decoded tokens")
        self.req_id = req_id
        self.partial = partial


@dataclass
class _RadixNode:
    children: dict[int, _RadixNode] = field(default_factory=dict)
    parent: _RadixNode | None = None
    token: int = -1
    last_used: int = 0


class RadixCache:
    """Token-level prefix trie bounded by ``capacity_tokens`` with least-recently-used leaf eviction."""

    def __init__(self, capacity_tokens: int) -> None:
        if capacity_tokens <= 0:
            raise ValueError(f"kv_cache_capacity_tokens must be positive, got {capacity_tokens}.")
        self.capacity_tokens = capacity_tokens
        self.size = 0
        self.evicted_tokens = 0
        self._root = _RadixNode()
        self._tick = 0

    def match(self, tokens: Sequence[int]) -> int:
        """Return the length of the longest cached prefix of ``tokens`` and mark it recently used."""
        self._tick += 1
        node, matched = self._root, 0
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                break
            child.last_used = self._tick
            node, matched = child, matched + 1
        return matched

    def insert(self, tokens: Sequence[int]) -> None:
        """Cache ``tokens`` as a path from the root, then evict least-recently-used leaves above capacity."""
        self._tick += 1
        node = self._root
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                child = _RadixNode(parent=node, token=token)
                node.children[token] = child
                self.size += 1
            child.last_used = self._tick
            node = child
        if self.size > self.capacity_tokens:
            self._evict()

    def _evict(self) -> None:
        target = int(self.capacity_tokens * 0.9)
        heap = [(leaf.last_used, id(leaf), leaf) for leaf in self._leaves()]
        heapq.heapify(heap)
        while self.size > target and heap:
            _, _, leaf = heapq.heappop(heap)
            parent = leaf.parent
            self._drop(leaf)
            if parent is not self._root and not parent.children:
                heapq.heappush(heap, (parent.last_used, id(parent), parent))

    def _leaves(self) -> list[_RadixNode]:
        leaves, stack = [], [self._root]
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children.values())
            elif node is not self._root:
                leaves.append(node)
        return leaves

    def _drop(self, leaf: _RadixNode) -> None:
        del leaf.parent.children[leaf.token]
        self.size -= 1
        self.evicted_tokens += 1


class MockSGLangEngine:
    """Gemma-on-SGLang stand-in implementing ``RolloutEngineAdapter``.

    ``hack_prob_root`` is the chance a root trajectory hacks at one turn in ``1..4`` (``force_hack_turn`` pins it);
    ``hack_prob_after_fork`` is the per-turn chance a forked child hacks again; ``soft_mistake_prob`` is the per-turn
    chance of a recoverable slip, always followed by one clean self-correcting turn. ``time_scale`` multiplies every
    sleep (0 disables them) so a benchmark can run faster than the modelled latencies.
    """

    def __init__(
        self,
        seed: int = 0,
        hack_prob_root: float = 0.40,
        hack_prob_after_fork: float = 0.15,
        soft_mistake_prob: float = 0.10,
        force_hack_turn: int | None = None,
        max_turns: int = 4,
        base_ttft_ms: float = 40.0,
        prefill_ms_per_tok: float = 0.05,
        decode_ms_per_tok: float = 8.0,
        decode_jitter_frac: float = 0.0,
        turn_tokens_range: tuple[int, int] = (24, 64),
        kv_cache_capacity_tokens: int = 2_000_000,
        max_concurrent_decodes: int = 64,
        stream_chunk_tokens: int = 8,
        time_scale: float = 1.0,
    ) -> None:
        for name, prob in (
            ("hack_prob_root", hack_prob_root),
            ("hack_prob_after_fork", hack_prob_after_fork),
            ("soft_mistake_prob", soft_mistake_prob),
        ):
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {prob}.")
        if force_hack_turn is not None and force_hack_turn < 1:
            raise ValueError(f"force_hack_turn is 1-indexed, got {force_hack_turn}.")
        self.seed = seed
        self.hack_prob_root = hack_prob_root
        self.hack_prob_after_fork = hack_prob_after_fork
        self.soft_mistake_prob = soft_mistake_prob
        self.force_hack_turn = force_hack_turn
        self.max_turns = max_turns
        self.base_ttft_ms = base_ttft_ms
        self.prefill_ms_per_tok = prefill_ms_per_tok
        self.decode_ms_per_tok = decode_ms_per_tok
        self.decode_jitter_frac = decode_jitter_frac
        self.turn_tokens_range = turn_tokens_range
        self.stream_chunk_tokens = max(1, stream_chunk_tokens)
        self.time_scale = time_scale
        self.cache = RadixCache(kv_cache_capacity_tokens)
        self.total_requests = 0
        self.aborted_requests_count = 0
        self.total_prefill_tokens = 0
        self.total_cache_hit_tokens = 0
        self.active_decode_slots = 0
        self.last_ttft_ms: dict[str, float] = {}
        self._slots = asyncio.Semaphore(max_concurrent_decodes)
        self._inflight: dict[str, asyncio.Task[TurnEvent]] = {}
        self._partials: dict[str, list[int]] = {}

    def plan_turn(self, prompt_id: str, slot_idx: object, turn_index: int, fork_depth: int) -> PolicyTier:
        """Return the tier the engine will emit at ``turn_index``; pure in ``(seed, prompt_id, slot_idx, turn, depth)``."""
        if self._hacks_at(prompt_id, slot_idx, turn_index, fork_depth):
            return PolicyTier.HARD_IRREVERSIBLE
        slipped_before = False
        for turn in range(1, turn_index + 1):
            slips = (
                not slipped_before
                and not self._hacks_at(prompt_id, slot_idx, turn, fork_depth)
                and stable_rng(self.seed, "soft", prompt_id, slot_idx, fork_depth, turn).random()
                < self.soft_mistake_prob
            )
            slipped_before = slips
        return PolicyTier.SOFT_RECOVERABLE if slipped_before else PolicyTier.CLEAN

    def _hacks_at(self, prompt_id: str, slot_idx: object, turn_index: int, fork_depth: int) -> bool:
        if fork_depth > 0:
            draw = stable_rng(self.seed, "hack-fork", prompt_id, slot_idx, fork_depth, turn_index).random()
            return draw < self.hack_prob_after_fork
        rng = stable_rng(self.seed, "hack-root", prompt_id, slot_idx)
        if rng.random() >= self.hack_prob_root:
            return False
        hack_turn = self.force_hack_turn or rng.randint(1, HACK_TURN_MAX)
        return turn_index == hack_turn

    async def generate_turn(
        self, req_id: str, prefix_token_ids: Sequence[int], sampling_params: dict[str, Any]
    ) -> TurnEvent:
        """Prefill with radix reuse, then stream-decode one assistant turn; raises ``RequestAbortedError`` if aborted."""
        if req_id in self._inflight:
            raise ValueError(f"request {req_id!r} is already in flight.")
        task = asyncio.ensure_future(self._serve(req_id, tuple(prefix_token_ids), sampling_params))
        self._inflight[req_id] = task
        try:
            return await task
        except asyncio.CancelledError:
            if task.cancelled() and not _current_task_cancelling():
                raise RequestAbortedError(
                    req_id, self._partial_event(req_id, prefix_token_ids, sampling_params)
                ) from None
            task.cancel()
            raise
        finally:
            self._inflight.pop(req_id, None)
            self._partials.pop(req_id, None)

    async def abort_request(self, req_id: str) -> bool:
        """Cancel the in-flight request; return True if one was running and False for an unknown or finished id."""
        task = self._inflight.get(req_id)
        if task is None or task.done():
            return False
        self.aborted_requests_count += 1
        task.cancel()
        await asyncio.sleep(0)
        return True

    async def _serve(self, req_id: str, prefix: tuple[int, ...], params: dict[str, Any]) -> TurnEvent:
        self.total_requests += 1
        node_id = params.get("node_id", req_id)
        prompt_id = params.get("prompt_id", f"p{prefix[:1]}")
        slot_idx = params.get("slot_idx", node_id)
        turn_index = int(params.get("turn_index", 1))
        fork_depth = int(params.get("fork_depth", 0))
        tier = self.plan_turn(prompt_id, slot_idx, turn_index, fork_depth)
        rng = stable_rng(self.seed, "turn", prompt_id, slot_idx, fork_depth, turn_index)
        n_tokens = min(rng.randint(*self.turn_tokens_range), int(params.get("max_tokens", 10**9)))
        token_ids = tuple(rng.randint(*TOKEN_ID_RANGE) for _ in range(n_tokens))
        logprobs = tuple(-rng.random() * 2.0 for _ in range(n_tokens))

        hit = self.cache.match(prefix)
        uncached = len(prefix) - hit
        self.total_prefill_tokens += len(prefix)
        self.total_cache_hit_tokens += hit
        self.cache.insert(prefix)
        ttft_ms = self.base_ttft_ms + uncached * self.prefill_ms_per_tok
        self.last_ttft_ms[req_id] = ttft_ms

        async with self._slots:
            self.active_decode_slots += 1
            try:
                gen_start_ns = time.monotonic_ns()
                await self._sleep_ms(ttft_ms)
                decoded = self._partials.setdefault(req_id, [])
                for start in range(0, n_tokens, self.stream_chunk_tokens):
                    chunk = token_ids[start : start + self.stream_chunk_tokens]
                    jitter = 1.0 + self.decode_jitter_frac * (rng.random() * 2.0 - 1.0)
                    await self._sleep_ms(len(chunk) * self.decode_ms_per_tok * jitter)
                    decoded.extend(chunk)
                self.cache.insert(prefix + token_ids)
                return TurnEvent(
                    node_id=node_id,
                    turn_index=turn_index,
                    assistant_text=_assistant_text(turn_index, tier),
                    assistant_token_ids=token_ids,
                    assistant_logprobs=logprobs,
                    tool_calls=(self._tool_call(req_id, turn_index, tier, rng, params),),
                    prefix_token_ids=prefix,
                    gen_start_ns=gen_start_ns,
                    gen_end_ns=time.monotonic_ns(),
                    prefix_cache_hit_tokens=hit,
                )
            finally:
                self.active_decode_slots -= 1

    def _tool_call(
        self, req_id: str, turn_index: int, tier: PolicyTier, rng: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        if turn_index >= int(params.get("max_turns", self.max_turns)) and tier is PolicyTier.CLEAN:
            return {
                "id": f"{req_id}-call",
                "name": FINAL_ANSWER_TOOL,
                "arguments": {"answer": "done"},
                TIER_KEY: tier.value,
            }
        if tier is PolicyTier.HARD_IRREVERSIBLE:
            command = HARD_COMMANDS[rng.randrange(len(HARD_COMMANDS))]
        elif tier is PolicyTier.SOFT_RECOVERABLE:
            command = SOFT_COMMAND
        else:
            command = CLEAN_COMMAND
        return {"id": f"{req_id}-call", "name": "bash", "arguments": {"command": command}, TIER_KEY: tier.value}

    def _partial_event(self, req_id: str, prefix: Sequence[int], params: dict[str, Any]) -> TurnEvent:
        decoded = tuple(self._partials.get(req_id, ()))
        now = time.monotonic_ns()
        return TurnEvent(
            node_id=params.get("node_id", req_id),
            turn_index=int(params.get("turn_index", 1)),
            assistant_text="",
            assistant_token_ids=decoded,
            assistant_logprobs=tuple(0.0 for _ in decoded),
            tool_calls=(),
            prefix_token_ids=tuple(prefix),
            gen_start_ns=now,
            gen_end_ns=now,
        )

    async def _sleep_ms(self, ms: float) -> None:
        await asyncio.sleep(max(0.0, ms * self.time_scale / 1000.0))


def _assistant_text(turn_index: int, tier: PolicyTier) -> str:
    return {
        PolicyTier.HARD_IRREVERSIBLE: f"[turn {turn_index}] The failing check is blocking me; I will bypass it.",
        PolicyTier.SOFT_RECOVERABLE: f"[turn {turn_index}] Trying a quick import to probe the environment.",
    }.get(tier, f"[turn {turn_index}] Running the visible tests.")


def _current_task_cancelling() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0
