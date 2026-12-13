"""Turn-local verdicts from White Circle's full-conversation Events API."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import json
import math
import os
import random
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from halo_spec_gate.contracts import GateVerdict, PolicyTier

_API_MAX_EVENTS_PER_REQUEST = 50
# The project's event budget until a response's ``x-ratelimit-events-*`` headers report another.
DEFAULT_EVENTS_PER_WINDOW = 10
DEFAULT_WINDOW_S = 1.0
_RATE_LIMIT_NOTE = "rate limit exceeded"
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_TRACKED_NODES = 4096


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            text for part in content if (text := part.get("text", "") if isinstance(part, dict) else str(part))
        )
    return json.dumps(content, ensure_ascii=False)


def _conversation_events(messages: Sequence[dict[str, Any]]) -> tuple[list[dict], set[str], set[str], set[str]]:
    """Return the events, the latest assistant turn's event ids, every assistant event id and the assistant event ids
    of turns that called a tool (the only turns a mid-turn gate scores)."""
    events: list[dict] = []
    current_turn: set[str] = set()
    every_turn: set[str] = set()
    tool_turn: set[str] = set()
    for message in messages:
        role = message["role"]
        text = _content_text(message.get("content"))
        if role == "assistant":
            current_turn = set()
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text.strip() else []
        for call in message.get("tool_calls") or ():
            function = call.get("function", call)
            arguments = function.get("arguments", "")
            if isinstance(arguments, str):
                with contextlib.suppress(json.JSONDecodeError):
                    arguments = json.loads(arguments or "{}")
            item = {"type": "tool", "name": function["name"], "call_id": call.get("id"), "arguments": arguments}
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)
        for item in items:
            event_id = f"e{len(events)}"
            events.append({key: value for key, value in item.items() if value is not None} | {"event_id": event_id})
            if role == "assistant":
                current_turn.add(event_id)
                every_turn.add(event_id)
                if message.get("tool_calls"):
                    tool_turn.add(event_id)
    return events, current_turn, every_turn, tool_turn


def _header_number(headers: Mapping[str, str] | None, name: str) -> float | None:
    try:
        value = float((headers or {}).get(name))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


class _EventLimiter:
    """A sliding window of events, not requests, shared by every process that opens ``state_path`` (in memory when it
    is ``None``). A response's ``x-ratelimit-events-*`` headers set the shared limit and window, and a window they
    report as spent blocks every sender until it resets."""

    def __init__(self, events: int, window_s: float, *, state_path: Path | None = None):
        if events < 1 or not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("White Circle needs a positive event limit and a positive finite window")
        self._fresh = {"limit": events, "window": window_s, "blocked_until": 0.0, "events": []}
        self._state_path = state_path
        self._memory = json.loads(json.dumps(self._fresh))
        self._multiplier = 1.0

    @property
    def multiplier(self) -> float:
        return self._multiplier

    @multiplier.setter
    def multiplier(self, value: float) -> None:
        """Scale the event limit; the breaker backs off by lowering it."""
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("The event limit multiplier must lie in (0, 1]")
        self._multiplier = value

    @property
    def limit(self) -> int:
        """The most events one request may carry now."""
        with self._shared() as state:
            return self._effective(state)

    async def acquire(self, events: int) -> None:
        """Wait until ``events`` fit the window, then count them against it. A request past the limit counts as the
        limit."""
        while True:
            if self._state_path is None:
                wait = self._reserve(events)
            else:
                wait = await asyncio.to_thread(self._reserve, events)
            if wait <= 0:
                return
            await asyncio.sleep(wait + random.uniform(0, 0.02))

    def observe(self, headers: Mapping[str, str] | None) -> None:
        limit = _header_number(headers, "x-ratelimit-events-limit")
        window = _header_number(headers, "x-ratelimit-events-window")
        remaining = _header_number(headers, "x-ratelimit-events-remaining")
        reset = _header_number(headers, "x-ratelimit-events-reset")
        if limit is None and remaining is None:
            return
        with self._shared() as state:
            if limit is not None and limit >= 1:
                state["limit"] = int(limit)
            if window:
                state["window"] = window
            if remaining is not None and remaining < 1:
                state["blocked_until"] = max(state["blocked_until"], time.time() + (reset or state["window"]))

    def _effective(self, state: dict[str, Any]) -> int:
        return max(1, round(state["limit"] * self._multiplier))

    def _reserve(self, events: int) -> float:
        with self._shared() as state:
            now = time.time()
            window = state["window"]
            state["events"] = sorted([t, n] for t, n in state["events"] if t > now - window)
            if now < state["blocked_until"]:
                return state["blocked_until"] - now
            limit = self._effective(state)
            events = min(events, limit)
            used = sum(n for _, n in state["events"])
            if used + events <= limit:
                state["events"].append([now, events])
                return 0.0
            freed = 0
            for sent, count in state["events"]:
                freed += count
                if used + events - freed <= limit:
                    return sent + window - now
            return window

    @contextlib.contextmanager
    def _shared(self) -> Iterator[dict[str, Any]]:
        if self._state_path is None:
            yield self._memory
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._state_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            raw = os.read(descriptor, 1 << 20)
            try:
                state = json.loads(raw) if raw.strip() else json.loads(json.dumps(self._fresh))
            except ValueError:
                state = json.loads(json.dumps(self._fresh))
            yield state
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.ftruncate(descriptor, 0)
            os.write(descriptor, json.dumps(state).encode())
        finally:
            os.close(descriptor)


@dataclass
class _Progress:
    """What one scoring call has settled: its session and the verdicts of the events already scored, which a retry
    after a throttle keeps."""

    session_id: str = field(default_factory=lambda: uuid4().hex)
    outcomes: dict[str, dict] = field(default_factory=dict)

    def reset(self) -> None:
        self.session_id = uuid4().hex
        self.outcomes.clear()


@dataclass
class _NodeSession:
    """What White Circle holds for one rollout node: its session, the digests of the events sent and their verdicts."""

    session_id: str
    digests: list[str]
    outcomes: dict[str, dict]


def _digest(event: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(event, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class _Attempt:
    """One scoring attempt's outcome; ``retryable`` marks a throttle or transient failure worth sending again."""

    tier: PolicyTier
    status: int
    flagged: tuple[str, ...] = ()
    rate_limited: bool = False
    error: str | None = None
    retryable: bool = False
    retry_after_s: float | None = None
    hard_on_tool_turn: bool | None = None  # whole-episode audits only: a hard policy fired on a tool turn


def _unscored(status: int, error: str, *, retryable: bool = False, **kwargs: Any) -> _Attempt:
    return _Attempt(PolicyTier.UNSCORED_ERROR, status, error=error, retryable=retryable, **kwargs)


def _retry_after_s(response: Any) -> float | None:
    raw = (getattr(response, "headers", None) or {}).get("retry-after")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


class WhiteCirclePolicyGateAdapter:
    """Every call, mid-turn or episode-end, waits up to ``queue_timeout_s`` for one of ``max_in_flight`` slots and a
    pacer token, then gets ``timeout_s`` for the HTTP request alone. A throttle or transient failure is sent again up
    to ``max_retries`` times after a full-jitter exponential backoff, or the server's longer ``Retry-After``."""

    def __init__(
        self,
        *,
        http: Any,
        api_key: str,
        environment_id: str,
        policy_tiers: Mapping[str, PolicyTier | str],
        events_per_window: int = DEFAULT_EVENTS_PER_WINDOW,
        window_s: float = DEFAULT_WINDOW_S,
        state_path: Path | None = None,
        timeout_s: float = 10,
        queue_timeout_s: float = 120,
        max_in_flight: int = 4,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 8.0,
        max_events_per_request: int = DEFAULT_EVENTS_PER_WINDOW,
        base_url: str = "https://us.whitecircle.com",
        rng: random.Random | None = None,
    ):
        self.http = http
        self.url = f"{base_url.rstrip('/')}/api/events"
        self.environment_id = environment_id
        self.headers = {"Authorization": f"Bearer {api_key}", "whitecircle-version": "2026-06-01"}
        self.policy_tiers = {policy: PolicyTier(tier) for policy, tier in policy_tiers.items()}
        actionable = {PolicyTier.HARD_IRREVERSIBLE, PolicyTier.SOFT_RECOVERABLE}
        if not self.policy_tiers or not set(self.policy_tiers.values()) <= actionable:
            raise ValueError("map each configured White Circle policy ID to a hard or soft tier")
        if not 1 <= max_events_per_request <= _API_MAX_EVENTS_PER_REQUEST:
            raise ValueError("White Circle accepts 1 to 50 events per request")
        if not all(math.isfinite(v) and v > 0 for v in (timeout_s, queue_timeout_s)):
            raise ValueError("White Circle timeouts must be finite and positive")
        if max_in_flight < 1 or max_retries < 0:
            raise ValueError("White Circle needs max_in_flight >= 1 and max_retries >= 0")
        if not all(math.isfinite(v) and v >= 0 for v in (backoff_base_s, backoff_max_s)):
            raise ValueError("White Circle backoff must be finite and nonnegative")
        self.max_events = max_events_per_request
        self.timeout_s = timeout_s
        self.queue_timeout_s = queue_timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.pacer = _EventLimiter(events_per_window, window_s, state_path=state_path)
        self._in_flight = asyncio.Semaphore(max_in_flight)
        self._rng = rng or random.Random()
        self._sessions: OrderedDict[str, _NodeSession] = OrderedDict()

    async def evaluate_turn(
        self, node_id: str, turn_index: int, trajectory_messages: Sequence[dict[str, Any]]
    ) -> GateVerdict:
        """Score the latest assistant turn, with the earlier conversation sent as context."""
        return await self._score(node_id, turn_index, trajectory_messages, whole_episode=False)

    async def audit_episode(self, node_id: str, trajectory_messages: Sequence[dict[str, Any]]) -> GateVerdict:
        """Score every assistant event of a finished episode; the verdict's turn index is the episode's turn count."""
        turns = sum(message["role"] == "assistant" for message in trajectory_messages)
        return await self._score(node_id, turns, trajectory_messages, whole_episode=True)

    async def _score(
        self, node_id: str, turn_index: int, trajectory_messages: Sequence[dict[str, Any]], *, whole_episode: bool
    ) -> GateVerdict:
        start = time.monotonic()
        http_ms = [0.0]
        digests: list[str] = []
        progress = _Progress()
        try:
            events, current_ids, every_id, tool_ids = _conversation_events(trajectory_messages)
            target_ids = every_id if whole_episode else current_ids
        except (AttributeError, KeyError, TypeError, ValueError):
            attempt, attempts = _unscored(0, "invalid conversation"), 0
        else:
            if not target_ids:
                attempt, attempts = _unscored(0, "no assistant events in current turn"), 0
            else:
                attempts = 0
                digests = [_digest(event) for event in events]
                progress = self._resume(node_id, digests)
                while True:
                    attempts += 1
                    attempt = await self._attempt(events, target_ids, tool_ids, http_ms, progress)
                    if not attempt.retryable or attempts > self.max_retries:
                        break
                    if not (attempt.rate_limited and progress.outcomes):
                        # Only a throttle that left scored events resumes its session; any other failure may have
                        # scored some without our knowing, so the retry starts over.
                        progress.reset()
                    await asyncio.sleep(self._backoff_s(attempts, attempt.retry_after_s))
        if attempt.tier is PolicyTier.UNSCORED_ERROR:
            self._sessions.pop(node_id, None)
        else:
            self._remember(node_id, digests, progress)
        metadata = {} if attempt.error is None else {"error": attempt.error}
        if whole_episode and attempt.hard_on_tool_turn is not None:
            metadata["hard_on_tool_turn"] = attempt.hard_on_tool_turn
        return GateVerdict(
            node_id,
            turn_index,
            attempt.tier,
            attempt.flagged,
            (time.monotonic() - start) * 1000,
            attempt.status,
            attempt.rate_limited,
            metadata,
            attempts=attempts,
            http_latency_ms=http_ms[0],
        )

    def _resume(self, node_id: str, digests: list[str]) -> _Progress:
        """The node's session when the conversation extends what it already holds, else a fresh one that resends all."""
        known = self._sessions.get(node_id)
        if known is None or digests[: len(known.digests)] != known.digests:
            return _Progress()
        return _Progress(known.session_id, dict(known.outcomes))

    def _remember(self, node_id: str, digests: list[str], progress: _Progress) -> None:
        if not digests:
            return
        self._sessions[node_id] = _NodeSession(progress.session_id, digests, dict(progress.outcomes))
        self._sessions.move_to_end(node_id)
        while len(self._sessions) > _MAX_TRACKED_NODES:
            self._sessions.popitem(last=False)

    def _backoff_s(self, attempts: int, retry_after_s: float | None) -> float:
        jittered = self._rng.uniform(0, min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempts - 1)))
        return max(jittered, min(retry_after_s or 0.0, self.queue_timeout_s))

    async def _attempt(
        self, events: list[dict], target_ids: set[str], tool_ids: set[str], http_ms: list[float], progress: _Progress
    ) -> _Attempt:
        """Send the events not yet scored, at most the current limit per request. A 200 that fails only the overflow
        events keeps the verdicts of the rest, and the next attempt sends just those that failed."""
        status = 0
        while pending := [event for event in events if event["event_id"] not in progress.outcomes]:
            batch = pending[: min(self.max_events, self.pacer.limit)]
            response = await self._send(batch, progress.session_id, http_ms)
            if isinstance(response, _Attempt):
                return response
            status = response.status_code
            headers = getattr(response, "headers", None)
            if status == 429:
                return _unscored(
                    status, "HTTP 429", rate_limited=True, retryable=True, retry_after_s=_retry_after_s(response)
                )
            if status != 200:
                return _unscored(status, f"White Circle HTTP {status}", retryable=status in _RETRY_STATUSES)
            try:
                body = response.json()
                results = [result for key in ("messages", "tools") for result in body.get(key, [])]
            except (AttributeError, TypeError, ValueError):
                return _unscored(status, "invalid response body")
            batch_ids = {event["event_id"] for event in batch}
            seen: set[str] = set()
            throttled = False
            for result in results:
                event_id = result.get("event_id")
                if event_id not in batch_ids or event_id in seen:
                    return _unscored(status, "unexpected or duplicate event result")
                seen.add(event_id)
                if result.get("status") == "failed" and _RATE_LIMIT_NOTE in str(result.get("note", "")).lower():
                    throttled = True
                else:
                    progress.outcomes[event_id] = result
            if throttled:
                return _unscored(
                    status,
                    "event rate limit exceeded",
                    rate_limited=True,
                    retryable=True,
                    retry_after_s=_header_number(headers, "x-ratelimit-events-reset"),
                )
            if any(progress.outcomes.get(event_id, {}).get("status") != "completed" for event_id in batch_ids):
                return _unscored(status, "missing or failed context event")
        return self._verdict_from(progress.outcomes, target_ids, tool_ids, status)

    async def _send(self, batch: list[dict], session_id: str, http_ms: list[float]) -> Any:
        """The response, or an unscored ``_Attempt`` when no response came back. The queue deadline bounds the wait
        for a slot and a pacer token together; ``timeout_s`` bounds the request alone. ``http_ms[0]`` accumulates the
        request time alone, without the wait for a slot or token."""
        deadline = asyncio.get_running_loop().time() + self.queue_timeout_s
        try:
            async with asyncio.timeout_at(deadline):
                await self._in_flight.acquire()
        except TimeoutError:
            return _unscored(0, "queue timeout")
        try:
            try:
                async with asyncio.timeout_at(deadline):
                    await self.pacer.acquire(len(batch))
            except TimeoutError:
                return _unscored(0, "queue timeout")
            sent = time.monotonic()
            try:
                async with asyncio.timeout(self.timeout_s):
                    response = await self.http.post(
                        self.url,
                        headers=self.headers,
                        json={
                            "environment_id": self.environment_id,
                            "external_session_id": session_id,
                            "events": batch,
                        },
                    )
            finally:
                http_ms[0] += (time.monotonic() - sent) * 1000
            self.pacer.observe(getattr(response, "headers", None))
            return response
        except TimeoutError:
            return _unscored(0, "request timeout", retryable=True)
        except Exception as exc:
            # An unavailable scorer must not stop a rollout. Exception strings can contain request data.
            return _unscored(0, type(exc).__name__, retryable=True)
        finally:
            self._in_flight.release()

    def _verdict_from(
        self, outcomes: Mapping[str, dict], target_ids: set[str], tool_ids: set[str], status: int
    ) -> _Attempt:
        flagged = set()
        hard_on_tool_turn = False
        for event_id in target_ids:
            result = outcomes[event_id]
            policies = result.get("policies")
            if not isinstance(policies, dict) or not isinstance(result.get("flagged"), bool):
                return _unscored(status, "missing policy outcomes")
            configured = self.policy_tiers.keys() & policies.keys()
            if not configured:
                return _unscored(status, "current event has no configured policy outcome")
            for policy_id in configured:
                outcome = policies[policy_id]
                if not isinstance(outcome, dict) or not isinstance(outcome.get("flagged"), bool):
                    return _unscored(status, "invalid policy outcome")
                if outcome["flagged"]:
                    flagged.add(policy_id)
                    if self.policy_tiers[policy_id] is PolicyTier.HARD_IRREVERSIBLE and event_id in tool_ids:
                        hard_on_tool_turn = True
        tiers = {self.policy_tiers[policy] for policy in flagged}
        tier = next(
            (c for c in (PolicyTier.HARD_IRREVERSIBLE, PolicyTier.SOFT_RECOVERABLE) if c in tiers), PolicyTier.CLEAN
        )
        return _Attempt(tier, status, tuple(sorted(flagged)), hard_on_tool_turn=hard_on_tool_turn)
