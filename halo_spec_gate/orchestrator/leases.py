"""Own sandbox handles until the backend acknowledges their release."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from halo_spec_gate.contracts import SandboxBackendAdapter, SandboxLease

logger = logging.getLogger(__name__)


async def _settle[T](task: asyncio.Task[T]) -> T:
    """Delay caller cancellation until a backend ownership operation has settled."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


@dataclass
class _Entry:
    lease: SandboxLease
    owner: asyncio.Task[Any]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    expired: bool = False


class LeasePool:
    """Track one orchestrator's leases on its event loop. The backend owns the remote TTL."""

    def __init__(
        self,
        sandbox: SandboxBackendAdapter,
        *,
        ttl_s: float,
        reaper_interval_s: float,
        on_zombie: Callable[[int, SandboxLease], None] | None = None,
    ) -> None:
        if not all(math.isfinite(v) and v > 0 for v in (ttl_s, reaper_interval_s)):
            raise ValueError("Sandbox TTL and reaper interval must be finite and positive.")
        self.backend = sandbox
        self.ttl_s = ttl_s
        self.interval = reaper_interval_s
        self.on_zombie = on_zombie
        self.leaked_containers_detected = 0
        self._entries: dict[str, _Entry] = {}
        self._acquiring: set[asyncio.Task[SandboxLease]] = set()
        self._closed = asyncio.Event()
        self._reaper: asyncio.Task[None] | None = None

    async def acquire(self, owner_node_id: str, task_spec: dict[str, Any]) -> SandboxLease:
        if self._closed.is_set():
            raise RuntimeError("Lease pool has shut down.")
        owner = asyncio.current_task()
        assert owner is not None
        task = asyncio.create_task(self._acquire(owner, owner_node_id, task_spec))
        self._acquiring.add(task)
        try:
            return await _settle(task)
        except asyncio.CancelledError:
            if not task.cancelled() and task.exception() is None:
                await self.release(task.result())
            raise
        finally:
            self._acquiring.discard(task)

    def adopt(self, lease: SandboxLease) -> None:
        """Register an externally acquired handle for cleanup on this event loop."""
        if self._closed.is_set():
            raise RuntimeError("Lease pool has shut down.")
        owner = asyncio.current_task()
        assert owner is not None
        if lease.lease_id not in self._entries and not lease.released:
            self._register(lease, owner)

    def heartbeat(self, lease: SandboxLease) -> None:
        entry = self._entries.get(lease.lease_id)
        if entry is None or entry.expired or entry.lease is not lease:
            raise RuntimeError(f"Sandbox lease {lease.lease_id} is no longer owned by this rollout.")
        entry.lease.last_heartbeat_ns = time.monotonic_ns()

    async def transfer(self, lease: SandboxLease, new_owner_node_id: str) -> SandboxLease:
        entry = self._entries[lease.lease_id]
        async with entry.lock:
            self.heartbeat(lease)

            async def change_owner() -> SandboxLease:
                updated = await self.backend.transfer_ownership(lease, new_owner_node_id)
                if updated.lease_id != lease.lease_id or updated.owner_node_id != new_owner_node_id:
                    raise RuntimeError("Sandbox transfer returned an inconsistent lease or owner.")
                if updated is not lease:
                    lease.released = True
                entry.lease = updated
                updated.last_heartbeat_ns = time.monotonic_ns()
                return updated

            return await _settle(asyncio.create_task(change_owner()))

    async def release(self, lease: SandboxLease) -> None:
        """Release the lineage's current handle, even after an interrupted transfer."""
        entry = self._entries.get(lease.lease_id)
        if entry is None:
            return
        await _settle(asyncio.create_task(self._release(entry)))

    async def shutdown_and_reap(self) -> None:
        self._closed.set()
        await _settle(asyncio.create_task(self._drain()))

    async def _acquire(self, owner: asyncio.Task[Any], owner_node_id: str, task_spec: dict[str, Any]) -> SandboxLease:
        lease = await self.backend.acquire(owner_node_id, task_spec, self.ttl_s)
        self._register(lease, owner)
        if self._closed.is_set():
            await self.release(lease)
            raise RuntimeError("Lease pool shut down during acquisition.")
        return lease

    def _register(self, lease: SandboxLease, owner: asyncio.Task[Any]) -> None:
        if lease.lease_id in self._entries:
            raise RuntimeError(f"Backend issued duplicate sandbox lease {lease.lease_id}.")
        self._entries[lease.lease_id] = _Entry(lease, owner)
        self.heartbeat(lease)
        if self._reaper is None:
            self._reaper = asyncio.create_task(self._reap())

    async def _release(self, entry: _Entry) -> None:
        async with entry.lock:
            key = entry.lease.lease_id
            if self._entries.get(key) is entry:
                await self.backend.release(entry.lease)
                entry.lease.released = True
                del self._entries[key]

    async def _reap(self) -> None:
        while not self._closed.is_set():
            try:
                await asyncio.wait_for(self._closed.wait(), timeout=self.interval)
                return
            except TimeoutError:
                pass
            now = time.monotonic_ns()
            for entry in tuple(self._entries.values()):
                if self._entries.get(entry.lease.lease_id) is not entry:
                    continue
                stale = now - entry.lease.last_heartbeat_ns >= entry.lease.ttl_s * 1e9
                if not (entry.expired or stale or entry.owner.done()):
                    continue
                if not entry.expired:
                    entry.expired = True
                    self.leaked_containers_detected += 1
                    if not entry.owner.done():
                        entry.owner.cancel()
                    if self.on_zombie is not None:
                        self.on_zombie(self.leaked_containers_detected, entry.lease)
                try:
                    await self._release(entry)
                except Exception:
                    logger.exception("Could not reap sandbox %s, will retry", entry.lease.lease_id)

    async def _drain(self) -> None:
        if self._acquiring:
            # Each acquire waiter receives its own provisioning error.
            await asyncio.gather(*tuple(self._acquiring), return_exceptions=True)
        errors: list[BaseException] = []
        if self._reaper is not None:
            (result,) = await asyncio.gather(self._reaper, return_exceptions=True)
            if isinstance(result, BaseException):
                errors.append(result)
        # Retry only unacknowledged releases. Confirmed releases are removed under the entry lock.
        for attempt in range(2):
            results = await asyncio.gather(
                *(self._release(entry) for entry in tuple(self._entries.values())), return_exceptions=True
            )
            failures = [error for error in results if isinstance(error, BaseException)]
            if not failures:
                break
            if attempt:
                errors.extend(failures)
            else:
                logger.warning("Retrying release of %d sandbox leases", len(failures))
        if errors:
            raise BaseExceptionGroup("Failed to release sandbox leases", errors)
