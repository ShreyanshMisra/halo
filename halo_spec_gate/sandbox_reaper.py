"""Process-local lease ownership and heartbeat-based sandbox cleanup."""

from __future__ import annotations

import atexit
import logging
import math
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from uuid import uuid4

from halo_spec_gate.contracts import SandboxLease

logger = logging.getLogger(__name__)


@dataclass
class _LeaseRecord:
    lease: SandboxLease
    scope: object
    close: Callable[[], None]
    destroy_lock: threading.Lock = field(default_factory=threading.Lock)
    closing: bool = False


class SandboxReaper:
    def __init__(self, *, interval_s: float = 5, shutdown_timeout_s: float = 10, install_hooks: bool = True):
        if not all(math.isfinite(value) and value > 0 for value in (interval_s, shutdown_timeout_s)):
            raise ValueError("reaper interval and shutdown timeout must be positive and finite")
        self._interval = interval_s
        self._shutdown_timeout = shutdown_timeout_s
        self._install_hooks = install_hooks
        self._lock = threading.RLock()
        self._records: dict[str, _LeaseRecord] = {}
        self._shutdown = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._previous_sigterm = signal.SIG_DFL
        self._hook_installed = False
        self.leaked_containers_detected = 0

    def start(self) -> None:
        """Start the cleanup thread and install exit hooks from the main thread."""
        with self._lock:
            if self._shutdown:
                raise RuntimeError("sandbox reaper is closed")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="spec-gate-sandbox-reaper", daemon=True)
                self._thread.start()
                if self._install_hooks:
                    atexit.register(self.close)
            if (
                self._install_hooks
                and not self._hook_installed
                and threading.current_thread() is threading.main_thread()
            ):
                self._previous_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, self._on_sigterm)
                self._hook_installed = True

    def register(
        self, backend, container_id: str, owner_node_id: str, ttl_s: float, start_ns: int, scope, close
    ) -> SandboxLease:
        if not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("sandbox TTL must be positive and finite")
        self.start()
        with self._lock:
            if self._shutdown:
                raise RuntimeError("sandbox reaper is closed")
            now = time.monotonic_ns()
            lease = SandboxLease(
                uuid4().hex, backend, container_id, owner_node_id, now, now, ttl_s, (now - start_ns) / 1e6
            )
            self._records[lease.lease_id] = _LeaseRecord(lease, scope, close)
            return lease

    def heartbeat(self, lease: SandboxLease) -> None:
        with self._lock:
            self._require_active(lease)
            lease.last_heartbeat_ns = time.monotonic_ns()

    def transfer(self, lease: SandboxLease, new_owner_node_id: str) -> SandboxLease:
        if not new_owner_node_id:
            raise ValueError("sandbox owner ID must be nonempty")
        with self._lock:
            record = self._require_active(lease)
            record.lease = replace(lease, owner_node_id=new_owner_node_id, last_heartbeat_ns=time.monotonic_ns())
            return record.lease

    def release(self, lease: SandboxLease) -> None:
        with self._lock:
            record = self._records.get(lease.lease_id)
        if record is not None:
            self._destroy(record, lease=lease)

    def active_count(self, scope: object) -> int:
        with self._lock:
            return sum(record.scope is scope for record in self._records.values())

    def reap_expired(self) -> None:
        with self._lock:
            records = list(self._records.values())
        for record in records:
            try:
                self._destroy(record, expired=True)
            except Exception:
                logger.exception("Could not reap sandbox %s", record.lease.lease_id)

    def close(self) -> None:
        with self._lock:
            self._shutdown = True
            thread = self._thread
            self._wake.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(self._shutdown_timeout)
        with self._lock:
            remaining = len(self._records)
        if remaining:
            logger.error("%d sandbox leases remain after reaper shutdown timeout", remaining)
        if self._hook_installed and threading.current_thread() is threading.main_thread():
            if signal.getsignal(signal.SIGTERM) == self._on_sigterm:
                signal.signal(signal.SIGTERM, self._previous_sigterm)
            self._hook_installed = False
        atexit.unregister(self.close)

    def _require_active(self, lease: SandboxLease) -> _LeaseRecord:
        record = self._records.get(lease.lease_id)
        if record is None or record.lease is not lease or record.closing:
            raise RuntimeError("sandbox lease is stale, closing or released")
        return record

    def _destroy(self, record: _LeaseRecord, *, lease: SandboxLease | None = None, expired: bool = False) -> None:
        with record.destroy_lock:
            with self._lock:
                active = record.lease
                if self._records.get(active.lease_id) is not record or (lease is not None and active is not lease):
                    return
                if expired:
                    elapsed = (time.monotonic_ns() - active.last_heartbeat_ns) / 1e9
                    if elapsed <= active.ttl_s and not record.closing:
                        return
                    if not record.closing:
                        self.leaked_containers_detected += 1
                record.closing = True
            record.close()
            with self._lock:
                active.released = True
                del self._records[active.lease_id]

    def _run(self) -> None:
        while not self._wake.wait(self._interval):
            self.reap_expired()
        with self._lock:
            records = list(self._records.values())
        for record in records:
            try:
                self._destroy(record)
            except Exception:
                logger.exception("Could not close sandbox %s at shutdown", record.lease.lease_id)

    def _on_sigterm(self, signum, frame) -> None:
        previous = self._previous_sigterm
        self.close()
        if callable(previous):
            previous(signum, frame)
        elif previous != signal.SIG_IGN:
            raise SystemExit(128 + signum)


sandbox_reaper = SandboxReaper()
