"""Prompt-group affine routing of Halo's rollout servers: every sibling of a prompt goes to one server, so its prefix
stays in that server's RadixAttention cache."""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
from typing import Any

from halo.environments.rollouts.ray_actors import RolloutManager

PROMPT_ID_COLUMN = "id"
_ROUTE_KEY: ContextVar[str | None] = ContextVar("spec_gate_route_key", default=None)


def affine_server_index(key: str, server_count: int) -> int:
    """The server a prompt group lands on: a digest, since ``hash`` is salted per process and the trainer's ranks must agree."""
    if server_count < 1:
        raise ValueError(f"server_count must be positive, got {server_count}.")
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % server_count


class PromptAffineRolloutManager(RolloutManager):
    """Routes an episode by its row's ``id`` column, else by its prompt text, which every sibling shares."""

    async def _play_leased(self, prompt: str, ctx: dict | None, config: Any, adapter: str | None):
        token = _ROUTE_KEY.set(str((ctx or {}).get(PROMPT_ID_COLUMN) or prompt))
        try:
            return await super()._play_leased(prompt, ctx, config, adapter)
        finally:
            _ROUTE_KEY.reset(token)

    def _next_url(self, adapter: str | None = None) -> str:
        key = _ROUTE_KEY.get()
        if key is not None:
            # Read by the next line before any await, so concurrent episodes cannot overwrite it.
            self._url_idx = affine_server_index(key, len(self.server_urls))
        return super()._next_url(adapter)
