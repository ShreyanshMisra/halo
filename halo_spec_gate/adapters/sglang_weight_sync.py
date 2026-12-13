"""Push a policy's changed weights to one SGLang server through the NCCL group the server joins as ranks 1..tp."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

GROUP_NAME_PREFIX = "spec_gate_policy_sync"
CLOSE_TIMEOUT_S = 30.0


class SGLangWeightSync:
    """One weight-update group with a server on this host. The server's update calls block until this process posts
    its broadcasts, so each runs on a worker thread while the main thread joins the collective."""

    def __init__(self, base_url: str, *, device: torch.device, master_port: int, timeout_s: float):
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)
        self._device = device
        self._port = master_port
        self._group: dist.ProcessGroup | None = None
        # Unique per connection: torch and the server both refuse a group name already registered in their process.
        self._group_name = f"{GROUP_NAME_PREFIX}_{uuid.uuid4().hex[:12]}"
        self._calls = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sglang-weight-sync")

    def connect(self) -> None:
        """Form the group as rank 0 of ``1 + tp_size``. Raises when the server refuses or does not report its TP."""
        from sglang.srt.utils.common import init_custom_process_group  # noqa: PLC0415 - SGLang image only

        response = self._http.get("/server_info")
        response.raise_for_status()
        info = response.json()
        if "tp_size" not in info:
            raise RuntimeError(f"SGLang /server_info names no tp_size (keys {sorted(info)[:20]}).")
        world_size = 1 + int(info["tp_size"])
        joining = self._calls.submit(
            self._post,
            "/init_weights_update_group",
            {
                "master_address": "127.0.0.1",
                "master_port": self._port,
                "rank_offset": 1,
                "world_size": world_size,
                "group_name": self._group_name,
                "backend": "nccl",
            },
        )
        torch.cuda.set_device(self._device)
        self._group = init_custom_process_group(
            backend="nccl",
            init_method=f"tcp://127.0.0.1:{self._port}",
            world_size=world_size,
            rank=0,
            group_name=self._group_name,
        )
        joining.result()
        logger.info("Weight-update group %r formed with %d SGLang rank(s).", self._group_name, world_size - 1)

    def push(self, named: Sequence[tuple[str, torch.Tensor]]) -> None:
        """Replace ``named`` (Hub parameter names) on the server and flush its prefix cache, so no later turn reuses
        a KV block computed under the old weights."""
        if self._group is None:
            raise RuntimeError("SGLangWeightSync.push before connect().")
        self._post("/begin_weight_update", {})
        try:
            declared = self._calls.submit(
                self._post,
                "/update_weights_from_distributed",
                {
                    "names": [name for name, _ in named],
                    "dtypes": [str(t.dtype).removeprefix("torch.") for _, t in named],
                    "shapes": [list(t.shape) for _, t in named],
                    "group_name": self._group_name,
                    "flush_cache": True,
                },
            )
            for _, tensor in named:
                dist.broadcast(tensor, src=0, group=self._group)
            declared.result()
        finally:
            self._post("/end_weight_update", {})

    def close(self) -> None:
        """Release the group on both sides, each bounded by ``CLOSE_TIMEOUT_S``. NCCL's destroy waits for the peer's
        half, so the server's destroy runs alongside ours; one after the other, ours would block for good once a
        broadcast had created the communicator."""
        group, self._group = self._group, None
        if group is not None:
            local = threading.Thread(
                target=self._destroy_local, args=(group,), name="sglang-group-destroy", daemon=True
            )
            remote = threading.Thread(target=self._destroy_remote, name="sglang-group-remote", daemon=True)
            local.start()
            remote.start()
            for thread in (remote, local):
                thread.join(CLOSE_TIMEOUT_S)
            if local.is_alive():
                logger.error(
                    "Weight-update group %r is still being destroyed after %ss; dropping it.",
                    self._group_name,
                    CLOSE_TIMEOUT_S,
                )
        self._calls.shutdown()
        self._http.close()

    @staticmethod
    def _destroy_local(group: dist.ProcessGroup) -> None:
        try:
            dist.destroy_process_group(group)
        except Exception:
            logger.exception("Destroying the trainer's half of the weight-update group failed.")

    def _destroy_remote(self) -> None:
        try:
            self._post("/destroy_weights_update_group", {"group_name": self._group_name})
        except Exception:
            logger.exception("The server's half of weight-update group %r was not destroyed.", self._group_name)

    def _post(self, route: str, body: dict[str, Any]) -> Any:
        response = self._http.post(route, json=body)
        response.raise_for_status()
        payload = response.json() if response.content else None
        if isinstance(payload, dict) and payload.get("success") is False:
            raise RuntimeError(f"SGLang {route} refused the request: {payload.get('message')}")
        return payload
