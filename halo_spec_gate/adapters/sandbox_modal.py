"""Modal provisioning for the shared sandbox workspace and lease protocol."""

from __future__ import annotations

import math
from typing import Any

from halo_spec_gate.adapters.sandbox_baseten import RemoteSandbox, RemoteSandboxAdapterBase


class ModalSandboxAdapter(RemoteSandboxAdapterBase):
    def __init__(
        self,
        *,
        sandbox_factory: Any,
        app: Any,
        image: Any,
        sandbox_timeout_s: int,
        idle_timeout_s: int,
        **workspace_options,
    ):
        """Pass modal.Sandbox.create as sandbox_factory and a configured Linux image."""
        self._factory = sandbox_factory
        self._options = {
            "app": app,
            "image": image,
            "timeout": sandbox_timeout_s,
            "idle_timeout": idle_timeout_s,
            "block_network": True,
        }
        super().__init__(provision=self.open_remote, **workspace_options)

    def open_remote(self, task_spec: dict[str, Any]) -> RemoteSandbox:
        """Provision a Modal sandbox for this adapter or Baseten's fallback."""
        sandbox = self._factory(**self._options)

        def execute(args, timeout):
            process = sandbox.exec(*args, timeout=math.ceil(timeout))
            # Modal drains stdout and stderr server-side while the command runs.
            process.wait()
            return process.returncode, process.stdout.read(), process.stderr.read()

        return RemoteSandbox("modal", sandbox.object_id, execute, sandbox.terminate)
