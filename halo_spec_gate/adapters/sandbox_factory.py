"""Build the sandbox adapter a run config names: Baseten, with an optional Modal fallback, or Modal alone."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from halo_spec_gate.adapters.baseten_api import BasetenApi, is_registry_reference
from halo_spec_gate.adapters.sandbox_baseten import BasetenSandboxAdapter
from halo_spec_gate.adapters.sandbox_modal import ModalSandboxAdapter
from halo_spec_gate.spec_gate_config import SpecGateSettings


def _modal_sandbox(options: dict[str, Any], workspace: dict[str, Any]) -> ModalSandboxAdapter:
    import modal  # noqa: PLC0415 - optional extra, needed only on the Modal backend

    def resolve() -> tuple[Any, Any]:
        app = modal.App.lookup(options["app"], create_if_missing=True)
        image = modal.Image.from_registry(options["image"]).pip_install("pytest==8.4.2")
        return app, image.build(app)

    # Blocking Modal calls leave the caller's event loop, and the image is built once, before the first episode.
    with ThreadPoolExecutor(max_workers=1) as pool:
        app, image = pool.submit(resolve).result()
    return ModalSandboxAdapter(
        sandbox_factory=modal.Sandbox.create,
        app=app,
        image=image,
        sandbox_timeout_s=int(options["sandbox_timeout_s"]),
        idle_timeout_s=int(options["idle_timeout_s"]),
        **workspace,
    )


def _lazy_modal_fallback(options: dict[str, Any], workspace: dict[str, Any]) -> Callable[[dict[str, Any]], Any]:
    """Opens a Modal sandbox, building the Modal adapter (an app lookup) on the first fallback, not when every Ray
    actor builds its environment."""
    built: list[ModalSandboxAdapter] = []
    lock = threading.Lock()

    def open_remote(task_spec: dict[str, Any]) -> Any:
        with lock:
            if not built:
                built.append(_modal_sandbox(options, workspace))
        return built[0].open_remote(task_spec)

    return open_remote


def build_sandbox(settings: SpecGateSettings) -> BasetenSandboxAdapter | ModalSandboxAdapter:
    options = dict(settings.sandbox)
    workspace = {k: options.pop(k) for k in ("operation_timeout_s", "interpreter") if k in options}
    if settings.sandbox_backend == "baseten":
        baseten = dict(options.pop("baseten", {}))
        image = baseten.pop("image", "baseten/base-image:latest")
        if is_registry_reference(image):
            raise ValueError(
                f"spec_gate.sandbox.baseten.image={image!r} is a registry reference, which Baseten imports again for "
                "every sandbox. Import it once and pass 'sandbox/<name>:<tag>'."
            )
        adapter_options = {
            key: baseten.pop(key)
            for key in ("cpu", "idle_ttl", "max_concurrency", "provision_command", "provision_timeout_s")
            if key in baseten
        }
        request_overhead_s = baseten.pop("request_overhead_s", 30.0)
        create_timeout_s = baseten.pop("create_timeout_s", 600.0)
        fallback = options.pop("fallback", None)
        return BasetenSandboxAdapter(
            api=BasetenApi(**baseten),
            image=image,
            cpu=adapter_options.pop("cpu", 2),
            idle_ttl=adapter_options.pop("idle_ttl", "10m"),
            create_timeout_s=create_timeout_s,
            request_overhead_s=request_overhead_s,
            fallback=None if fallback is None else _lazy_modal_fallback(fallback, workspace),
            **adapter_options,
            **workspace,
        )
    if settings.sandbox_backend == "modal":
        return _modal_sandbox(options, workspace)
    raise ValueError(f"spec_gate.sandbox_backend must be 'baseten' or 'modal', got {settings.sandbox_backend!r}.")
