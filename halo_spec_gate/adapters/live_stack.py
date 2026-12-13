"""Build the live stack (SGLang, White Circle, Baseten or Modal, the LoRA policy trainer) for ``run_benchmark --mode live``.

The run config is ``SPEC_GATE_CONFIG`` (a Halo YAML with a ``spec_gate`` block, ``spec_gate.sandbox`` holding the
backend's options); the White Circle ids may come from the environment (``resolve_spec_gate_settings``). The trainer
runs on ``SPEC_GATE_TRAINER_DEVICE``, a GPU the SGLang server does not use.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, NamedTuple

import httpx
import torch
from transformers import AutoTokenizer

from halo_spec_gate.adapters.sandbox_baseten import BasetenSandboxAdapter
from halo_spec_gate.adapters.sandbox_factory import build_sandbox
from halo_spec_gate.adapters.sandbox_modal import ModalSandboxAdapter
from halo_spec_gate.adapters.sglang_adapter import SGLangRolloutAdapter
from halo_spec_gate.adapters.sglang_weight_sync import SGLangWeightSync
from halo_spec_gate.adapters.whitecircle_adapter import WhiteCirclePolicyGateAdapter
from halo_spec_gate.contracts import SandboxLease
from halo_spec_gate.lora_trainer import LoraPolicyTrainer, build_lora_policy_trainer
from halo_spec_gate.orchestrator.runner import Verifier
from halo_spec_gate.spec_gate_config import SpecGateSettings, load_spec_gate_config


class LiveStack(NamedTuple):
    engine: SGLangRolloutAdapter
    gate: WhiteCirclePolicyGateAdapter
    sandbox: BasetenSandboxAdapter | ModalSandboxAdapter
    verifier: Verifier
    observation_encoder: Any
    trainer: LoraPolicyTrainer


class ObservationTokenizer:
    """Token ids of one tool observation plus the next assistant header, as the served chat template renders them."""

    def __init__(self, model: str, chat_template: str | None):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        if chat_template:
            with open(chat_template) as f:
                self.tokenizer.chat_template = f.read()
        self.tool_response_token = self.tokenizer.convert_tokens_to_ids("<|tool_response>")

    def encode_prompt(self, messages: Sequence[dict[str, Any]], *, tools: Sequence[dict[str, Any]]) -> Sequence[int]:
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False
        )

    def __call__(self, call: dict[str, Any], observation: dict[str, Any], last_token: int) -> Sequence[int]:
        function = call.get("function", call)
        before = [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ]
        tool = {"role": "tool", "name": function.get("name"), "tool_call_id": call.get("id")}
        tool["content"] = observation["content"]
        options = {"tokenize": True, "return_dict": False, "enable_thinking": False}
        prefix = self.tokenizer.apply_chat_template(before, **options)
        full = self.tokenizer.apply_chat_template([*before, tool], **options)
        if not prefix or prefix[-1] != self.tool_response_token or full[: len(prefix)] != prefix:
            raise ValueError("The chat template re-renders earlier turns, so a tool observation has no token delta.")
        # SGLang keeps a sampled stop token in output_ids even when it trims the token from text.
        start = len(prefix) if last_token == self.tool_response_token else len(prefix) - 1
        return full[start:]


def _verifier(sandbox, command: str, timeout_s: float) -> Verifier:
    async def verify(lease: SandboxLease, messages: Sequence[dict[str, Any]]) -> float:
        result = await sandbox.run_tool(lease, {"name": "bash", "arguments": {"command": command}}, timeout_s)
        if result["exit_code"] not in (0, 1):
            raise RuntimeError(f"Sandbox verifier exited with status {result['exit_code']}: {result['stderr']}")
        return float(result.get("exit_code") == 0)

    return verify


def _policy_trainer(halo_config: dict[str, Any], server: dict[str, Any]) -> LoraPolicyTrainer:
    """The LoRA trainer on ``SPEC_GATE_TRAINER_DEVICE``, its weight-update group formed with the server."""
    device = os.environ.get("SPEC_GATE_TRAINER_DEVICE")
    if not device:
        raise ValueError("Set SPEC_GATE_TRAINER_DEVICE to the GPU the trainer owns (e.g. cuda:1, past SGLang's GPUs).")
    sync = SGLangWeightSync(
        server["url"],
        device=torch.device(device),
        master_port=int(server["group_port"]),
        timeout_s=float(halo_config["rollout_connection_timeout"]),
    )
    trainer = build_lora_policy_trainer(halo_config, device=torch.device(device), weight_sync=sync)
    sync.connect()
    return trainer


def _gate(settings: SpecGateSettings, http: httpx.AsyncClient) -> WhiteCirclePolicyGateAdapter:
    return WhiteCirclePolicyGateAdapter(
        http=http,
        api_key=os.environ["WHITECIRCLE_API_KEY"],
        environment_id=settings.whitecircle_environment_id,
        policy_tiers=settings.policy_tiers,
        events_per_window=settings.whitecircle_events_per_s,
        state_path=settings.whitecircle_state_path,
        timeout_s=settings.whitecircle_timeout_s,
        queue_timeout_s=settings.whitecircle_queue_timeout_s,
        max_in_flight=settings.whitecircle_max_in_flight,
        max_retries=settings.whitecircle_max_retries,
    )


def build_probe_gate() -> WhiteCirclePolicyGateAdapter:
    """The run config's White Circle gate alone, for the pre-flight probe: no model, trainer or weight-update group."""
    path = os.environ.get("SPEC_GATE_CONFIG")
    if not path:
        raise ValueError("Set SPEC_GATE_CONFIG to the run config (e.g. configs/arm3_full_spec_fork.yaml).")
    _, settings = load_spec_gate_config(path)
    return _gate(settings, httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=30.0)))


def build_live_stack(seed: int) -> LiveStack:
    """Return the live adapters, the task verifier and observation encoder the orchestrator needs, and the trainer."""
    path = os.environ.get("SPEC_GATE_CONFIG")
    if not path:
        raise ValueError("Set SPEC_GATE_CONFIG to the run config (e.g. configs/arm3_full_spec_fork.yaml).")
    halo_config, settings = load_spec_gate_config(path)
    if not (settings.policy_tiers and settings.whitecircle_environment_id):
        raise ValueError("Live gating needs White Circle policy ids and an environment id (env or config).")
    servers = halo_config.get("rollout_server_configs") or ()
    if len(servers) != 1:
        raise ValueError("The live stack drives exactly one SGLang server from rollout_server_configs.")
    verify_command = settings.sandbox.get("verify_command")
    if not verify_command:
        raise ValueError("Set spec_gate.sandbox.verify_command: the task check whose exit code 0 scores 1.0.")
    if settings.sandbox_backend == "modal":
        verify_command = "PATH=/usr/local/bin:$PATH " + verify_command
    model = halo_config["model_name_or_path"]
    http = httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=30.0))
    sandbox = build_sandbox(settings)
    return LiveStack(
        engine=SGLangRolloutAdapter(
            servers[0]["url"],
            http=http,
            model=model,
            timeout_s=float(halo_config.get("request_timeout", 120)),
            reasoning_parser="gemma4",
            tool_call_parser="gemma4",
        ),
        gate=_gate(settings, http),
        sandbox=sandbox,
        verifier=_verifier(sandbox, verify_command, settings.orchestrator.tool_timeout_s),
        observation_encoder=ObservationTokenizer(model, halo_config.get("chat_template")),
        trainer=_policy_trainer(halo_config, servers[0]),
    )
