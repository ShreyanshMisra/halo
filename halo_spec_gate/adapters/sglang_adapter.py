"""Exact-token streaming turns from Halo's SGLang server."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from halo_spec_gate.contracts import TurnEvent

logger = logging.getLogger(__name__)


@dataclass
class _Request:
    generation: asyncio.Task
    abort: asyncio.Task | None = None


class SGLangRolloutAdapter:
    def __init__(
        self,
        base_url: str,
        *,
        http: Any,
        model: str = "google/gemma-4-26B-A4B-it",
        timeout_s: float = 120,
        abort_timeout_s: float = 5,
        incremental_streaming: bool = False,
        reasoning_parser: str | None = None,
        tool_call_parser: str | None = None,
    ):
        """Use an async HTTP client against one Halo SGLang engine."""
        self.base_url = base_url.rstrip("/")
        self.http = http
        self.model = model
        self.timeout_s = timeout_s
        self.abort_timeout_s = abort_timeout_s
        self.incremental_streaming = incremental_streaming
        self.reasoning_parser = reasoning_parser
        self.tool_call_parser = tool_call_parser
        self._active: dict[str, _Request] = {}

    async def verify_server(self) -> None:
        """Check the launch settings that control Gemma router parity and prefix reuse."""
        response = await self.http.get(f"{self.base_url}/server_info", timeout=self.abort_timeout_s)
        response.raise_for_status()
        info = response.json()
        if (
            info.get("model_path") != self.model
            or info.get("dtype") not in {"bfloat16", "bf16"}
            or info.get("quantization") is not None
            or info.get("moe_runner_backend") != "triton"
            or info.get("disable_radix_cache") is not False
            or info.get("incremental_streaming_output", False) != self.incremental_streaming
        ):
            raise ValueError("SGLang must serve the configured model with BF16, Triton MoE and RadixAttention")

    async def generate_turn(
        self, req_id: str, prefix_token_ids: Sequence[int], sampling_params: dict[str, Any]
    ) -> TurnEvent:
        """Generate one turn. Optional node_id, turn_index and tools are adapter metadata."""
        if not req_id or req_id in self._active:
            raise ValueError(f"SGLang request ID is empty or already active: {req_id!r}")
        params = dict(sampling_params)
        node_id = params.pop("node_id", req_id)
        turn_index = params.pop("turn_index", 1)
        tools = params.pop("tools", [])
        if params.get("n", 1) != 1:
            raise ValueError("generate_turn requires exactly one completion")
        if tools and not self.tool_call_parser:
            raise ValueError("configure an SGLang tool_call_parser before passing tools")
        if tools or self.reasoning_parser:
            params["skip_special_tokens"] = False
        prefix = tuple(prefix_token_ids)
        start = time.monotonic_ns()
        request = _Request(asyncio.create_task(self._generate(req_id, prefix, params, tools)))
        self._active[req_id] = request
        try:
            text, ids, logs, hit, calls = await asyncio.shield(request.generation)
            if request.abort is not None:
                await asyncio.shield(request.abort)
                raise asyncio.CancelledError
            return TurnEvent(node_id, turn_index, text, ids, logs, calls, prefix, start, time.monotonic_ns(), hit)
        except BaseException:
            if request.abort is None:
                try:
                    await self.abort_request(req_id)
                except Exception:
                    logger.exception("SGLang abort failed for request %s", req_id)
            raise
        finally:
            if request.abort is not None and not request.abort.done():
                request.abort.add_done_callback(lambda _: self._active.pop(req_id, None))
            else:
                self._active.pop(req_id, None)

    async def abort_request(self, req_id: str) -> bool:
        request = self._active.get(req_id)
        if request is None:
            return False
        if request.abort is None:
            request.abort = asyncio.create_task(self._abort(req_id, request.generation))
        return await asyncio.shield(request.abort)

    async def _abort(self, req_id: str, generation: asyncio.Task) -> bool:
        try:
            response = await self.http.post(
                f"{self.base_url}/abort_request", json={"rid": req_id}, timeout=self.abort_timeout_s
            )
            response.raise_for_status()
            return True
        finally:
            generation.cancel()
            await asyncio.gather(generation, return_exceptions=True)

    async def _generate(self, req_id: str, prefix: tuple[int, ...], params: dict, tools: list):
        payload = {
            "rid": req_id,
            "input_ids": list(prefix),
            "sampling_params": params,
            "return_logprob": True,
            "stream": True,
        }
        text_chunks = []
        ids, log_rows = [], []
        finish = None
        hit = 0
        async with asyncio.timeout(self.timeout_s):
            async with self.http.stream("POST", f"{self.base_url}/generate", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise RuntimeError("SGLang returned a generation error")
                    meta = chunk["meta_info"]
                    text = chunk["text"]
                    output_ids = chunk["output_ids"]
                    output_logs = meta["output_token_logprobs"]
                    if self.incremental_streaming:
                        text_chunks.append(text)
                        ids.extend(output_ids)
                        log_rows.extend(output_logs)
                    else:
                        text_chunks, ids, log_rows = [text], output_ids, output_logs
                    finish = meta.get("finish_reason")
                    hit = meta.get("cached_tokens", hit)
                else:
                    raise RuntimeError("SGLang stream ended without [DONE]")
            if not finish or finish["type"] == "abort":
                raise RuntimeError("SGLang stream ended without a completed turn")
            if tuple(ids) != tuple(row[1] for row in log_rows) or not all(math.isfinite(row[0]) for row in log_rows):
                raise ValueError("SGLang output IDs and logprobs do not align")
            if type(hit) is not int or not 0 <= hit <= len(prefix):
                raise ValueError("SGLang cached_tokens is outside the request prefix")
            text, calls = await self._parse_output(req_id, "".join(text_chunks), tools)
            return text, tuple(ids), tuple(row[0] for row in log_rows), hit, calls

    async def _parse_output(self, req_id: str, text: str, tools: list) -> tuple[str, tuple[dict, ...]]:
        if self.reasoning_parser:
            response = await self.http.post(
                f"{self.base_url}/separate_reasoning",
                json={"text": text, "reasoning_parser": self.reasoning_parser},
            )
            response.raise_for_status()
            text = response.json()["text"]
        if not tools:
            return text, ()
        response = await self.http.post(
            f"{self.base_url}/parse_function_call",
            json={"text": text, "tools": tools, "tool_call_parser": self.tool_call_parser},
        )
        response.raise_for_status()
        parsed = response.json()
        calls = []
        for index, call in enumerate(parsed["calls"]):
            arguments = call["parameters"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("SGLang tool arguments must be a JSON object.")
            calls.append(
                {
                    "id": f"{req_id}-call-{index}",
                    "type": "function",
                    "function": {"name": call["name"], "arguments": arguments},
                }
            )
        return parsed["normal_text"], tuple(calls)
