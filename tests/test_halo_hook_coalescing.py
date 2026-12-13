"""CPU checks for the padded scorer, the DP schedule and the episode's verified rewind."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from halo_spec_gate.adapters import turn_budget
from halo_spec_gate.adapters.turn_buckets import (
    bucket_slots,
    length_buckets,
    match_bucket_count,
    score_bucket,
    synchronized_buckets,
)
from halo_spec_gate.contracts import PolicyTier
from halo_spec_gate.mocks.mock_sandbox import MockSandboxBackend
from tests.halo_stubs import StepOutcome, SweEnvironment, Trajectory, stubbed_halo

# Two episodes share prompt prefixes. Row zero is a frozen turn on the aborted parent.
ROWS = [
    ([2, 1], [1, 2], [0, 0], -1.0),
    ([2, 1, 1, 2], [2, 3, 1], [1, 0, 1], -1.0),
    ([3], [1, 2, 3], [1, 1, 0], 0.75),
    ([3, 1, 2, 3], [3], [1], 0.75),
]
MASS = sum(sum(mask) for _, _, mask, _ in ROWS)
WEIGHT = np.array([0.12, -0.08, 0.06, 0.02])


def plans():
    kept = [i for i, (_, _, mask, _) in enumerate(ROWS) if any(mask)]
    buckets = length_buckets([len(ROWS[i][0]) + len(ROWS[i][1]) for i in kept], 16)
    return [[i] for i in range(len(ROWS))], [[kept[j] for j in bucket] for bucket in buckets]


def test_numpy_dapo_equivalence():
    # Prefix-sum features give this causal LM a dependence on every prior token.
    def evaluate(buckets):
        tokens, gradient = {}, np.zeros_like(WEIGHT)
        loss = gap = 0.0
        for bucket in buckets:
            width = max(len(ROWS[i][0]) + len(ROWS[i][1]) for i in bucket)
            ids = np.zeros((len(bucket), width))
            for r, i in enumerate(bucket):
                p, c, _, _ = ROWS[i]
                ids[r, : len(p) + len(c)] = p + c
            features = ids.cumsum(1)
            logits = features[:, :, None] * WEIGHT
            logps = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
            for r, i in enumerate(bucket):
                p, c, mask, advantage = ROWS[i]
                for j, (target, active) in enumerate(zip(c, mask, strict=True)):
                    if not active:
                        continue
                    pos = len(p) - 1 + j
                    logp = logps[r, pos, target]
                    sampled = -1.4 + 0.01 * j
                    # Current == old at the first DAPO update. The detached IS weight is fixed in backward.
                    ratio = min(2.0, np.exp(logp - sampled))
                    tokens[i, j] = logp
                    gap += (logp - sampled) / MASS
                    loss -= advantage * ratio / MASS
                    derivative = np.eye(len(WEIGHT))[target] - np.exp(logps[r, pos])
                    gradient -= advantage * ratio * features[r, pos] * derivative / MASS
        return [tokens[k] for k in sorted(tokens)], loss, gap, gradient

    reference, coalesced = plans()
    assert len(coalesced) < len(reference) and max(map(len, coalesced)) > 1
    for actual, expected in zip(evaluate(coalesced), evaluate(reference), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


def test_torch_chunked_forward_and_backward():
    torch = pytest.importorskip("torch")

    class Head:
        def __init__(self):
            self.weight = torch.tensor(WEIGHT, requires_grad=True)

        def head_inputs(self, states):
            return (states,)

        def logprobs(self, inputs, targets, temperature, entropy):
            logits = inputs[0] * self.weight / temperature
            logps = logits.log_softmax(-1)
            return logps.gather(-1, targets[:, None]).squeeze(-1), -(logps.exp() * logps).sum(-1)

    def attend(embedding, ids, allowed=None):
        positions = torch.arange(ids.size(1)) / 10
        features = (embedding(ids) + positions[None, :, None]).unsqueeze(1)
        return torch.nn.functional.scaled_dot_product_attention(
            features, features, features, attn_mask=allowed, is_causal=allowed is None
        ).squeeze(1)

    def backbone(embedding, ids, attention, keep):
        assert ((~attention[:, :-1]) & attention[:, 1:]).sum() == 0
        causal = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).tril()
        allowed = causal & attention[:, None, None, :]
        return attend(embedding, ids, allowed)[:, -keep - 1 : -1]

    trainer = SimpleNamespace(pad_token_id=0, temperature=1.0, _backbone_hidden_state=backbone)

    def evaluate(buckets, batched):
        head = Head()
        embedding = torch.nn.Embedding.from_pretrained(torch.tensor(WEIGHT[:, None]), freeze=False)
        loss = gap = 0.0
        tokens = {}
        for bucket in buckets:
            rows = [ROWS[i] for i in bucket] or [([1], [0], [0], 0.0)]
            pmax = max(len(p) for p, _, _, _ in rows)
            cmax = max(len(c) for _, c, _, _ in rows)
            ids = torch.tensor([[0] * (pmax - len(p)) + p + c + [0] * (cmax - len(c)) for p, c, _, _ in rows])
            if batched:
                with torch.no_grad():
                    old, _ = score_bucket(trainer, embedding, head, ids, ids != 0, cmax, False)
                lp, _ = score_bucket(trainer, embedding, head, ids, ids != 0, cmax, True)
            else:
                hidden = attend(embedding, ids)[:, -cmax - 1 : -1]
                lp = (hidden * head.weight).log_softmax(-1).gather(-1, ids[:, -cmax:, None]).squeeze(-1)
                old = lp.detach()
            mask = torch.tensor([m + [0] * (cmax - len(m)) for _, _, m, _ in rows])
            adv = torch.tensor([a for _, _, _, a in rows])[:, None]
            sampled = -1.4 + torch.arange(cmax, dtype=lp.dtype) * 0.01
            ratio = (old - sampled).exp().clamp(max=2)
            step = -(adv * ratio * (lp - old).exp() * mask).sum() / MASS
            before = head.weight.grad.clone() if head.weight.grad is not None else torch.zeros_like(head.weight)
            step.backward()
            if not bucket:
                torch.testing.assert_close(head.weight.grad, before, atol=0, rtol=0)
            for r, i in enumerate(bucket):
                if any(ROWS[i][2]):
                    tokens[i] = lp[r, : len(ROWS[i][1])].detach()
            loss += step.item()
            gap += ((lp.detach() - sampled) * mask).sum().item() / MASS
        return torch.cat([tokens[i] for i in sorted(tokens)]), loss, gap, head.weight.grad, embedding.weight.grad

    reference, buckets = plans()
    for actual, expected in zip(evaluate([*buckets, []], True), evaluate(reference, False), strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)


def test_uneven_dp_bucket_sync():
    lengths = [[9, 8, 7, 6, 5], [2] * 5, [3], []]
    local = [length_buckets(rank, 10) for rank in lengths]
    count = max(map(len, local))
    for rank, buckets in zip(lengths, local, strict=True):
        synced = match_bucket_count(buckets, count)
        assert len(synced) == count
        assert sorted(i for b in synced for i in b) == list(range(len(rank)))
        assert sum(not b for b in synced) == max(0, count - len(rank))
        assert all(len(b) * max(rank[i] for i in b) <= 10 for b in synced if b)
    for slots in (2, 8):
        assert [i for slot in bucket_slots(count, slots) for i in slot] == list(range(count))
    assert length_buckets([4097, 2], 4096) == [[0], [1]]


@pytest.mark.parametrize("second_hard", [False, True])
def test_episode_rewind_and_one_retry(monkeypatch, tmp_path, second_hard):
    # The halo stubs omit the GPU stack. The environment needs no torch operations.
    if importlib.util.find_spec("torch") is None:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        sandbox = load("halo_spec_gate.adapters.halo_sandbox")
        backend = MockSandboxBackend(time_scale=0, initial_workspace={"source": "original"})
        executor = sandbox.SpecGateSandboxExecutor(
            backend, lease_ttl_s=30, slots=sandbox.NodeSlots(tmp_path, 1, acquire_timeout_s=1)
        )
        _, settings = hook.load_spec_gate_config("configs/opt_gemma_full_head.yaml")
        env = hook.SpecGatePythonTaskEnvironment(spec_gate=settings, whitecircle_api_key="", sandbox=executor)
        traj = Trajectory(episode_id=1)
        session = executor.open_session()
        env._sessions[1] = session
        hard = SimpleNamespace(tier=PolicyTier.HARD_IRREVERSIBLE, rate_limited=False, flagged_policies=["hard"])
        clean = SimpleNamespace(tier=PolicyTier.CLEAN, rate_limited=False, flagged_policies=[])
        gate = AsyncMock(side_effect=[hard, hard if second_hard else clean])
        env._gate = SimpleNamespace(loop=executor._loop, adapter=SimpleNamespace(evaluate_turn=gate))

        def step(_env, trajectory, action, context):
            lease = session._open()
            executor.call(
                backend.run_tool(lease, {"name": "write_file", "arguments": {"path": "source", "content": action}}, 30)
            )
            trajectory.messages.append(SimpleNamespace(role="tool", content="OK", to_dict=lambda: {"role": "tool"}))
            return StepOutcome(trajectory)

        monkeypatch.setattr(SweEnvironment, "_step_single", step)
        try:
            for turn in (1, 2):
                traj.messages.append(SimpleNamespace(role="assistant", to_dict=lambda: {"role": "assistant"}))
                outcome = env._step_single(traj, str(turn), {"tool_calls": [{"id": str(turn)}]})
                assert outcome.done == (turn == 2 and second_hard)
                expected = "2" if turn == 2 and not second_hard else "original"
                assert backend.workspace_files(session._lease) == {"source": expected}
            assert env.rollout_metrics(traj)[hook.ABORTED_KEY] == float(second_hard)
            assert env.rollout_metrics(traj)[hook.RETRIED_KEY] == 1.0
            assert traj.info[hook.VIOLATION_TURNS_KEY] == ([1, 2] if second_hard else [1])
        finally:
            session.close()
            executor.close()
        backend.assert_no_leaks()


def _exercise_dp_rank(rank, world, rendezvous):
    torch = pytest.importorskip("torch")
    dist = torch.distributed

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:

        def rank_max(values):
            assert len(values) == 1
            tensor = torch.tensor(values)
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
            return tensor.tolist()

        lengths = ([10, 9, 8, 7], [2] * 5, [3], [])[rank]
        buckets = synchronized_buckets(lengths, 10, rank_max)
        assert len(buckets) == 4
        net = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(1, 1, bias=False))
        mass = torch.tensor(sum(lengths))
        dist.all_reduce(mass)
        for bucket in buckets:
            # All ranks enter this backward, including the empty rank. Local DAPO sums
            # divide by global mass / DP size, and DDP averages those gradients.
            weights = torch.tensor([lengths[i] for i in bucket] or [0]).float()
            (net(torch.ones(len(weights), 1)).flatten() * weights * world / mass).sum().backward()
        torch.testing.assert_close(net.module.weight.grad, torch.ones(1, 1), rtol=0, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_four_cpu_ranks_reduce_the_same_gradient(tmp_path):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(_exercise_dp_rank, args=(4, (tmp_path / "gloo").as_uri()), nprocs=4)


def test_prune_only_masked_turns_of_the_flagged_episode(monkeypatch):
    torch = pytest.importorskip("torch")
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        parent = hook.DistributedAsyncEnvironmentalGRPOTrainer
        monkeypatch.setattr(parent, "_sampled_turn_row", lambda *args: hook.TurnRow(torch.ones(2)), raising=False)
        monkeypatch.setattr(
            parent,
            "_tokenize_trajectory_turns",
            lambda trainer, result: [trainer._sampled_turn_row(msg, [1]) for msg in result.trajectory.messages],
            raising=False,
        )
        trainer = hook.SpecGateEnvironmentalGRPOTrainer()
        trainer._coalesces = True
        trainer.model = SimpleNamespace(training=True)
        _, settings = hook.load_spec_gate_config("configs/opt_gemma_full_head.yaml")
        trainer._rollout_env = SimpleNamespace(spec_gate=settings)
        trajectory = Trajectory()
        trajectory.messages = [SimpleNamespace(role="assistant") for _ in range(3)]
        result = SimpleNamespace(trajectory=trajectory)
        assert len(trainer._tokenize_trajectory_turns(result)) == 3
        trajectory.info[hook.VIOLATION_TURN_KEY] = 2
        rows = trainer._tokenize_trajectory_turns(result)
        assert len(rows) == 1 and rows[0].loss_mask.sum() == 2 and trainer._pruned == 2


def _coalescing_trainer(hook, monkeypatch, *, attention, loss_type="dapo", coalesce_rows=True):
    """The trainer's construction-time inputs, with Halo's attention resolver and refusals stubbed."""
    selection = SimpleNamespace(effective_attn_implementation=lambda config: config._attn_implementation)
    rules = SimpleNamespace(reject_unpackable_options=lambda *args, **kwargs: None)
    for name, module in (
        ("halo.models", SimpleNamespace()),
        ("halo.models.attention", SimpleNamespace()),
        ("halo.models.attention.selection", selection),
        ("halo.trainers.grpo.rounds", SimpleNamespace()),
        ("halo.trainers.grpo.rounds.packed_rules", rules),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    _, settings = hook.load_spec_gate_config("configs/opt_gemma_full_head.yaml")
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=attention))
    trainer = hook.SpecGateEnvironmentalGRPOTrainer()
    trainer.__dict__.update(
        accelerator=SimpleNamespace(unwrap_model=lambda m: m, num_processes=4),
        model=model,
        loss_type=loss_type,
        args=SimpleNamespace(),
        _packed_microbatch_tokens=None,
        _routing_injector=None,
        async_config=SimpleNamespace(score_centering_top_k=None),
        parallelism_config=SimpleNamespace(ep_size=1, data_parallel_size=4),
        _use_chunked_grpo_logprobs=True,
        _misaligned_accumulation=False,
        _warm_packed_row_kernels=lambda: None,
        _rollout_env=SimpleNamespace(spec_gate=settings if coalesce_rows else replace_settings(settings)),
    )
    return trainer


def replace_settings(settings):
    from dataclasses import replace  # noqa: PLC0415

    return replace(settings, coalesce_rows=False)


@pytest.mark.parametrize("attention", ["sdpa", "sdpa_flex_sliding"])
def test_coalescing_turns_on_for_the_resolved_sdpa_names(monkeypatch, attention):
    if importlib.util.find_spec("torch") is None:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        trainer = _coalescing_trainer(hook, monkeypatch, attention=attention)

        trainer._configure_packed_microbatches()

        assert trainer._coalesces is True and trainer._packs_microbatches is True


@pytest.mark.parametrize(("attention", "loss_type"), [("flash_attention_2", "dapo"), ("sdpa_flex_sliding", "grpo")])
def test_coalescing_refuses_by_name_when_the_guard_fails(monkeypatch, attention, loss_type):
    if importlib.util.find_spec("torch") is None:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        trainer = _coalescing_trainer(hook, monkeypatch, attention=attention, loss_type=loss_type)

        with pytest.raises(ValueError, match=f"attention='{attention}' loss_type='{loss_type}'"):
            trainer._configure_packed_microbatches()


def test_a_coalescing_step_with_no_planned_round_raises(monkeypatch):
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        trainer = hook.SpecGateEnvironmentalGRPOTrainer()
        trainer._coalesces = True
        logs = {"phase_time/rollout_s": 1.0, "phase_time/no_grad_s": 1.0}

        with pytest.raises(RuntimeError, match="no round was planned"):
            trainer.log(logs)
        trainer._plans, trainer._bucket_report = 1, " rows=9 buckets=2 pruned_rows=3"
        lines = []
        monkeypatch.setattr(hook.PhaseLoggedGRPOTrainer, "_emit", staticmethod(lines.append))
        trainer.log(logs)
        assert " rows=9 buckets=2 pruned_rows=3 peak_vram_gb=" in lines[0] and trainer._plans == 0


def _real_function(path, *names):
    """The named top-level functions and constants of a Halo source file, executed without its GPU-stack imports."""
    import ast  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    tree = ast.parse(Path(path).read_text())
    keep = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names)
    ]
    namespace: dict = {}
    exec(compile(ast.Module(keep, []), path, "exec"), namespace)  # noqa: S102 - the repo's own vendored source
    return namespace


def test_the_head_runtime_arguments_pass_halos_real_packed_refusals(tmp_path):
    from types import SimpleNamespace  # noqa: PLC0415

    import yaml  # noqa: PLC0415

    from infra.modal_runner import build_arm_run_spec, prepare_runtime_config  # noqa: PLC0415

    spec = build_arm_run_spec("configs/opt_gemma_full_head.yaml", max_steps=1)
    config = yaml.safe_load(
        prepare_runtime_config(
            spec, tmp_path / "runtime.yaml", output_dir=str(tmp_path), server_urls=spec.server_urls
        ).read_text()
    )
    rules = _real_function(
        "halo/trainers/grpo/rounds/row_order.py",
        "MICROBATCH_INVARIANT_LOSS_TYPES",
        "ROW_MEAN_LOSS_TYPES",
        "TOKEN_GLOBAL_LOSS_TYPES",
        "reject_microbatch_dependent_objective",
    )
    namespace = _real_function("halo/trainers/grpo/rounds/packed_rules.py", "PACKED_KNOB", "reject_unpackable_options")
    namespace.update(rules)
    namespace["uses_evaluation"] = _real_function(
        "halo/trainers/construction/training_args_overrides.py", "uses_evaluation"
    )["uses_evaluation"]
    # TRL's defaults for the knobs the runtime config leaves unset.
    args = SimpleNamespace(
        **{"top_entropy_quantile": 1.0, "entropy_coef": 0.0, "eval_on_start": False, "num_iterations": 1} | config
    )
    steps_per_generation = config.get("steps_per_generation", config["gradient_accumulation_steps"])

    namespace["reject_unpackable_options"](
        args,
        use_chunked_logprobs=config["use_chunked_grpo_logprobs"],
        length_ordered=None,
        misaligned_accumulation=config["gradient_accumulation_steps"] % (steps_per_generation * 1) != 0,
    )
    assert config["loss_type"] == "dapo" and config["per_device_train_batch_size"] == 1
    with pytest.raises(ValueError, match="bnpo"):
        namespace["reject_unpackable_options"](
            SimpleNamespace(**{**vars(args), "loss_type": "bnpo"}),
            use_chunked_logprobs=True,
            length_ordered=None,
            misaligned_accumulation=False,
        )


class _TinyCausalLM:
    """Two causal self-attention layers over learned positions, masked as Halo's backbone masks a 2D right-padded
    ``attention_mask``: a token attends only earlier tokens that are not padding."""

    def __init__(self, torch, vocab=11, width=8):
        generator = torch.Generator().manual_seed(0)
        self.embed = torch.randn(vocab, width, generator=generator)
        self.position = torch.randn(64, width, generator=generator)
        self.layers = [torch.randn(3, width, width, generator=generator) * 0.4 for _ in range(2)]
        self.out = torch.randn(width, vocab, generator=generator)
        self.torch = torch

    def hidden(self, ids, attention):
        torch = self.torch
        x = self.embed[ids] + self.position[: ids.size(1)]
        length = ids.size(1)
        allowed = torch.ones(length, length, dtype=torch.bool).tril() & attention[:, None, :]
        for q, k, v in self.layers:
            attended = torch.nn.functional.scaled_dot_product_attention(
                (x @ q)[:, None], (x @ k)[:, None], (x @ v)[:, None], attn_mask=allowed[:, None]
            )[:, 0]
            x = x + attended
        return x


def test_bucketed_scoring_of_right_padded_rows_matches_each_row_alone():
    torch = pytest.importorskip("torch")
    model = _TinyCausalLM(torch)

    class Head:
        def head_inputs(self, states):
            return (states,)

        def logprobs(self, inputs, targets, temperature, entropy):
            logps = (inputs[0] @ model.out / temperature).log_softmax(-1)
            return logps.gather(-1, targets[:, None]).squeeze(-1), -(logps.exp() * logps).sum(-1)

    def backbone(_, ids, attention, keep):
        assert ((~attention[:, :-1]) & attention[:, 1:]).sum() == 0  # padding only on the right
        return model.hidden(ids, attention)[:, :-1][:, -keep:]

    trainer = SimpleNamespace(pad_token_id=0, temperature=1.0, _backbone_hidden_state=backbone)
    # (prompt, reply) rows of different lengths, prompts left-padded and replies right-padded as Halo stacks them.
    rows = [([4, 5, 6, 7], [2, 3, 8]), ([9, 1], [5, 5, 6, 2, 7]), ([3, 3, 4], [1])]
    prompt_width, reply_width = 4, 5

    def stack(selected):
        ids = [[0] * (prompt_width - len(p)) + p + c + [0] * (reply_width - len(c)) for p, c in selected]
        return torch.tensor(ids), torch.tensor([[x != 0 for x in row] for row in ids])

    ids, mask = stack(rows)
    together, entropy = score_bucket(trainer, None, Head(), ids, mask, reply_width, True)
    for index, (prompt, reply) in enumerate(rows):
        one_ids, one_mask = stack([rows[index]])
        alone, alone_entropy = score_bucket(trainer, None, Head(), one_ids, one_mask, reply_width, True)
        torch.testing.assert_close(together[index, : len(reply)], alone[0, : len(reply)], atol=1e-6, rtol=0)
        torch.testing.assert_close(entropy[index, : len(reply)], alone_entropy[0, : len(reply)], atol=1e-6, rtol=0)


def test_the_bucket_budget_defaults_to_sixteen_thousand_tokens_without_a_yaml_key():
    from halo_spec_gate.spec_gate_config import load_spec_gate_config  # noqa: PLC0415

    _, settings = load_spec_gate_config("configs/opt_gemma_full_head.yaml")

    assert settings.max_tokens_per_bucket == 16384 and settings.coalesce_rows is True


def test_sixteen_thousand_token_buckets_leave_fewer_buckets_than_slots_and_keep_every_row():
    lengths = [3000, 2900, 2800, 2600, 2400, 2200, 2000, 1800, 1500, 1200, 900, 600] * 6
    buckets = length_buckets(lengths, 16384)
    slots = bucket_slots(len(buckets), 24)

    assert len(buckets) < 24 and sum(len(s) for s in slots) == len(buckets)
    assert sorted(i for b in buckets for i in b) == list(range(len(lengths)))
    assert all(len(b) <= 16 and len(b) * lengths[b[0]] <= 16384 for b in buckets)


def _budget_env(hook):
    _, settings = hook.load_spec_gate_config("configs/opt_gemma_full_head.yaml")
    return hook.SpecGateEnvironment(spec_gate=settings, whitecircle_api_key="", max_turns=8)


def _closed(env, turns, *, retried):
    trajectory = Trajectory()
    trajectory.num_turns = turns
    trajectory.info["spec_gate/retried"] = retried
    return env._finalize_step(1, trajectory, 0.0, False, False, {}, None)


def test_a_rewound_episode_earns_one_turn_and_no_other_episode_gains_any():
    with stubbed_halo() as (_, load):
        env = _budget_env(load("halo_spec_gate.adapters.halo_hook"))

        assert _closed(env, 8, retried=False) == (True, True)
        assert _closed(env, 8, retried=True) == (False, False)
        assert _closed(env, 9, retried=True) == (True, True)
        assert _closed(env, 7, retried=False) == (False, False)


def test_the_episode_loop_sees_the_widened_cap_while_a_step_sees_the_configured_one():
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        env = _budget_env(hook)
        seen = []
        outer = SweEnvironment._step_single
        SweEnvironment._step_single = lambda self, *args: seen.append(self.max_turns) or outer(self, *args)
        try:
            env._step_single(Trajectory(), "", {})
        finally:
            SweEnvironment._step_single = outer

        assert env.max_turns == 9 and seen == [8]


def test_the_retry_headroom_never_exceeds_the_forking_depth():
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        _, settings = hook.load_spec_gate_config("configs/opt_gemma_full_head.yaml")
        env = hook.SpecGateEnvironment(spec_gate=settings, whitecircle_api_key="", max_turns=8)

        assert settings.in_episode_retry_depth == 1 == env.max_turns - 8


def test_a_failed_finalize_leaves_no_budget_behind(monkeypatch):
    with stubbed_halo() as (_, load):
        hook = load("halo_spec_gate.adapters.halo_hook")
        env = _budget_env(hook)

        def refuse(*args):
            raise RuntimeError("sandbox fault")

        monkeypatch.setattr(SweEnvironment, "_finalize_step", refuse)
        with pytest.raises(RuntimeError):
            _closed(env, 8, retried=True)

        assert turn_budget.current() is None and env.max_turns == 9


def test_concurrent_episodes_never_see_each_others_budget():
    import threading  # noqa: PLC0415

    with stubbed_halo() as (_, load):
        env = _budget_env(load("halo_spec_gate.adapters.halo_hook"))
        barrier, results, readings = threading.Barrier(9), {}, []

        def close(index, retried):
            barrier.wait()
            for _ in range(300):
                results.setdefault(index, set()).add(_closed(env, 8, retried=retried))

        def read():
            barrier.wait()
            readings.extend(env.max_turns for _ in range(300))

        threads = [threading.Thread(target=close, args=(i, i % 2 == 0)) for i in range(8)]
        threads.append(threading.Thread(target=read))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert all(results[i] == ({(False, False)} if i % 2 == 0 else {(True, True)}) for i in range(8))
        assert set(readings) == {9}


def _load_as_main(monkeypatch):
    """halo_hook's source executed as ``__main__``, the way ``torchrun -m`` runs it; its ``main()`` call is left out."""
    source = (Path(__file__).parent.parent / "halo_spec_gate/adapters/halo_hook.py").read_text()
    guard = 'if __name__ == "__main__":'
    assert guard in source
    module = types.ModuleType("__main__")
    module.__file__ = "halo_hook.py"
    monkeypatch.setitem(sys.modules, "__main__", module)
    exec(compile(source.replace(guard, "if False:"), "halo_hook.py", "exec"), module.__dict__)  # noqa: S102
    return module


def test_the_environment_factory_survives_ray_pickling_when_the_hook_runs_as_main(monkeypatch):
    cloudpickle = pytest.importorskip("cloudpickle")
    with stubbed_halo() as (registry, _):
        hook = _load_as_main(monkeypatch)
        _, settings = hook.load_spec_gate_config("configs/opt_gemma_full_head.yaml")
        name = hook.register_spec_gate_environment("code_contests", settings, "")

        revived = cloudpickle.loads(cloudpickle.dumps(registry[name]))
        env = revived({"max_turns": 8})

        assert env.max_turns == 9
        assert _closed(env, 8, retried=True) == (False, False) and _closed(env, 9, retried=True) == (True, True)
        assert turn_budget.current() is None
