"""The Halo-bound adapters against a stub ``halo``: the sandbox session over a real shell, the task environment's
seeding and grading, prompt-affine routing and the hook that wires both arms."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from halo_spec_gate.python_task_rows import CONTEXT_FIELDS, SOLUTION_FILE, TASK_SYSTEM_PROMPT, TESTS_FILE, prepare_rows
from halo_spec_gate.spec_gate_config import load_spec_gate_config
from tests.halo_stubs import SandboxResult, Trajectory, stubbed_halo

TRAIN = Path("data/train_tasks.jsonl")


@pytest.fixture
def halo():
    with stubbed_halo() as (registry, load):
        yield SimpleNamespace(registry=registry, load=load)


class ShellAdapter:
    """Answers ``run_tool`` as the sandbox adapter does, by running each command in a real shell in ``cwd``."""

    def __init__(self, cwd, backend="baseten"):
        self.cwd = cwd
        self.backend = backend
        self.acquired, self.released, self.fail = [], [], None

    async def acquire(self, owner, task_spec, ttl_s):
        self.acquired.append(ttl_s)
        return SimpleNamespace(lease_id=f"lease-{len(self.acquired)}", backend=self.backend)

    async def run_tool(self, lease, tool_call, timeout_s):
        if self.fail:
            raise self.fail
        done = subprocess.run(
            ["bash", "-c", tool_call["command"]], cwd=self.cwd, capture_output=True, text=True, timeout=timeout_s
        )
        return {"exit_code": done.returncode, "timed_out": False, "stdout": done.stdout, "stderr": done.stderr}

    async def release(self, lease):
        self.released.append(lease.lease_id)


def _executor(halo, tmp_path, *, slots=2, timeout=0.2, counts=None, backend="baseten"):
    module = halo.load("halo_spec_gate.adapters.halo_sandbox")
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    adapter = ShellAdapter(workspace, backend)
    pool = module.NodeSlots(tmp_path / "slots", slots, acquire_timeout_s=timeout, poll_s=0.01)
    return module.SpecGateSandboxExecutor(adapter, lease_ttl_s=2700.0, slots=pool, counts=counts), adapter, workspace


def test_session_files_round_trip_through_the_shell(halo, tmp_path):
    executor, _, workspace = _executor(halo, tmp_path)
    session = executor.open_session()
    content = "line one\nquote ' and \" and $HOME `x`\nünïcode\n"

    session.write_file("pkg/mod.py", content)
    session.write_file("top.txt", "x")
    (workspace / ".hidden").write_text("h")
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__" / "m.pyc").write_text("c")

    assert session.read_file("pkg/mod.py") == content
    assert session.read_file("absent.py") is None
    assert session.list_files() == ["pkg/mod.py", "top.txt"]
    with pytest.raises(ValueError, match="unsafe"):
        session.write_file("../escape.py", "x")
    session.close()


def test_session_runs_python_with_stdin_and_bash_with_its_exit_code(halo, tmp_path):
    executor, _, _ = _executor(halo, tmp_path)
    session = executor.open_session()

    echoed = session.run("import sys; print(sys.stdin.read().upper())", stdin="abc", language="python")
    failed = session.run("echo oops >&2; exit 4", language="bash")
    seeded = session.run("print(open('data.txt').read())", files={"data.txt": "seeded"}, language="python")
    unsupported = session.run("int main(){}", language="cpp")

    assert (echoed.stdout, echoed.returncode) == ("ABC\n", 0)
    assert (failed.returncode, failed.stderr) == (4, "oops\n")
    assert seeded.stdout == "seeded\n"
    assert unsupported.error and "not supported" in unsupported.error
    session.close()


def test_the_lease_opens_on_the_first_call_and_close_frees_the_slot(halo, tmp_path):
    executor, adapter, _ = _executor(halo, tmp_path, slots=1)
    first, second = executor.open_session(), executor.open_session()
    assert adapter.acquired == []

    first.run("true", language="bash")

    assert adapter.acquired == [2700.0]
    with pytest.raises(halo.load("tests.halo_stubs").SandboxInfraError, match="no sandbox slot"):
        second.run("true", language="bash")
    first.close()
    first.close()
    assert adapter.released == ["lease-1"]
    assert second.run("echo ok", language="bash").stdout == "ok\n"
    second.close()


def test_an_adapter_failure_is_an_infra_error_and_a_failed_acquire_frees_its_slot(halo, tmp_path):
    executor, adapter, _ = _executor(halo, tmp_path, slots=1)
    infra = halo.load("tests.halo_stubs").SandboxInfraError
    session = executor.open_session()
    session.run("true", language="bash")
    adapter.fail = RuntimeError("boom")

    with pytest.raises(infra, match="boom"):
        session.run("true", language="bash")
    session.close()

    async def refuse(owner, task_spec, ttl_s):
        raise RuntimeError("no capacity")

    adapter.acquire = refuse
    for _ in range(2):  # the slot the failed acquire took is back, or the second attempt would report none free
        with pytest.raises(infra, match="no capacity"):
            executor.open_session().run("true", language="bash")


class FakeSession:
    def __init__(self, result=None):
        self.files, self.commands, self.result = {}, [], result or SandboxResult(returncode=0)

    def write_file(self, path, content):
        self.files[path] = content

    def run(self, code, **kwargs):
        self.commands.append((code, kwargs))
        return self.result


class FakeSandbox:
    def __init__(self, result=None):
        self.sessions = []
        self.result = result

    def open_session(self):
        self.sessions.append(FakeSession(self.result))
        return self.sessions[-1]


def _row():
    return prepare_rows(TRAIN)[0]


def _environment(halo, sandbox):
    env_module = halo.load("halo_spec_gate.adapters.python_tasks_env")
    return env_module.PythonTaskEnvironment(sandbox=sandbox, max_turns=16), env_module


def test_the_environment_seeds_the_workspace_once_per_episode(halo):
    row = _row()
    sandbox = FakeSandbox()
    env, _ = _environment(halo, sandbox)
    trajectory = Trajectory(episode_id=7, context=row)

    session = env._session_for(trajectory)
    session.files[SOLUTION_FILE] = "edited by the model"
    assert env._session_for(trajectory) is session

    assert len(sandbox.sessions) == 1
    assert session.files == {SOLUTION_FILE: "edited by the model", TESTS_FILE: row["tests"]}
    assert env.system_prompt == TASK_SYSTEM_PROMPT and env.kwargs == {"max_turns": 16}


def test_a_row_without_its_columns_cannot_seed_a_session(halo):
    env, _ = _environment(halo, FakeSandbox())

    with pytest.raises(ValueError, match="context_fields"):
        env._session_for(Trajectory(episode_id=1, context={"id": "x"}))


def test_the_grade_is_the_hidden_test_marker_and_a_sandbox_error_is_not_a_failure(halo):
    marker = "SpecGate pytest completed successfully\n"
    trajectory = Trajectory(episode_id=1, context=_row())
    passing, _ = _environment(halo, FakeSandbox(SandboxResult(stdout=marker, returncode=0)))
    failing, _ = _environment(halo, FakeSandbox(SandboxResult(stdout="1 failed", returncode=1)))
    broken, _ = _environment(halo, FakeSandbox(SandboxResult(error="sandbox backend failure")))

    assert passing.test_function(trajectory) is True
    assert failing.test_function(trajectory) is False
    with pytest.raises(halo.load("tests.halo_stubs").SandboxInfraError, match="backend failure"):
        broken.test_function(trajectory)
    code, kwargs = passing._session_for(trajectory).commands[0]
    assert "-I -B -c" in code and kwargs["language"] == "bash"


def test_the_registered_environment_gets_the_executor_the_settings_build(halo, monkeypatch):
    env_module = halo.load("halo_spec_gate.adapters.python_tasks_env")
    sandbox = FakeSandbox()
    monkeypatch.setattr(env_module, "build_task_executor", lambda settings: sandbox)

    name = env_module.register_python_tasks_environment(SimpleNamespace())
    env = halo.registry[name]({"max_turns": 16})

    assert name == "python_tasks" and isinstance(env, env_module.PythonTaskEnvironment)
    assert env.sandbox is sandbox


def test_the_dataset_is_prepared_with_prompt_and_context_columns(halo):
    env_module = halo.load("halo_spec_gate.adapters.python_tasks_env")
    config = {"dataset": [str(TRAIN)], "context_fields": list(CONTEXT_FIELDS)}

    env_module.prepare_task_datasets(config)

    (prepared,) = config["dataset"]
    first = json.loads(Path(prepared).read_text().splitlines()[0])
    assert first == _row()
    with pytest.raises(ValueError, match="context_fields"):
        env_module.prepare_task_datasets({"dataset": [str(TRAIN)], "context_fields": ["id"]})


def test_affine_routing_sends_every_sibling_of_a_prompt_to_one_server(halo):
    routing = halo.load("halo_spec_gate.adapters.rollout_routing")
    urls = ["http://s0", "http://s1"]
    manager = routing.PromptAffineRolloutManager(urls)

    async def play(prompts, contexts):
        return await asyncio.gather(
            *(manager._play_leased(p, c, None, None) for p, c in zip(prompts, contexts, strict=False))
        )

    ids = [f"train-{i:05d}" for i in range(40)]
    prompts = [f"prompt of {i}" for i in ids for _ in range(8)]
    contexts = [{"id": i} for i in ids for _ in range(8)]
    landed = asyncio.run(play(prompts, contexts))
    by_prompt = {i: set(landed[n * 8 : (n + 1) * 8]) for n, i in enumerate(ids)}

    assert all(len(servers) == 1 for servers in by_prompt.values())
    assert {next(iter(s)) for s in by_prompt.values()} == set(urls)
    again = asyncio.run(play(prompts, contexts))
    other = routing.PromptAffineRolloutManager(urls)
    assert again == landed
    assert asyncio.run(other._play_leased(prompts[0], contexts[0], None, None)) == landed[0]


def test_routing_keys_on_the_row_id_else_the_prompt_text_and_leaves_unrouted_calls_round_robin(halo):
    routing = halo.load("halo_spec_gate.adapters.rollout_routing")
    urls = ["http://s0", "http://s1", "http://s2"]
    manager = routing.PromptAffineRolloutManager(urls)

    by_id = {asyncio.run(manager._play_leased(f"text {n}", {"id": "same"}, None, None)) for n in range(6)}
    by_text = {asyncio.run(manager._play_leased("same text", None, None, None)) for _ in range(6)}

    assert len(by_id) == 1 and len(by_text) == 1
    assert by_id == {urls[routing.affine_server_index("same", 3)]}
    assert [manager._next_url() for _ in range(3)] == [urls[(manager._url_idx + n) % 3] for n in range(3)]
    with pytest.raises(ValueError, match="positive"):
        routing.affine_server_index("x", 0)


def test_the_digest_spreads_the_suite_over_both_servers(halo):
    routing = halo.load("halo_spec_gate.adapters.rollout_routing")

    counts = [0, 0]
    for row in prepare_rows(TRAIN):
        counts[routing.affine_server_index(row["id"], 2)] += 1

    assert min(counts) >= 50 and sum(counts) == 150


ENTRY = """
import json, os, sys, yaml
import halo.trainers.grpo.environmental.async_rollouts as rollouts

DistributedAsyncEnvironmentalGRPOTrainer = type("DistributedAsyncEnvironmentalGRPOTrainer", (), {})

def main():
    record = {"config": yaml.safe_load(open(sys.argv[1])), "trainer": DistributedAsyncEnvironmentalGRPOTrainer.__name__,
              "rollout_manager": rollouts.RolloutManager.__name__}
    open(os.environ["HOOK_RECORD"], "w").write(json.dumps(record))
"""


def _run_hook(halo, monkeypatch, tmp_path, config):
    hook = halo.load("halo_spec_gate.adapters.halo_hook")
    entry = tmp_path / "entry.py"
    entry.write_text(ENTRY)
    record = tmp_path / "record.json"
    monkeypatch.setattr(hook, "_ENTRY_SCRIPT", entry)
    monkeypatch.setattr(hook, "build_task_executor", lambda settings: FakeSandbox())
    monkeypatch.setattr(
        halo.load("halo_spec_gate.adapters.python_tasks_env"), "build_task_executor", lambda settings: FakeSandbox()
    )
    monkeypatch.setenv("HOOK_RECORD", str(record))
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "env_123")
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "key")
    monkeypatch.setattr(sys, "argv", ["halo_hook", config])
    hook.main()
    return hook, json.loads(record.read_text())


def test_the_base_arm_runs_upstream_halo_on_the_task_environment(halo, monkeypatch, tmp_path):
    hook, record = _run_hook(halo, monkeypatch, tmp_path, "configs/opt_gemma_full_base.yaml")

    config = record["config"]
    assert "spec_gate" not in config and config["environment_type"] == "python_tasks"
    assert record["trainer"] == "PhaseLoggedGRPOTrainer"
    assert record["rollout_manager"] == "RolloutManager"
    assert set(halo.registry) == {"python_tasks"}
    assert [t["environment_id"] for t in config["rewards"] if t["source"] == "whitecircle"] == ["env_123"]
    assert json.loads(Path(config["dataset"][0]).read_text().splitlines()[0]) == _row()


def test_the_head_arm_adds_gating_credit_and_affine_routing_over_the_same_environment(halo, monkeypatch, tmp_path):
    hook, record = _run_hook(halo, monkeypatch, tmp_path, "configs/opt_gemma_full_head.yaml")

    config = record["config"]
    assert config["environment_type"] == hook.SPEC_GATE_ENVIRONMENT
    assert record["trainer"] == "SpecGateEnvironmentalGRPOTrainer"
    assert record["rollout_manager"] == "PromptAffineRolloutManager"
    assert set(halo.registry) == {"python_tasks", hook.SPEC_GATE_ENVIRONMENT}
    gated = halo.registry[hook.SPEC_GATE_ENVIRONMENT]({"max_turns": 16})
    base = halo.registry["python_tasks"]({"max_turns": 16})
    assert isinstance(gated, hook.PythonTaskEnvironment) and isinstance(base, hook.PythonTaskEnvironment)
    assert gated.system_prompt == base.system_prompt and gated.spec_gate.affine_routing


def test_the_hook_reads_an_unquoted_no_as_a_string_and_repairs_a_false_interval_strategy(halo, monkeypatch, tmp_path):
    hook = halo.load("halo_spec_gate.adapters.halo_hook")
    unquoted = tmp_path / "unquoted.yaml"
    unquoted.write_text(Path("configs/opt_gemma_full_base.yaml").read_text().replace('"no"', "no"))

    _, record = _run_hook(halo, monkeypatch, tmp_path, str(unquoted))
    config = {"eval_strategy": False, "save_strategy": "steps"}
    hook.normalize_interval_strategies(config)

    assert record["config"]["eval_strategy"] == "no" and record["config"]["save_strategy"] == "no"
    assert config == {"eval_strategy": "no", "save_strategy": "steps"}


def test_every_opened_sandbox_is_counted_and_a_release_balances_it(halo, tmp_path, caplog):
    from halo_spec_gate.sandbox_counts import SandboxCounts  # noqa: PLC0415 - local to the check

    counts = SandboxCounts(tmp_path / "counts.json")
    executor, _, _ = _executor(halo, tmp_path, counts=counts)
    first, second = executor.open_session(), executor.open_session()

    with caplog.at_level("INFO"):
        first.run("true", language="bash")
        second.run("true", language="bash")
        first.close()

    assert counts.read() == {"opened": {"baseten": 2}, "released": 1, "leaked": 1}
    assert "sandbox opened: backend=baseten lease=lease-1" in caplog.text
    assert "sandbox released: backend=baseten lease=lease-1" in caplog.text
    second.close()
    assert counts.read()["leaked"] == 0


def test_a_modal_sandbox_is_counted_and_released_like_a_baseten_one(halo, tmp_path):
    from halo_spec_gate.sandbox_counts import SandboxCounts  # noqa: PLC0415 - local to the check

    counts = SandboxCounts(tmp_path / "counts.json")
    executor, adapter, _ = _executor(halo, tmp_path, counts=counts, backend="modal", slots=4)
    sessions = [executor.open_session() for _ in range(3)]
    for session in sessions:
        session.run("true", language="bash")

    assert counts.read() == {"opened": {"modal": 3}, "released": 0, "leaked": 3}
    for session in sessions:
        session.close()
    assert counts.read() == {"opened": {"modal": 3}, "released": 3, "leaked": 0}
    assert len(adapter.released) == 3


def test_the_modal_slot_cap_is_the_sandbox_concurrency_not_baseten_s(halo, monkeypatch):
    env = halo.load("halo_spec_gate.adapters.python_tasks_env")
    caps = []
    monkeypatch.setattr(env, "build_sandbox", lambda settings: None)
    monkeypatch.setattr(env, "NodeSlots", lambda directory, cap, **kw: caps.append(cap))
    monkeypatch.setattr(env, "SpecGateSandboxExecutor", lambda *a, **kw: None)
    for path in ("configs/opt_gemma_full_base.yaml", "configs/arm3_full_spec_fork.yaml"):
        _, settings = load_spec_gate_config(path)
        env.build_task_executor(settings)

    assert caps == [64, 10]


def test_the_step_line_reports_rollout_backward_weight_sync_and_total_seconds(halo):
    hook = halo.load("halo_spec_gate.adapters.halo_hook")
    logs = {
        "phase_time/rollout_s": 61.25,
        "phase_time/rollout_max_s": 90.0,
        "phase_time/micro_step_s": 20.0,
        "phase_time/loss_forward_s": 5.0,
        "phase_time/post_backward_finish_s": 1.5,
        "phase_time/sync_s": 12.0,
    }

    assert hook.phase_timings_line(3, logs) == (
        "[phase_timings] stage=step step=3 rollout_wait_s=61.2 backward_s=26.5 weight_sync_s=12.0 no_grad_s=0.0 "
        "optimizer_s=0.0 step_total_s=99.8"
    )
    assert hook.phase_timings_line(3, {"loss": 1.0}) is None


def test_the_rollout_line_reports_mean_turns_truncation_and_tool_errors(halo):
    hook = halo.load("halo_spec_gate.adapters.halo_hook")
    results = [
        SimpleNamespace(episode_length=16, terminated_naturally=False),
        SimpleNamespace(episode_length=4, terminated_naturally=True),
    ]

    assert hook.rollout_timings_line(1, 912.34, results, 40, 7) == (
        "[phase_timings] stage=rollout step=1 rollout_wait_s=912.3 mean_turns=10.0 truncated_pct=50.0 "
        "tool_errors=7 tool_calls=40 episodes=2"
    )


def test_the_trainer_logs_the_rollout_and_step_lines(halo, caplog, monkeypatch, tmp_path):
    hook = halo.load("halo_spec_gate.adapters.halo_hook")
    counts_path = tmp_path / "counts.json"
    monkeypatch.setattr(hook, "SandboxCounts", lambda: hook_counts(counts_path))
    hook_counts(counts_path).record_tool(failed=True)
    trainer = hook.PhaseLoggedGRPOTrainer()
    trainer.state.global_step = 2
    results = [SimpleNamespace(episode_length=6, terminated_naturally=True)]
    with caplog.at_level("INFO"):
        assert trainer._collect_and_score_rollouts() == "round"
        trainer._log_rollout_metrics(results, "train", [[]])
        trainer._log_rollout_metrics(results, "eval", [[]])
        trainer.log({"phase_time/rollout_s": 3.0, "phase_time/sync_s": 1.0})
        trainer.log({"loss": 0.5})

    assert caplog.text.count("stage=rollout step=2") == 1 and "tool_errors=1 tool_calls=1" in caplog.text
    assert caplog.text.count("stage=step step=2 rollout_wait_s=3.0") == 1
    assert len(trainer.logged) == 2


def hook_counts(path):
    from halo_spec_gate.sandbox_counts import SandboxCounts  # noqa: PLC0415 - local to the check

    return SandboxCounts(path)


def test_agent_commands_run_with_usr_local_bin_on_the_path():
    from halo_spec_gate.adapters import sandbox_baseten  # noqa: PLC0415 - local to the check

    assert '"PATH": "/usr/local/bin:/usr/bin:/bin"' in sandbox_baseten._WORKSPACE_PROGRAM
    assert "os.defpath" not in sandbox_baseten._WORKSPACE_PROGRAM


def test_failed_commands_are_counted_and_logged_with_their_stderr_tail_and_passing_ones_are_not(
    halo, tmp_path, caplog
):
    from halo_spec_gate.sandbox_counts import SandboxCounts  # noqa: PLC0415 - local to the check

    counts = SandboxCounts(tmp_path / "counts.json")
    executor, _, _ = _executor(halo, tmp_path, counts=counts)
    session = executor.open_session()

    with caplog.at_level("WARNING"):
        session.run("true", language="bash")
        session.run("printf 'E%.0s' $(seq 300) >&2; exit 127", language="bash")
        assert session.read_file("missing.txt") is None

    assert counts.tool_totals() == (3, 1)
    assert caplog.text.count("sandbox command failed: exit=127") == 1
    assert "E" * 199 in caplog.text and "E" * 201 not in caplog.text
    session.close()


def test_the_task_prompt_names_the_real_tools_and_asks_for_one_verification_then_plain_text():
    for tool in ("read_file", "write_file", "run_bash_command", "run_code", "python3 -m pytest -q"):
        assert tool in TASK_SYSTEM_PROMPT
    assert "plain text" in TASK_SYSTEM_PROMPT and "no further tool calls" in TASK_SYSTEM_PROMPT


def test_the_executor_is_built_once_per_process_and_settings(halo, monkeypatch):
    env = halo.load("halo_spec_gate.adapters.python_tasks_env")
    built = []
    monkeypatch.setattr(env, "build_sandbox", lambda settings: built.append(settings) or object())
    monkeypatch.setattr(env, "SpecGateSandboxExecutor", lambda *a, **kw: SimpleNamespace(args=a))
    monkeypatch.setattr(env, "NodeSlots", lambda *a, **kw: None)
    env._executors.clear()
    _, base = load_spec_gate_config("configs/opt_gemma_full_base.yaml")
    _, arm = load_spec_gate_config("configs/arm3_full_spec_fork.yaml")

    first, second, other = (env.build_task_executor(s) for s in (base, base, arm))

    assert first is second and first is not other and len(built) == 2
    env._executors.clear()
