import json
from unittest.mock import Mock

import pytest

from infra import hf_runner
from scripts import replay_opt_gemma


def test_replay(tmp_path):
    r = replay_opt_gemma.replay(tmp_path)
    assert len(list(tmp_path.glob("*_from*.json"))) == 4
    for k, speedup in [(2, 2.4046), (3, 2.3277)]:
        row = r[f"from{k}"]
        assert round(row["throughput"]["speedup"], 4) == speedup
        assert row["logprob_gap"]["pass"] == (k == 2)
        assert row["reward"]["pass"] and row["generation_length"]["pass"]
        assert not row["workload"]["pass"]
    assert round(r["training_speedup"], 4) == 2.2443
    assert round(r["elapsed_speedup"], 3) == 1.399
    assert round(r["head"]["sampling_mean"]["logratio_mean"], 6) == -0.001773
    assert r["head"]["truncation_frac"] == pytest.approx([13 / 96, 18 / 96, 16 / 96])


@pytest.mark.parametrize("arm", ["base", "head"])
def test_node_does_not_submit_jobs(arm, monkeypatch, capsys):
    args = ["node", "--arm", arm]
    runner = Mock(return_value=0)
    monkeypatch.setattr(hf_runner, "run_job", runner)
    monkeypatch.setattr(hf_runner, "launch_job", Mock(side_effect=AssertionError))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert hf_runner.main(args) == 0
    assert "HF_TOKEN" in json.loads(capsys.readouterr().out)["missing_env"]
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        hf_runner.main([*args, "--live"])
    runner.assert_not_called()
    for name in hf_runner.JOB_SECRETS:
        monkeypatch.setenv(name, "test")
    monkeypatch.setattr(hf_runner.os, "access", lambda *_: True)
    assert hf_runner.main([*args, "--live"]) == 0
    cmd = runner.call_args.args[0]
    assert cmd.config.endswith(f"opt_gemma_full_{arm}.yaml")
    assert cmd.max_steps == 3 and cmd.code_dir == cmd.work_dir
