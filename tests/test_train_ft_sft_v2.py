import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_ft_sft_v2 import adapter_options, encode_chat


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        rendered = "".join(f"<{m['role']}>{m['content']}!" for m in messages)
        return rendered + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_only_assistant_content_and_turn_end_are_trainable():
    messages = [
        {"role": "user", "content": "repair"},
        {"role": "assistant", "content": "write"},
        {"role": "user", "content": "Workspace: pytest exit 1"},
        {"role": "assistant", "content": "finish"},
    ]
    _, labels = encode_chat(CharacterTokenizer(), messages)
    assert "".join(chr(label) for label in labels if label != -100) == "write!finish!"


def test_stage2_adapter_config():
    config = yaml.safe_load(Path("configs/arm3_full_spec_fork.yaml").read_text())
    assert adapter_options(config) == {
        "r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.0,
        "task_type": "CAUSAL_LM",
        "target_modules": r"^(?!.*(?:vision|audio)).*\.(?:q_proj|k_proj|v_proj|o_proj)$",
    }
