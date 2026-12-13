"""Assistant-only LoRA supervision for multi-turn Gemma repair transcripts."""

import logging
import math
import random

import torch
from transformers import get_cosine_schedule_with_warmup

logger = logging.getLogger(__name__)


def encode_chat(tokenizer, messages):
    def render(prefix, prompt=False):
        return tokenizer.apply_chat_template(prefix, tokenize=False, add_generation_prompt=prompt)

    rendered = render(messages)
    spans = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        # Gemma inserts an empty thought channel only for an open generation prompt.
        start = render(messages[:index], prompt=True).removesuffix("<|channel>thought\n<channel|>")
        end = render(messages[: index + 1])
        if not end.startswith(start) or not rendered.startswith(end):
            raise ValueError(f"Chat template changed earlier turns at assistant message {index}")
        spans.append((len(start), len(end)))
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    labels = [
        token if left < right and any(start <= left and right <= end for start, end in spans) else -100
        for token, (left, right) in zip(ids, encoded["offset_mapping"], strict=True)
    ]
    if all(label == -100 for label in labels):
        raise ValueError("No supervised assistant tokens")
    return ids, labels


class SpecGateSFTTrainer:
    """Weight each example by its share of the batch's shifted assistant targets."""

    def __init__(self, model):
        self.model = model

    def train(self, encoded, epochs):
        model = self.model
        device = next(model.parameters()).device
        model.train()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1.5e-5)
        batch_size = 8
        steps = math.ceil(len(encoded) / batch_size) * epochs
        schedule = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * 0.05), steps)
        curve = []
        rng = random.Random(2026)
        for epoch in range(epochs):
            order = list(range(len(encoded)))
            rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                batch = [encoded[index] for index in order[start : start + batch_size]]
                optimizer.zero_grad(set_to_none=True)
                value = 0.0
                target_count = sum(sum(token != -100 for token in labels[1:]) for _, labels in batch)
                for ids, labels in batch:
                    target = torch.tensor([labels], device=device)
                    inputs = torch.tensor([ids], device=device)
                    loss = model(input_ids=inputs, labels=target, use_cache=False).loss
                    weight = sum(token != -100 for token in labels[1:]) / target_count
                    (loss * weight).backward()
                    value += loss.detach().item() * weight
                if not math.isfinite(value):
                    raise RuntimeError("Non-finite SFT loss")
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                curve.append(
                    {"step": len(curve) + 1, "epoch": epoch + 1, "loss": value, "lr": schedule.get_last_lr()[0]}
                )
                if len(curve) == 1 or len(curve) % 5 == 0:
                    logger.info("SFT update %s", curve[-1])
        return curve
