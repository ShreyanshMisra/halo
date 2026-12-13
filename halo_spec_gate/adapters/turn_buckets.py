"""Budget right-padded turn rows and distribute their forwards over a fixed accumulation window."""

from __future__ import annotations

MAX_BUCKET_ROWS = 16


def length_buckets(lengths, budget):
    buckets = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if (
            not buckets
            or len(buckets[-1]) == MAX_BUCKET_ROWS
            or (len(buckets[-1]) + 1) * lengths[buckets[-1][0]] > budget
        ):
            buckets.append([])
        buckets[-1].append(i)
    return buckets


def match_bucket_count(buckets, count):
    buckets = [list(rows) for rows in buckets]
    while len(buckets) < count:
        largest = max(buckets, key=len, default=[])
        if len(largest) < 2:
            buckets.extend([] for _ in range(count - len(buckets)))
            break
        split = len(largest) // 2
        buckets.append(largest[split:])
        del largest[split:]
    return buckets


def synchronized_buckets(lengths, budget, rank_max):
    buckets = length_buckets(lengths, budget)
    (count,) = rank_max([max(1, len(buckets))])
    return match_bucket_count(buckets, count)


def bucket_slots(count, slots):
    """Leading idle slots leave a real backward at the end of the optimizer window."""
    return [list(range(i * count // slots, (i + 1) * count // slots)) for i in range(slots)]


def score_bucket(trainer, model, head, ids, mask, completion_width, entropy):
    """Compact Halo's left-padded prompts and right-padded replies, then project only completion positions."""
    import torch  # noqa: PLC0415 - the planner also runs in torch-free CPU tests
    from torch.nn import functional as F  # noqa: PLC0415

    prefix = ids.size(1) - completion_width
    lengths = torch.stack((mask[:, :prefix].sum(1), mask[:, prefix:].sum(1)), dim=1).tolist()
    # One inert target keeps masked rows connected to the head and every FSDP shard's backward.
    spans = [(prompt, max(1, reply)) for prompt, reply in lengths]
    width = max(prompt + reply for prompt, reply in spans)
    packed = torch.stack(
        [
            F.pad(row[prefix - prompt : prefix + reply], (0, width - prompt - reply), value=trainer.pad_token_id)
            for row, (prompt, reply) in zip(ids, spans, strict=True)
        ]
    )
    positions = torch.arange(width, device=ids.device)
    attended = positions < mask.sum(1, keepdim=True)
    hidden = trainer._backbone_hidden_state(model, packed, attended, width - 1)
    states = torch.cat([row[p - 1 : p + c - 1] for row, (p, c) in zip(hidden, spans, strict=True)])
    targets = torch.cat([row[prefix : prefix + c] for row, (_, c) in zip(ids, spans, strict=True)])
    logps, entropies = head.logprobs(head.head_inputs(states), targets, trainer.temperature, entropy)
    sizes = [c for _, c in spans]

    def restore(values):
        return torch.stack([F.pad(row, (0, completion_width - row.numel())) for row in values.split(sizes)])

    return restore(logps), restore(entropies) if entropy else None
