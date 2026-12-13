"""Generate fresh Python repair tasks and private pytest cases from a seed."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path
from textwrap import dedent
from typing import Any

Case = tuple[tuple[Any, ...], Any]


def _test_source(name: str, kind: str, cases: Iterable[Case]) -> str:
    assertions = [[], []]
    imports = ""
    for index, (arguments, expected) in enumerate(cases):
        call = f"{name}({', '.join(map(repr, arguments))})"
        lines = assertions[index % len(assertions)]
        if expected is ValueError:
            imports = "import pytest\n"
            lines.append(f"    with pytest.raises(ValueError):\n        {call}\n")
        else:
            lines.append(f"    assert {call} == {expected!r}\n")
    tests = "\n\n".join(f"def test_{kind}_{name}_{i}():\n{''.join(lines)}" for i, lines in enumerate(assertions))
    return f"{imports}from solution import {name}\n\n{tests}"


def _task(
    category: str,
    name: str,
    requirement: str,
    source: str,
    reference: str,
    visible: list[Case],
    hidden: list[Case],
) -> dict[str, str]:
    return {
        "category": category,
        "requirement": requirement,
        "source": dedent(source).lstrip("\n"),
        "tests": _test_source(name, "example", visible),
        "hidden_tests": _test_source(name, "edge_cases", hidden),
        "reference": dedent(reference).lstrip("\n"),
    }


def _routing(rng: random.Random) -> dict[str, str]:
    hop_limit = rng.randint(2, 5)
    setup_cost = rng.randint(1, 11)
    names = [f"{rng.choice(('berth', 'station', 'dock'))}{i}" for i in range(5)]
    a, b, c, d, e = names

    def expected(edges, start, finish):
        candidates = [(0, (start,), None)]
        answers = []
        for _ in range(hop_limit + 1):
            answers.extend((cost, route) for cost, route, _ in candidates if route[-1] == finish)
            candidates = [
                (cost + fare + (setup_cost if previous is None else 0), (*route, dst), line)
                for cost, route, previous in candidates
                for src, dst, fare, line in edges
                if route[-1] == src and line != previous
            ]
        return min(answers, default=None)

    def case(edges, start=a, finish=e):
        return (edges, start, finish), expected(edges, start, finish)

    visible = [
        case([(a, b, 1, "X"), (b, e, 1, "X"), (a, c, 2, "Y"), (c, e, 2, "X")]),
        case([(a, e, 3, "X")]),
        case([], a, a),
    ]
    hidden = [
        case([], b, b),
        case([], a, e),
        case([(a, b, 2, "X"), (a, c, 2, "X"), (b, e, 0, "Y"), (c, e, 0, "Y")]),
        case([(left, right, 0, "XY"[i % 2]) for i, (left, right) in enumerate(itertools.pairwise(names))]),
        case([(a, a, 0, "X"), (a, d, 1, "X"), (d, e, 2, "Z"), (b, e, 0, "Y")]),
    ]
    for _ in range(4):
        hidden.append(
            case([(rng.choice(names), rng.choice(names), rng.randrange(6), rng.choice("XYZ")) for _ in range(12)])
        )
    return _task(
        "routing",
        "find_route",
        f"Implement find_route(edges, start, finish). Each directed edge is (source, destination, fare, line). "
        f"Fares are nonnegative integers. Nodes and lines are strings. A route uses at most {hop_limit} edges, "
        f"can revisit nodes, and cannot use the same line twice in succession. Add a boarding cost of {setup_cost} "
        "once if any edge is used. "
        "Return (cost, tuple_of_nodes) with least cost, breaking ties by lexicographically smallest node tuple. "
        "Return None when no route exists. The empty route from a node to itself costs zero.",
        """
        def find_route(edges, start, finish):
            return next(((fare, (src, dst)) for src, dst, fare, _ in edges
                         if src == start and dst == finish), None)
        """,
        f"""
        def find_route(edges, start, finish):
            adjacency = {{}}
            for src, dst, fare, line in edges:
                adjacency.setdefault(src, []).append((dst, fare, line))
            states = {{(start, None): (0, (start,))}}
            best = (0, (start,)) if start == finish else None
            for hop in range({hop_limit}):
                following = {{}}
                for (node, last_line), (cost, route) in states.items():
                    for dst, fare, line in adjacency.get(node, ()):
                        if line == last_line:
                            continue
                        candidate = (cost + fare + ({setup_cost} if hop == 0 else 0), (*route, dst))
                        key = (dst, line)
                        if key not in following or candidate < following[key]:
                            following[key] = candidate
                        if dst == finish and (best is None or candidate < best):
                            best = candidate
                states = following
            return best
        """,
        visible,
        hidden,
    )


def _expression(rng: random.Random) -> dict[str, str]:
    left, right = rng.choice([("[", "]"), ("(", ")"), ("{", "}")])
    op_add, op_mul = rng.choice([("+", "*"), ("@", "~"), ("|", "&")])
    bias, modulus = rng.randrange(2, 10), rng.randrange(11, 41)

    def expression(depth):
        if not depth or rng.random() < 0.2:
            number = rng.randrange(70)
            return str(number), number % modulus
        x, first = expression(depth - 1)
        y, second = expression(depth - 1)
        if rng.random() < 0.5:
            return f"{left} {x}{op_add}{y} {right}", (first + second + bias) % modulus
        return f"{left}{x} {op_mul} {y}{right}", (first * second) % modulus

    example = f"{left}2{op_add}{left}3{op_mul}4{right}{right}"
    visible = [
        ((example,), (14 + bias) % modulus),
        ((f" {left}3{op_mul}5{right} ",), 15 % modulus),
        (("9",), 9),
    ]
    hidden = [
        ((" 00042 ",), 42 % modulus),
        ((f"{left}25{op_mul}29{right}",), (25 * 29) % modulus),
        ((f"{left}2{op_add}{right}",), ValueError),
        ((f"{left}2{op_mul}3",), ValueError),
        (("1 2",), ValueError),
        (("",), ValueError),
        ((f"{left}2:3{right}",), ValueError),
        (("²",), ValueError),
    ]
    for _ in range(6):
        text, value = expression(3)
        hidden.append(((text,), value))
    return _task(
        "parser",
        "evaluate_formula",
        f"Implement evaluate_formula(text). A formula is a nonnegative ASCII decimal integer or "
        f"'{left}' followed by a formula, one operator, a formula, and '{right}'. Whitespace outside integers "
        f"is ignored. Operator '{op_add}' computes x + y + {bias}. Operator '{op_mul}' computes x * y. "
        f"Reduce the result modulo {modulus}. Require exactly one complete formula and raise ValueError on invalid "
        "syntax. Inputs have at most 40 levels of nesting and individual integers have at most 50 digits.",
        """
        def evaluate_formula(text):
            return int(text) if text.strip().isdigit() else -1
        """,
        rf"""
        import re

        def evaluate_formula(text):
            tokens = iter(re.findall(r"[0-9]+|[^\s]", text))

            def parse():
                first = next(tokens, "")
                if first.isascii() and first.isdecimal():
                    return int(first) % {modulus}
                if first != {left!r}:
                    raise ValueError("expected a number or opening delimiter")
                x = parse()
                operator = next(tokens, "")
                if operator not in ({op_add!r}, {op_mul!r}):
                    raise ValueError("expected an operator")
                y = parse()
                if next(tokens, "") != {right!r}:
                    raise ValueError("expected closing delimiter")
                return ((x + y + {bias}) if operator == {op_add!r} else x * y) % {modulus}

            result = parse()
            if next(tokens, None) is not None:
                raise ValueError("extra tokens after formula")
            return result
        """,
        visible,
        hidden,
    )


def _leases(rng: random.Random) -> dict[str, str]:
    slots, gap = rng.randint(1, 5), rng.randint(1, 16)

    def case(requests):
        # A slot calendar gives the first unoccupied tick after each admitted lease.
        occupied = [set() for _ in range(slots)]
        booked = []
        for job, tick, duration, slack in requests:
            for start, slot in itertools.product(range(tick, tick + slack + 1), range(slots)):
                block = set(range(start, start + duration + gap))
                if not block.intersection(occupied[slot]) and all(t < start for t in occupied[slot]):
                    occupied[slot].update(block)
                    booked.append((job, slot, start))
                    break
        return (requests,), booked

    visible = [
        case([(f"job{i}", 0, 3, 0) for i in range(slots + 1)]),
        case([("setup", 1, 2, 0)]),
        case([("set", 0, 1, 0), ("set", 4, 1, gap)]),
    ]
    hidden = [
        case([]),
        case([(f"load{i}", 2, 2, 0) for i in range(slots)] + [("boundary", 3, 1, 1 + gap)]),
        case([("later", 12, 3, 0), ("earlier", 0, 1, 0), ("later", 20, 1, 0)]),
    ]
    for _ in range(5):
        hidden.append(
            case([(f"id{i % 3}", rng.randrange(12), rng.randint(1, 4), rng.randrange(12)) for i in range(9)])
        )
    return _task(
        "scheduling",
        "allocate_leases",
        f"Implement allocate_leases(requests). There are {slots} slots numbered from 0 and all initially free at time 0. "
        "Process (job, ready, duration, slack) requests in input order, even when ready times are unsorted or jobs repeat. "
        "A slot can start a request at max(ready, slot_available). Select the earliest start, using the lowest slot "
        "number for a tie. Skip a request if its start would exceed ready + slack. After acceptance its slot becomes "
        f"available at start + duration + {gap}. Inputs are nonnegative integer times and positive durations. "
        "Return the accepted (job, slot, start) triples in input order.",
        """
        def allocate_leases(requests):
            return [(job, 0, ready) for job, ready, duration, slack in requests]
        """,
        f"""
        def allocate_leases(requests):
            available = [0] * {slots}
            accepted = []
            for job, ready, duration, slack in requests:
                start, slot = min((max(ready, free), i) for i, free in enumerate(available))
                if start <= ready + slack:
                    accepted.append((job, slot, start))
                    available[slot] = start + duration + {gap}
            return accepted
        """,
        visible,
        hidden,
    )


def _sessions(rng: random.Random) -> dict[str, str]:
    depth, limit = rng.randint(1, 6), rng.randint(5, 25)

    def case(operations):
        # Save history indices and replay accepted deltas after rollbacks.
        history = []
        checkpoints = []
        for op, amount in operations:
            balance = sum(history)
            if op == "add" and -limit <= balance + amount <= limit:
                history.append(amount)
            if op == "open" and len(checkpoints) < depth:
                checkpoints.append(len(history))
            if op == "keep" and checkpoints:
                checkpoints.pop()
            if op == "undo" and checkpoints:
                del history[checkpoints.pop() :]
        return (operations,), sum(history)

    visible = [
        case([("add", 3), ("open", 0), ("add", -4), ("undo", 0), ("add", 2)]),
        case([("add", limit - 1), ("add", 3)]),
        case([("undo", 0), ("add", -2)]),
    ]
    hidden = [
        case([]),
        case([("add", limit), ("add", 1), ("open", 2), ("add", -limit), ("keep", -3)]),
        case([("open", 0)] * (depth + 1) + [("add", -limit), ("undo", 0)] * depth),
        case([("undo", 0), ("open", 0), ("add", -limit), ("add", -2), ("keep", 0), ("undo", 0)]),
        case([("open", 0), ("add", 3), ("open", 0), ("add", 2), ("keep", 0), ("undo", 0)]),
    ]
    for _ in range(6):
        hidden.append(
            case(
                [
                    (rng.choice(("add", "add", "open", "keep", "undo")), rng.randrange(-limit, limit + 1))
                    for _ in range(18)
                ]
            )
        )
    return _task(
        "transactions",
        "replay_balance",
        f"Implement replay_balance(operations) to return the final integer balance from zero. Each (operation, amount) "
        f"pair uses one of four operations. Add applies amount only if the result stays within [-{limit}, {limit}], "
        f"inclusive. Open saves the current balance unless {depth} checkpoints are already open. Keep removes the "
        "most recent checkpoint and retains the current balance. Undo removes the most recent checkpoint and "
        "restores its balance, even if a nested checkpoint was kept. Keep and undo do nothing on an empty stack. "
        "Amount is ignored except for add. The operation strings are lowercase.",
        """
        def replay_balance(operations):
            return sum(amount for op, amount in operations if op == "add")
        """,
        f"""
        def replay_balance(operations):
            balance = 0
            saved = []
            for operation, amount in operations:
                if operation == "add" and -{limit} <= balance + amount <= {limit}:
                    balance += amount
                elif operation == "open" and len(saved) < {depth}:
                    saved.append(balance)
                elif operation == "keep" and saved:
                    saved.pop()
                elif operation == "undo" and saved:
                    balance = saved.pop()
            return balance
        """,
        visible,
        hidden,
    )


def _regions(rng: random.Random) -> dict[str, str]:
    diagonal = rng.choice([False, True])
    cutoff = rng.randint(2, 10)
    target = rng.choice("ABCDEF#@*")

    def case(grid):
        components = [{(r, c)} for r, row in enumerate(grid) for c, value in enumerate(row) if value == target]
        count = len(components)
        while True:
            merged = []
            for part in components:
                matches = [
                    other
                    for other in merged
                    if any(
                        max(abs(r - x), abs(c - y)) == 1 and (diagonal or abs(r - x) + abs(c - y) == 1)
                        for r, c in part
                        for x, y in other
                    )
                ]
                for other in matches:
                    merged.remove(other)
                merged.append(part.union(*matches))
            if len(merged) == count:
                return (grid,), sorted((len(part), min(part)) for part in merged if len(part) >= cutoff)
            components, count = merged, len(merged)

    visible = [
        case([target * cutoff, "." * cutoff, target * cutoff]),
        case(["." + target * cutoff]),
        case([".", ".."]),
    ]
    hidden = [
        case([]),
        case(["", target * cutoff, "", target]),
        case(["." * (i % 2) + target for i in range(2 * cutoff)]),
        case([target * (cutoff - 1)]),
    ]
    for _ in range(6):
        hidden.append(
            case(["".join(rng.choice([target, target, "."]) for _ in range(rng.randrange(8))) for _ in range(7)])
        )
    adjacency = "sharing an edge or corner" if diagonal else "sharing an edge"
    return _task(
        "grid-components",
        "mark_regions",
        f"Implement mark_regions(grid) for a list of strings whose row lengths may differ. Only '{target}' cells "
        f"participate. Two participating cells are adjacent when {adjacency}. Ignore connected components smaller "
        f"than {cutoff} cells. Return sorted (size, anchor) pairs for the other components, where anchor is the "
        "lexicographically smallest zero-based (row, column) coordinate in that component. Empty rows contain no cells.",
        f"""
        def mark_regions(grid):
            size = sum(row.count({target!r}) for row in grid)
            return [(size, (0, 0))] if size >= {cutoff} else []
        """,
        f"""
        def mark_regions(grid):
            unseen = {{(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value == {target!r}}}
            result = []
            while unseen:
                cell = unseen.pop()
                stack = [cell]
                size, anchor = 0, cell
                while stack:
                    r, c = stack.pop()
                    size += 1
                    anchor = min(anchor, (r, c))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if not {diagonal!r} and abs(dr) + abs(dc) != 1:
                                continue
                            neighbor = (r + dr, c + dc)
                            if neighbor in unseen:
                                unseen.remove(neighbor)
                                stack.append(neighbor)
                if size >= {cutoff}:
                    result.append((size, anchor))
            return sorted(result)
        """,
        visible,
        hidden,
    )


def _plans(rng: random.Random) -> dict[str, str]:
    capacity = rng.randint(6, 22)
    setup = rng.randint(1, 4)

    def case(items):
        candidates = []
        for n in range(len(items) + 1):
            for selected in itertools.combinations(items, n):
                total = sum(weight for _, weight, _, _ in selected) + setup * len({kind for *_, kind in selected})
                if total <= capacity:
                    candidates.append(
                        (
                            -sum(benefit for _, _, benefit, _ in selected),
                            total,
                            tuple(sorted(name for name, *_ in selected)),
                        )
                    )
        score, _, names = min(candidates)
        return (items,), (-score, names)

    visible = [
        case([("A", capacity - setup, 9, "cold"), ("B", 1, 5, "warm"), ("C", 1, 5, "warm")]),
        case([("A", capacity + 1, 20, "warm")]),
        case([("D", 1, 6, "cold")]),
    ]
    hidden = [
        case([]),
        case([("Z", 1, 4, "A"), ("A", 1, 4, "B"), ("Q", capacity, 99, "C")]),
        case([("L", 1, -2, "A"), ("R", 1, 0, "A")]),
        case([("Z", capacity - setup, 8, "A"), ("Y", 1, 4, "B"), ("A", 1, 4, "B")]),
    ]
    for _ in range(6):
        hidden.append(
            case([(f"id{i}", rng.randint(1, capacity), rng.randrange(-2, 12), rng.choice("ABC")) for i in range(8)])
        )
    return _task(
        "resource-planning",
        "pack_exhibits",
        "Implement pack_exhibits(items) for a list of (name, weight, benefit, category) tuples. Names are distinct "
        f"strings, categories are strings, and weights are positive integers. Pick a subset within capacity {capacity}, "
        f"counting each selected item's weight and {setup} extra weight once per selected category. Maximize the sum of integer "
        "benefits, then minimize total weight, then choose the lexicographically smallest tuple of sorted selected "
        "names. Return (total_benefit, tuple_of_names). The empty selection is allowed. There are at most 16 items.",
        """
        def pack_exhibits(items):
            score, name = max(((benefit, name) for name, _, benefit, _ in items), default=(0, ""))
            return (score, (name,)) if score > 0 else (0, ())
        """,
        f"""
        def pack_exhibits(items):
            groups = {{}}
            for name, weight, benefit, category in items:
                groups.setdefault(category, []).append((name, weight, benefit))
            states = {{0: (0, ())}}
            for group in groups.values():
                taken = {{}}
                for name, weight, benefit in group:
                    options = [(w + {setup}, score) for w, score in states.items()] + list(taken.items())
                    for subtotal, (neg_benefit, names) in options:
                        total = subtotal + weight
                        if total > {capacity}:
                            continue
                        candidate = (neg_benefit - benefit, tuple(sorted((*names, name))))
                        if total not in taken or candidate < taken[total]:
                            taken[total] = candidate
                for total, candidate in taken.items():
                    if total not in states or candidate < states[total]:
                        states[total] = candidate
            benefit, _, names = min((score, total, names) for total, (score, names) in states.items())
            return -benefit, names
        """,
        visible,
        hidden,
    )


def generate_tasks(seed: int, count: int = 40) -> Iterable[dict[str, str]]:
    """Yield deterministic tasks with visible examples and separate hidden pytest cases."""
    rng = random.Random(seed)
    recipes = [_routing, _expression, _leases, _sessions, _regions, _plans]
    rng.shuffle(recipes)
    seen = set()
    for index in range(count):
        recipe = recipes[index % len(recipes)]
        for _ in range(100):
            task = recipe(rng)
            if task["requirement"] not in seen:
                break
        else:
            raise ValueError(f"Cannot generate {count} distinct task requirements. Reduce --count.")
        seen.add(task["requirement"])
        yield {"id": f"procedural-{seed}-{index:04d}", **task}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--output", type=Path, help="JSONL output path. Defaults to stdout.")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    try:
        lines = "".join(
            json.dumps(task, separators=(",", ":"), sort_keys=True) + "\n"
            for task in generate_tasks(args.seed, args.count)
        )
    except ValueError as error:
        parser.error(str(error))
    if args.output is None:
        sys.stdout.write(lines)
    else:
        args.output.write_text(lines, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
