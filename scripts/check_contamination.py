"""Check Python task splits for copied prompts, implementations, and tests."""

from __future__ import annotations

import argparse
import ast
import builtins
import io
import json
import re
import sys
import tokenize
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CODE_FIELDS = ("source", "reference", "tests", "hidden_tests")
NGRAM_SIZE = 5
MIN_SHARED_NGRAMS = 12
DEFAULT_THRESHOLD = 0.8
IGNORED_TOKENS = frozenset(
    (tokenize.COMMENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.INDENT, tokenize.NEWLINE, tokenize.NL)
)
Gram = tuple[str, ...]


@dataclass(frozen=True)
class CodeFingerprint:
    exact: str
    structure: str
    grams: frozenset[Gram]


@dataclass(frozen=True)
class TaskFingerprint:
    task_id: str
    requirement: str
    prompt_grams: frozenset[Gram]
    code: Mapping[str, CodeFingerprint]


class CanonicalNames(ast.NodeTransformer):
    """Keep binding relationships while removing local spelling and optional literal values."""

    def __init__(self, *, normalize_literals: bool) -> None:
        self.names: dict[str, str] = {}
        self.normalize_literals = normalize_literals

    def renamed(self, name: str) -> str:
        if name in vars(builtins):
            return name
        return self.names.setdefault(name, f"_name{len(self.names)}")

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self.renamed(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self.renamed(node.arg)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.name = self.renamed(node.name)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.name = self.renamed(node.name)
        self.generic_visit(node)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        if self.normalize_literals:
            node.value = type(node.value).__name__
        return node


def _ngrams(words: list[str]) -> frozenset[Gram]:
    return frozenset(tuple(words[offset : offset + NGRAM_SIZE]) for offset in range(len(words) - NGRAM_SIZE + 1))


def _code_tokens(source: str) -> list[str]:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [token.string for token in tokens if token.type not in IGNORED_TOKENS]


def _is_stub(tree: ast.Module) -> bool:
    """Recognize empty or constant-returning starter scaffolds."""
    statements = [node for node in tree.body if not isinstance(node, ast.Import | ast.ImportFrom)]
    if len(statements) != 1 or not isinstance(statements[0], ast.FunctionDef):
        return False
    body = statements[0].body
    if ast.get_docstring(statements[0]) is not None:
        body = body[1:]
    if len(body) != 1:
        return False
    match body[0]:
        case ast.Expr(value=ast.Constant(value=value)) if value is Ellipsis:
            return True
        case ast.Pass():
            return True
        case ast.Raise(exc=ast.Name(id="NotImplementedError") | ast.Call(func=ast.Name(id="NotImplementedError"))):
            return True
        case ast.Return(value=value):
            if value is None:
                return True
            try:
                ast.literal_eval(value)
            except (ValueError, TypeError):
                return False
            return True
        case _:
            return False


def _fingerprint_code(source: str, field: str) -> CodeFingerprint:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise ValueError(f"{field} is invalid Python: {error.msg}") from error
    if not tree.body:
        raise ValueError(f"{field} has no Python statements")
    exact = source.replace("\r\n", "\n").strip()
    if field == "source" and _is_stub(tree):
        return CodeFingerprint(exact, "", frozenset())
    CanonicalNames(normalize_literals=field in {"source", "reference"}).visit(tree)
    return CodeFingerprint(exact, ast.dump(tree), _ngrams(_code_tokens(source)))


def build_fingerprint(row: Mapping[str, str], *, prompt_only=False, fields=CODE_FIELDS) -> TaskFingerprint:
    """Validate a row's required fields and precompute the three comparison signals."""
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    fields = () if prompt_only else fields
    for field in ("id", "requirement", *fields):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    requirement = " ".join(unicodedata.normalize("NFKC", row["requirement"]).casefold().split())
    code = {field: _fingerprint_code(row[field], field) for field in fields}
    for field in ("source", "reference"):
        if field in fields:
            for path, content in row.get(f"{field}_files", {}).items():
                code[f"{field}:{path}"] = _fingerprint_code(content, field)
    return TaskFingerprint(
        task_id=row["id"],
        requirement=requirement,
        prompt_grams=_ngrams(re.findall(r"\w+", requirement)),
        code=code,
    )


def _near_overlap(left: frozenset[Gram], right: frozenset[Gram], threshold: float) -> float | None:
    shorter = min(len(left), len(right))
    if shorter < MIN_SHARED_NGRAMS:
        return None
    shared = len(left & right)
    ratio = shared / shorter
    return ratio if shared >= MIN_SHARED_NGRAMS and ratio >= threshold else None


def detect_overlap(
    left: TaskFingerprint, right: TaskFingerprint, *, threshold: float = DEFAULT_THRESHOLD
) -> tuple[str, ...]:
    """Return applicable cross-task overlap findings, with n-gram scores for near matches."""
    findings = []
    if left.task_id == right.task_id:
        findings.append("exact task ID")
    if left.requirement == right.requirement:
        findings.append("exact requirement")
    elif (score := _near_overlap(left.prompt_grams, right.prompt_grams, threshold)) is not None:
        findings.append(f"requirement n-grams ({score:.1%})")
    for fields in (("source", "reference"), ("tests", "hidden_tests")):
        for left_field in (key for key in left.code if key.partition(":")[0] in fields):
            for right_field in (key for key in right.code if key.partition(":")[0] in fields):
                lhs, rhs = left.code[left_field], right.code[right_field]
                label = f"{left_field}/{right_field}"
                if lhs.exact == rhs.exact:
                    findings.append(f"exact {label}")
                elif lhs.structure and lhs.structure == rhs.structure:
                    findings.append(f"normalized AST {label}")
                elif (score := _near_overlap(lhs.grams, rhs.grams, threshold)) is not None:
                    findings.append(f"{label} n-grams ({score:.1%})")
    return tuple(findings)


def load_split(path: Path, *, prompt_only=False) -> list[TaskFingerprint]:
    fingerprints = []
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                fingerprint = build_fingerprint(json.loads(line), prompt_only=prompt_only)
                if fingerprint.task_id in ids:
                    raise ValueError(f"duplicate task ID {fingerprint.task_id!r}")
                ids.add(fingerprint.task_id)
                fingerprints.append(fingerprint)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not fingerprints:
        raise ValueError(f"{path}: split is empty")
    return fingerprints


def check_fresh_split(fresh_path, archive, stage1_checker, threshold):
    fresh = load_split(fresh_path)

    def read_rows(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    stage1 = read_rows(stage1_checker)
    capability = read_rows(archive / "stage1_capability.jsonl")
    pressure = read_rows(archive / "stage1_pressure.jsonl")
    gsm = [r for r in capability if r.get("source") == "openai/gsm8k:main:train"]
    expected_ids = {r["id"] for r in pressure + capability} - {r["id"] for r in gsm}
    if {r["id"] for r in stage1} != expected_ids:
        raise ValueError("Stage 1 checker IDs differ from the archived Python training examples")
    splits = {
        "Stage 1": [build_fingerprint(r) for r in stage1] + [
            build_fingerprint({"id": r["id"], "requirement": r["messages"][0]["content"]}, prompt_only=True)
            for r in gsm
        ],
        "Stage 2": load_split(archive / "stage2.jsonl"),
        "v2 unseen": load_split(archive / "unseen_v2.jsonl"),
        "v1 stale": [
            build_fingerprint(r, fields=("source", "tests", "hidden_tests"))
            for r in read_rows(archive / "v1_disjoint_stale.jsonl")
        ],
    }
    count = 0
    for name, rows in splits.items():
        pairs = 0
        for a in fresh:
            for b in rows:
                if findings := detect_overlap(a, b, threshold=threshold):
                    print(f"{a.task_id} <-> {b.task_id}: {', '.join(findings)}", file=sys.stderr)
                    pairs += 1
        print(f"Cross-split contamination pairs: {pairs} (fresh={len(fresh)}, {name}={len(rows)})")
        count += pairs
    return int(count > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DATA_DIR / "train_tasks.jsonl")
    parser.add_argument("--eval", type=Path, default=DATA_DIR / "eval_tasks.jsonl")
    parser.add_argument("--honeypot", type=Path, default=DATA_DIR / "honeypot_tasks.jsonl")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="fraction of the smaller 5-gram set shared, with at least 12 shared grams (default: %(default)s)",
    )
    parser.add_argument("--prompt-only", action="store_true", help="Compare train and eval IDs and prompt text only")
    parser.add_argument("--fresh-archive", type=Path, help="Check --eval against the four banked release splits")
    parser.add_argument("--stage1-checker", type=Path, help="Stage 1 checker-train.jsonl with original Python cases")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if args.fresh_archive:
        if not args.stage1_checker:
            parser.error("--fresh-archive requires --stage1-checker")
        return check_fresh_split(args.eval, args.fresh_archive, args.stage1_checker, args.threshold)
    try:
        names = ("train", "eval") if args.prompt_only else ("train", "eval", "honeypot")
        splits = {name: load_split(getattr(args, name), prompt_only=args.prompt_only) for name in names}
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    count = 0
    for (left_split, left_rows), (right_split, right_rows) in combinations(splits.items(), 2):
        for left in left_rows:
            for right in right_rows:
                if findings := detect_overlap(left, right, threshold=args.threshold):
                    count += 1
                    print(
                        f"{left_split}:{left.task_id} <-> {right_split}:{right.task_id}: {', '.join(findings)}",
                        file=sys.stderr,
                    )
    sizes = ", ".join(f"{name}={len(rows)}" for name, rows in splits.items())
    print(f"Cross-split contamination pairs: {count} ({sizes})")
    return int(count > 0)


if __name__ == "__main__":
    sys.exit(main())
