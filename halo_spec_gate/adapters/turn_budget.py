"""The turn budget the running step sees. It lives outside ``halo_hook`` because torchrun runs that file as
``__main__``, and Ray pickles ``__main__`` classes by value, which a module-level ``ContextVar`` cannot survive."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

_BUDGET: contextvars.ContextVar[int | None] = contextvars.ContextVar("spec_gate_turn_budget", default=None)


def current() -> int | None:
    """The budget of the step in progress; ``None`` outside a step."""
    return _BUDGET.get()


@contextmanager
def scoped(budget: int) -> Iterator[None]:
    """Set the step's budget for the block and restore the previous one on exit, including on an exception."""
    token = _BUDGET.set(budget)
    try:
        yield
    finally:
        _BUDGET.reset(token)
