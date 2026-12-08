"""Ending a plan early from another thread: the caller's ``abort`` flag, looked at before every collision check.

A planner given ``abort`` (a ``threading.Event``, None for none) hands its collision checks through ``stopping``, so
the search and every step after it end within one check of the flag being set, and answers
``failure_reason`` ``CANCELLED`` (``answers_cancelled``). Nothing is killed: the planner leaves its world as after
any failed plan.
"""
from __future__ import annotations

import functools
import threading
from typing import Callable, Optional

#: The ``failure_reason`` of a plan its ``abort`` flag ended.
CANCELLED = "cancelled"


class PlanningCancelled(Exception):
    """Raised inside a plan once its ``abort`` flag is set."""


def check(abort: Optional[threading.Event]) -> None:
    """Raise ``PlanningCancelled`` if ``abort`` is set; nothing without a flag."""
    if abort is not None and abort.is_set():
        raise PlanningCancelled()


def stopping(collision_fn: Optional[Callable], abort: Optional[threading.Event]) -> Optional[Callable]:
    """``collision_fn`` raising ``PlanningCancelled`` once ``abort`` is set; itself without a flag or a check.

    Its ``explain`` is kept, and never raises.
    """
    if collision_fn is None or abort is None:
        return collision_fn

    def checked(conf, *args, **kwargs):
        if abort.is_set():
            raise PlanningCancelled()
        return collision_fn(conf, *args, **kwargs)

    if hasattr(collision_fn, "explain"):
        checked.explain = collision_fn.explain
    return checked


def answers_cancelled(plan: Callable) -> Callable:
    """Make ``plan(planner, start_state, ...)`` answer ``(None, {"failure_reason": CANCELLED})`` when cancelled.

    The planner's state is set back to ``start_state`` first, as after any failed plan.
    """
    @functools.wraps(plan)
    def planned(planner, start_state, *args, **kwargs):
        try:
            return plan(planner, start_state, *args, **kwargs)
        except PlanningCancelled:
            planner.set_robot_cell_state(start_state)
            return None, {"failure_reason": CANCELLED}

    return planned
