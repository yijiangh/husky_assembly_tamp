"""Checks for ``FollowOn``: which end postures of a carry it takes.

No process and no world: the two straight moves and the distances along them are stand-ins. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_follow_on.py -q
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from husky_assembly_tamp.benchmark import follow_on
from husky_assembly_tamp.benchmark.follow_on import FollowOn

BULKHEAD, UPPER_ARM = "robot/dual_arm_bulkhead_link", "robot/right_ur_arm_upper_arm_link"
END = [0.1] * 12


class Moves:
    """A ``FollowOn`` whose insert and retreat are planned unless named in ``fails``, three waypoints each.

    Attributes:
        least: "insert" or "retreat" -> what ``least_distances`` finds along it (per class of pairs).
        fails: the moves no path is found for.
        measured: per measurement, (the move, its rows' first joints, the reach asked for).
        placed: the states the planner's world was placed at, in order.
    """

    def __init__(self, monkeypatch):
        self.least, self.fails, self.measured, self.placed = {}, set(), [], []
        planner = SimpleNamespace(set_robot_cell_state=self.placed.append)

        @contextmanager
        def lend():
            yield planner

        self.follow = object.__new__(FollowOn)
        self.follow.__dict__.update(names=[f"j{i}" for i in range(12)], action=SimpleNamespace(bar="bars/B1"),
                                    insert="insert", retreat="retreat", keyframes=[], seconds=0.0, log=None,
                                    mirror=SimpleNamespace(lend=lend))
        # A move's state is its own name; the world and its rules stand for it too.
        monkeypatch.setattr(FollowOn, "_state", lambda follow, movement, joints, held: movement)
        monkeypatch.setattr(FollowOn, "_goal", lambda follow, movement: {})
        monkeypatch.setattr(follow_on, "_PlacedWorld", lambda planner, state: state)
        monkeypatch.setattr(follow_on, "ArmPlanMargins", lambda world, names: world)
        monkeypatch.setattr(follow_on, "least_distances", self.least_distances)
        monkeypatch.setattr(follow_on.api, "plan_constrained_dual_arm_linear", self.planned(1.0))
        monkeypatch.setattr(follow_on.api, "plan_dual_arm_linear_independent", self.planned(2.0))

    def planned(self, first: float):
        def plan(planner, state, report, **kwargs):
            if state in self.fails:
                report.update(reason="no_candidate", waypoint=2, n_waypoints=3)
                return None
            # The planner leaves its world somewhere else.
            planner.set_robot_cell_state("anywhere")
            return SimpleNamespace(points=[SimpleNamespace(joint_values=[first + 0.1 * k] * 12) for k in range(3)])
        return plan

    def least_distances(self, rules, rows, reach):
        self.measured.append((rules, [row[0] for row in rows], reach))
        return self.least.get(rules, {})


def test_an_end_is_taken_when_the_robots_own_parts_keep_a_centimetre_on_the_insert_and_the_retreat(monkeypatch):
    moves = Moves(monkeypatch)
    # A tool a millimetre from its own arm, or the held bar near the robot, is not what is asked about.
    moves.least["insert"] = {"tool_own_arm": {"mm": 1.0, "pair": ["a", "b"], "row": 0},
                             "held_robot": {"mm": 2.0, "pair": ["a", "bar"], "row": 0}}
    assert moves.follow(END) == ""
    assert moves.follow.keyframes == [{"end": END, "insert": [1.2] * 12, "retreat": [2.2] * 12}]
    # Each move is measured at all its waypoints, up to the arm plan margin.
    assert follow_on.OWN_PARTS_ROOM == 0.01
    assert moves.measured == [("insert", pytest.approx([1.0, 1.1, 1.2]), 0.01),
                              ("retreat", pytest.approx([2.0, 2.1, 2.2]), 0.01)]
    # ! The world is placed at the move's start again before it is measured.
    assert moves.placed == ["anywhere", "insert", "anywhere", "retreat"]


def test_an_end_whose_insert_brings_the_robots_own_parts_closer_is_refused(monkeypatch):
    """B39 on 8 Dec: its insert passed 0.35 mm from the bulkhead as planned, and hit it with the base 1.7 deg off."""
    moves = Moves(monkeypatch)
    moves.least["insert"] = {"self": {"mm": 0.35, "pair": [BULKHEAD, UPPER_ARM], "row": 1}}
    assert moves.follow(END) == (f"insert: the robot's own parts keep only 0.3 mm of 10 mm ({BULKHEAD} - {UPPER_ARM}, "
                                 "after waypoint 1 of 3)")
    # The retreat is not planned, and no joints are kept for the end.
    assert [move for move, _rows, _reach in moves.measured] == ["insert"] and moves.follow.keyframes == []
    assert moves.follow.keyframes_at(END) is None


def test_an_end_whose_retreat_brings_the_robots_own_parts_closer_is_refused(monkeypatch):
    moves = Moves(monkeypatch)
    moves.least["retreat"] = {"self": {"mm": 9.36, "pair": ["robot/base_link", "robot/forearm"], "row": 2}}
    assert moves.follow(END).startswith("retreat: the robot's own parts keep only 9.4 mm of 10 mm (robot/base_link")
    assert moves.follow.keyframes == []


def test_a_move_that_cannot_be_planned_is_refused_with_its_cause_and_not_measured(monkeypatch):
    moves = Moves(monkeypatch)
    moves.fails = {"retreat"}
    assert moves.follow(END) == "retreat: no_candidate at waypoint 2 of 3"
    assert [move for move, _rows, _reach in moves.measured] == ["insert"]
    moves.fails = {"insert"}
    assert moves.follow(END) == "insert: no_candidate at waypoint 2 of 3"
