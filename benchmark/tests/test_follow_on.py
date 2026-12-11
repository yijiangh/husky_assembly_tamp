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
                                    mirror=SimpleNamespace(lend=lend), own={"bars/B1", "joints/J1-2_male"})

        @contextmanager
        def floor_added(planner, state):
            yield state

        monkeypatch.setattr(follow_on, "floor_added", floor_added)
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

    def least_distances(self, rules, rows, reach, pair_class):
        self.measured.append((rules, [row[0] for row in rows], reach))
        return self.least.get(rules, {})


def test_an_end_is_taken_when_the_robots_own_parts_keep_a_centimetre_on_the_insert_and_the_retreat(monkeypatch):
    moves = Moves(monkeypatch)
    # A tool a millimetre from its own arm, or the held bar near the robot, is not what is asked about.
    # The robot's own parts 12 mm apart and an arm link 11.6 mm from a built bar (Rhino's B56) are room enough.
    moves.least["insert"] = {"self": {"mm": 12.0, "pair": ["a", "b"], "row": 0},
                             "link": {"mm": 45.0, "pair": ["a", "bar"], "row": 0}}
    moves.least["retreat"] = {"link": {"mm": 11.6, "pair": ["a", "bar"], "row": 0}}
    assert moves.follow(END) == ""
    # The end's room is the least its arm links keep along the two moves.
    assert moves.follow.keyframes == [{"end": END, "insert": [1.2] * 12, "retreat": [2.2] * 12,
                                       "room_m": pytest.approx(0.0116)}]
    assert moves.follow.room_at(END) == pytest.approx(0.0116) and moves.follow.room_at([0.2] * 12) is None
    # Each move is measured at all its waypoints, up to where room is told.
    assert (follow_on.PLAN_MARGIN, follow_on.ROOM_REACH) == (0.01, 0.10)
    assert moves.measured == [("insert", pytest.approx([1.0, 1.1, 1.2]), 0.10),
                              ("retreat", pytest.approx([2.0, 2.1, 2.2]), 0.10)]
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


def test_an_end_whose_insert_brings_an_arm_link_within_the_plan_margin_of_the_floor_is_refused(monkeypatch):
    """B20 on 8 Dec: a forearm 32.5 mm over the floor, a 30 mm insert down, and the base 12 mm low in the lab."""
    moves = Moves(monkeypatch)
    moves.least["insert"] = {"link": {"mm": 3.6, "pair": ["ground/WG0", "robot/left_ur_arm_forearm_link"], "row": 6}}
    assert moves.follow(END) == ("insert: an arm link keeps only 3.6 mm of 10 mm (ground/WG0 - "
                                 "robot/left_ur_arm_forearm_link, after waypoint 6 of 3)")
    assert moves.follow.keyframes == [] and moves.follow.room_at(END) is None
    # With room for the links, more than the reach is told as the reach.
    moves.least["insert"] = {}
    assert moves.follow(END) == "" and moves.follow.room_at(END) == follow_on.ROOM_REACH


def test_an_end_whose_retreat_brings_an_arm_link_within_the_plan_margin_of_a_built_bar_is_refused(monkeypatch):
    moves = Moves(monkeypatch)
    # A built bar against an arm link is asked about as a link's room.
    built = SimpleNamespace(pair_class=lambda first, second: "robot_built")
    assert moves.follow._asked(built, "bars/B2", "robot/right_ur_arm_wrist_1_link") == "link"
    moves.least["retreat"] = {"link": {"mm": 7.5, "pair": ["bars/B2", "robot/right_ur_arm_wrist_1_link"], "row": 1}}
    assert moves.follow(END) == ("retreat: an arm link keeps only 7.5 mm of 10 mm (bars/B2 - "
                                 "robot/right_ur_arm_wrist_1_link, after waypoint 1 of 3)")
    assert moves.follow.keyframes == [] and moves.follow.room_at(END) is None


def test_an_ends_room_is_told_up_to_the_reach(monkeypatch):
    moves = Moves(monkeypatch)
    moves.least["insert"] = {"link": {"mm": 150.0, "pair": ["a", "floor"], "row": 0}}
    moves.least["retreat"] = {"link": {"mm": 120.0, "pair": ["a", "bars/B2"], "row": 0}}
    assert moves.follow(END) == "" and moves.follow.room_at(END) == follow_on.ROOM_REACH


def test_what_a_pair_is_asked_about_for():
    follow = object.__new__(FollowOn)
    follow.own = {"bars/B1", "joints/J1-2_male"}
    classes = {}
    rules = SimpleNamespace(pair_class=lambda first, second: classes[frozenset((first, second))])
    forearm, wrist, other, tool = (f"robot/{name}" for name in (
        "left_ur_arm_forearm_link", "left_ur_arm_wrist_3_link", "right_ur_arm_forearm_link", "base_link"))

    def asked(first, second, name):
        classes[frozenset((first, second))] = name
        return follow._asked(rules, first, second)

    # An arm link against the floor, the ground or a built part; not against the carried bar's own, once released.
    assert asked(forearm, "floor", "floor") == asked("ground/WG0", forearm, "robot_built") == "link"
    assert asked(forearm, "joints/J3-4_male", "robot_built") == "link"
    assert asked(forearm, "bars/B1", "robot_built") == asked(forearm, "joints/J1-2_male", "robot_built") == ""
    # Not the tools (2.4 mm from the mate's joint at Rhino's postures), the base's links or other robots.
    assert asked("tools/cindy/AT3L", "joints/J3-4_male", "robot_built") == asked(tool, "bars/B2", "robot_built") == ""
    assert asked(forearm, "tools/alice", "other_robots") == asked("bars/B1", "bars/B2", "held_built") == ""
    # The robot's own parts, but not two links of one arm (Rhino's B22: 8.4 mm) nor a tool and its own arm.
    assert asked(forearm, other, "self") == asked(forearm, tool, "self") == "self"
    assert asked(forearm, "tools/cindy/AT3R", "self") == "self"
    assert asked(forearm, wrist, "self") == asked(wrist, "tools/cindy/AT3L", "tool_own_arm") == ""


def test_a_move_that_cannot_be_planned_is_refused_with_its_cause_and_not_measured(monkeypatch):
    moves = Moves(monkeypatch)
    moves.fails = {"retreat"}
    assert moves.follow(END) == "retreat: no_candidate at waypoint 2 of 3"
    assert [move for move, _rows, _reach in moves.measured] == ["insert"]
    moves.fails = {"insert"}
    assert moves.follow(END) == "insert: no_candidate at waypoint 2 of 3"
