"""Checks for the whole turn each joint of a picked end posture is put on, and the report of a start at a limit.

No robot. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_joint_turns.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

from husky_assembly_tamp.keyframe.ssik_inprocess import joint_limits
from husky_assembly_tamp.motion_planner import api
from husky_assembly_tamp.motion_planner.ssik_ik import joints_near_limits, roomiest_turns

DEG = np.pi / 180.0
#: A UR's limits: pan two turns, lift 270 degrees, elbow half a turn, the wrists 240 degrees.
LIMITS = [(-360 * DEG, 360 * DEG), (-270 * DEG, 270 * DEG), (-180 * DEG, 180 * DEG)] + [(-240 * DEG, 240 * DEG)] * 3


def test_each_joint_moves_to_the_turn_with_the_most_room():
    q = np.array([350.0, -200.0, 170.0, -239.0, 120.0, 181.0]) * DEG
    out = roomiest_turns(q, LIMITS)
    assert out / DEG == pytest.approx([-10.0, 160.0, 170.0, 121.0, 120.0, -179.0])
    # The same posture: whole turns only, and inside the limits.
    assert np.allclose(np.sin(out), np.sin(q)) and np.allclose(np.cos(out), np.cos(q))
    assert all(lo <= value <= hi for value, (lo, hi) in zip(out, LIMITS))


def test_a_joint_keeps_its_turn_on_a_tie_and_the_choice_is_stable():
    q = np.array([180.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * DEG
    assert roomiest_turns(q, LIMITS)[0] == q[0]
    once = roomiest_turns(np.array([300.0, 250.0, -100.0, 200.0, -230.0, 10.0]) * DEG, LIMITS)
    assert np.array_equal(roomiest_turns(once, LIMITS), once)


def test_joints_near_a_limit_are_listed_with_their_room():
    q = np.array([0.0, 268.0, 0.0, -238.0, 0.0, 100.0]) * DEG
    near = joints_near_limits(q, LIMITS, 5.0 * DEG)
    assert [entry["index"] for entry in near] == [1, 3]
    assert [entry["room"] / DEG for entry in near] == pytest.approx([2.0, 2.0])


def test_a_fixed_start_at_a_limit_is_reported_with_the_roomier_turn():
    names = [f"joint_{i}" for i in range(12)]
    start = np.zeros(12)
    lower = joint_limits("right")[3][0]
    start[9] = lower + 1.0 * DEG  # the right arm's wrist_1, a degree inside its lower limit
    start[2] = joint_limits("left")[2][1] - 2.0 * DEG  # the left elbow: no other turn inside its limits
    found = {entry["joint"]: entry for entry in api._near_limits(start, names)}
    assert set(found) == {"joint_2", "joint_9"}
    assert found["joint_9"]["room_deg"] == pytest.approx(1.0)
    assert found["joint_9"]["roomier_turn_deg"] == pytest.approx(np.degrees(start[9]) + 360.0)
    assert found["joint_2"]["roomier_turn_deg"] is None
    assert api._near_limits(np.zeros(12), names) == []

    # The picked goal's turns: the wrist moves a whole turn, the rest stays.
    moved = api._on_roomiest_turns(start)
    assert moved[9] == pytest.approx(start[9] + 2.0 * np.pi)
    assert np.array_equal(np.delete(moved, 9), np.delete(start, 9))


def test_a_paths_least_room_to_a_joint_limit_is_found_along_all_its_rows():
    names = [f"joint_{i}" for i in range(12)]
    path = np.zeros((5, 12))
    path[3, 5] = joint_limits("left")[5][1] - 1.3 * DEG  # the left wrist_3 passes its upper limit in the middle
    room = api._least_room(path, names)
    assert (room["joint"], room["row"], room["near"]) == ("joint_5", 3, True)
    assert room["room_deg"] == pytest.approx(1.3)
    assert room["value_deg"] == pytest.approx(np.degrees(joint_limits("left")[5][1]) - 1.3)
    assert not api._least_room(np.zeros((5, 12)), names)["near"]
