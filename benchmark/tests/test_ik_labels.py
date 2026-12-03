"""Checks for the IK solution labels (``motion_planner.ik_labels``) and the goal picked on the start's solutions.

No robot: the arms' analytical solver answers; the branch pairs at the goal are handed over by a stand-in.
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_ik_labels.py -q
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from husky_assembly_tamp.keyframe import ssik_inprocess
from husky_assembly_tamp.motion_planner import api, ik_labels
from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt import core

ARMS = ("left", "right")


def solutions(arm: str, q6) -> list:
    """Every IK solution of the flange pose the joints ``q6`` reach."""
    return [q for q, _residual in ssik_inprocess.solve(arm, ssik_inprocess.fk(arm, q6))]


def with_signs(arm: str, q6, signs: str) -> np.ndarray:
    """The solution with these signs at the flange pose of ``q6``."""
    return next(q for q in solutions(arm, q6) if ik_labels.arm_label(arm, q).signs == signs)


@pytest.mark.parametrize("arm", ARMS)
def test_the_solutions_at_a_pose_carry_different_labels_and_the_jacobian_agrees(arm):
    rng = np.random.default_rng(3)
    ratios = []
    for _ in range(20):
        found = solutions(arm, rng.uniform(-2.0, 2.0, 6))
        labels = [ik_labels.arm_label(arm, q) for q in found]
        assert len(found) >= 2 and len({label.signs for label in labels}) == len(found)
        ratios += [np.linalg.det(ssik_inprocess.jacobian(arm, q)) / np.prod(label.measures)
                   for q, label in zip(found, labels) if abs(np.prod(label.measures)) > 1e-3]
    # The determinant is one constant times the three measures (nearly: the calibrated arm is not an ideal UR).
    assert 0.1 < min(ratios) and max(ratios) < 0.25


def test_a_whole_turn_of_wrist_2_keeps_the_signs_but_is_another_solution():
    q = np.array([0.3, -1.2, 1.4, -0.5, 1.0, 0.2])
    turned = q.copy()
    turned[ik_labels.WRIST_2] -= 2.0 * np.pi
    a, b = ik_labels.arm_label("left", q), ik_labels.arm_label("left", turned)
    assert a.signs == b.signs and a.half_turns != b.half_turns and not a.same_solution(b)
    assert a.measures == pytest.approx(b.measures)
    # Other joints' whole turns do not matter.
    turned = q.copy()
    turned[3] += 2.0 * np.pi
    assert a.same_solution(ik_labels.arm_label("left", turned))


@pytest.mark.parametrize("joint", (ik_labels.ELBOW, ik_labels.WRIST_2))
def test_at_a_sine_of_zero_the_sign_is_the_half_turns(joint):
    q = np.array([0.3, -1.2, 1.4, -0.5, 1.0, 0.2])
    for value, half_turn, sign in ((0.0, 0, "+"), (np.pi, 1, "-"), (-np.pi, -1, "-"), (-1e-12, -1, "-"),
                                   (np.pi - 1e-12, 0, "+")):
        q[joint] = value
        label = ik_labels.arm_label("left", q)
        which = (ik_labels.ELBOW, ik_labels.WRIST_2).index(joint)
        assert label.half_turns[which] == half_turn and label.signs[1 + which] == sign
        assert ik_labels.MEASURES[1 + which] in label.near_singularity()


def test_a_measure_under_its_margin_is_named_and_one_over_it_is_not():
    q = np.array([0.3, -1.2, 1.4, -0.5, 1.0, 0.2])
    assert ik_labels.arm_label("left", q).near_singularity() == []
    assert ik_labels.near_singularity(np.concatenate([q, q])) == []
    for joint, name, margin in ((ik_labels.ELBOW, "elbow", 0.05), (ik_labels.WRIST_2, "wrist", 0.05)):
        inside, outside = q.copy(), q.copy()
        inside[joint], outside[joint] = np.arcsin(0.8 * margin), np.arcsin(1.2 * margin)
        assert ik_labels.arm_label("right", inside).near_singularity() == [name]
        assert ik_labels.arm_label("right", outside).near_singularity() == []
        found = ik_labels.near_singularity(np.concatenate([q, inside]))
        assert [(entry["arm"], entry["measure"]) for entry in found] == [("right", name)]
        assert found[0]["value"] == pytest.approx(0.8 * margin)
    # The shoulder: the wrist centre 3 cm, then 9 cm from the plane through the shoulder's axes.
    lift = with_shoulder_measure(q, 0.03)
    assert ik_labels.arm_label("left", lift).near_singularity() == ["shoulder"]
    assert ik_labels.arm_label("left", with_shoulder_measure(q, 0.09)).near_singularity() == []


def with_shoulder_measure(q6, distance: float) -> np.ndarray:
    """``q6`` with its shoulder lift moved (by bisection) until the shoulder measure is ``distance``."""
    def measure(lift):
        q = np.array(q6, dtype=float)
        q[1] = lift
        return ik_labels.arm_label("left", q).measures[0] - distance, q
    low, high = -3.0, -2.0
    assert measure(low)[0] * measure(high)[0] < 0.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if measure(low)[0] * measure(mid)[0] > 0.0 else (low, mid)
    return measure(low)[1]


class Ends:
    """A start, and the goal pose's branch pairs with a stand-in for the endpoint IK that walks them."""

    def __init__(self, monkeypatch, start_signs=("+-+", "-++"), colliding=()):
        home = np.array([0.4, -1.3, 1.5, -0.6, 1.1, 0.3])
        goal = np.array([-0.2, -1.0, 1.2, -0.9, 0.8, -0.4])
        self.start = np.concatenate([with_signs(arm, home, signs) for arm, signs in zip(ARMS, start_signs)])
        self.pairs = [np.concatenate(pair) for pair in product(solutions("left", goal), solutions("right", goal))]
        self.calls, self.colliding = 0, [np.asarray(conf) for conf in colliding]
        monkeypatch.setattr(core, "solve_endpoint_dual_arm_ik", self.endpoint_ik)
        monkeypatch.setattr(api, "_build_cfab_collision_fn", lambda *args: self.collides)

    def goal(self, left: str, right: str) -> np.ndarray:
        """The goal pose's branch pair with these signs."""
        return next(conf for conf in self.pairs if self.signs(conf) == (left, right))

    @staticmethod
    def signs(conf) -> tuple:
        return tuple(label.signs for label in ik_labels.conf_labels(conf).values())

    def collides(self, conf) -> bool:
        return any(np.allclose(conf, other) for other in self.colliding)

    def endpoint_ik(self, *, collision_fn, **_kwargs):
        self.calls += 1
        return next((conf for conf in self.pairs if not collision_fn(conf)), None)

    def pick(self, goal, pinned: bool, check_collision: bool = True):
        scene = dict.fromkeys(("robot", "arm_joints", "tool_link_left", "tool_link_right", "grasp_bar_from_left",
                               "grasp_bar_from_right"))
        planner = type("Planner", (), {"set_robot_cell_state": lambda self, state: None})()
        return api._goal_on_start_solution(planner, None, [], scene, self.start, goal, None, goal_pinned=pinned,
                                           check_collision=check_collision)


def test_a_goal_on_the_starts_solutions_is_kept_without_asking_the_ik(monkeypatch):
    ends = Ends(monkeypatch)
    given = ends.goal("+-+", "-++")
    for pinned in (True, False):
        goal, info, same = ends.pick(given, pinned)
        assert same and goal is given and ends.calls == 0
        assert info["same"] and not info["goal_repicked"]
        assert info["start"]["left"]["signs"] == info["goal"]["left"]["signs"] == "+-+"


def test_a_pinned_goal_on_other_solutions_is_not_searched_for_and_not_changed(monkeypatch):
    ends = Ends(monkeypatch)
    given = ends.goal("+--", "-++")
    goal, info, same = ends.pick(given, pinned=True)
    assert not same and goal is given and ends.calls == 0
    assert info["goal"]["left"]["signs"] == "+--" and info["start"]["left"]["signs"] == "+-+" and not info["same"]


@pytest.mark.parametrize("pinned", (True, False))
def test_an_end_near_a_singularity_is_searched_for_as_given_and_named(monkeypatch, pinned):
    ends = Ends(monkeypatch)
    given = ends.goal("+--", "-++")
    ends.start[ik_labels.WRIST_2] = 0.03  # the left wrist nearly straight: its sign says nothing
    goal, info, search = ends.pick(given, pinned)
    assert search and goal is given and ends.calls == 0 and not info["same"] and not info["goal_repicked"]
    assert [(n["end"], n["arm"], n["measure"]) for n in info["near_singularity"]] == [("start", "left", "wrist")]


def test_a_free_goal_moves_to_the_pair_on_the_starts_solutions(monkeypatch):
    ends = Ends(monkeypatch)
    goal, info, same = ends.pick(ends.goal("+--", "--+"), pinned=False)
    assert same and ends.signs(goal) == ("+-+", "-++")
    assert info["same"] and info["goal_repicked"] and info["goal_first_pick"]["left"]["signs"] == "+--"
    assert info["goal"]["right"]["signs"] == "-++"


def test_a_free_goal_whose_matching_pair_collides_fails(monkeypatch):
    ends = Ends(monkeypatch)
    ends.colliding = [ends.goal("+-+", "-++")]
    given = ends.goal("+--", "-++")
    goal, info, same = ends.pick(given, pinned=False)
    assert not same and goal is given and not info["goal_repicked"]
    # Without collision checks (stage 2) the pair is taken.
    goal, info, same = ends.pick(given, pinned=False, check_collision=False)
    assert same and ends.signs(goal) == ("+-+", "-++")
