"""Checks for the IK solution labels (``motion_planner.ik_labels``) and the goal picked on the start's solutions.

No robot: the arms' analytical solver answers; the branch pairs at the goal are handed over by a stand-in, or by the
real endpoint IK with each arm's base at the world's origin (``RealEnds``).
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_ik_labels.py -q
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pybullet_planning as pp
import pytest

from husky_assembly_tamp.keyframe import ssik_inprocess
from husky_assembly_tamp.motion_planner import api, ik_labels, ssik_ik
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
        self.missing = {}  # what the limits' diagnosis answers when no pair is on the start's solutions
        monkeypatch.setattr(core, "solve_endpoint_dual_arm_ik", self.endpoint_ik)
        monkeypatch.setattr(api, "_arms_without_start_solution", lambda *args: self.missing)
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


def test_a_pinned_goal_on_other_solutions_is_refused_unchanged_with_the_pair_to_plan_to_instead(monkeypatch):
    ends = Ends(monkeypatch)
    given = ends.goal("+--", "-++")
    goal, info, same = ends.pick(given, pinned=True)
    assert not same and goal is given and not info["goal_repicked"]
    assert info["goal"]["left"]["signs"] == "+--" and info["start"]["left"]["signs"] == "+-+" and not info["same"]
    assert np.allclose(info["goal_on_start_solutions"]["joints"], ends.goal("+-+", "-++"))
    # With that pair colliding there is none to offer, and the reason says so.
    ends.colliding = [ends.goal("+-+", "-++")]
    assert ends.pick(given, pinned=True)[1]["goal_on_start_solutions"] == {"joints": None, "reason": "collides",
                                                                           "pairs": 1}


@pytest.mark.parametrize("pinned", (True, False))
def test_an_end_near_a_singularity_is_searched_for_as_given_and_named(monkeypatch, pinned):
    ends = Ends(monkeypatch)
    given = ends.goal("+--", "-++")
    ends.start[ik_labels.WRIST_2] = 0.03  # the left wrist nearly straight: its sign says nothing
    goal, info, search = ends.pick(given, pinned)
    assert search and goal is given and ends.calls == 0 and not info["same"] and not info["goal_repicked"]
    assert [(n["end"], n["arm"], n["measure"]) for n in info["near_singularity"]] == [("start", "left", "wrist")]


def test_an_end_near_a_singularity_does_not_hide_a_clear_difference_on_the_other_arm(monkeypatch):
    # * The start's left wrist is nearly straight; the goal's right arm has its shoulder and elbow clearly flipped.
    ends = Ends(monkeypatch)
    given = ends.goal("+-+", "+-+")
    ends.start[ik_labels.WRIST_2] = 0.03
    assert ik_labels.clear_differences(ends.start, given) == [{"arm": "right", "measure": "shoulder"},
                                                              {"arm": "right", "measure": "elbow"}]
    goal, info, search = ends.pick(given, pinned=True)
    assert not search and goal is given and info["goal_on_start_solutions"]["joints"] is not None
    goal, info, search = ends.pick(given, pinned=False)
    assert search and info["goal_repicked"] and ik_labels.same_solutions(ends.start, goal)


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
    assert info["goal_on_start_solutions"] == {"joints": None, "reason": "collides", "pairs": 1}
    # Without collision checks (stage 2) the pair is taken.
    goal, info, same = ends.pick(given, pinned=False, check_collision=False)
    assert same and ends.signs(goal) == ("+-+", "-++")


def test_a_free_goal_with_no_pair_on_the_starts_solutions_says_which_arm_and_why(monkeypatch):
    ends = Ends(monkeypatch)
    ends.pairs = [conf for conf in ends.pairs if ends.signs(conf)[1] != "-++"]
    for missing, reason in (({"right": "past_joint_limit"}, "past_joint_limit"),
                            ({"right": "no_such_solution"}, "no_such_solution"),
                            ({"left": "past_joint_limit", "right": "no_such_solution"}, "no_such_solution")):
        ends.missing = missing
        goal, info, same = ends.pick(ends.goal("+--", "--+"), pinned=False)
        assert not same and info["goal_on_start_solutions"] == {"joints": None, "reason": reason, "arms": missing}


class RealEnds:
    """A start and a goal pose for the real endpoint IK, no robot: both arm bases at the world's origin, the bar's
    frame the left flange's."""

    def __init__(self, monkeypatch, start, goal):
        monkeypatch.setattr(ssik_ik, "verify_ssik_joint_order", lambda *args, **kwargs: None)
        monkeypatch.setattr(ssik_ik, "target_in_arm_base", lambda robot, arm, pose: pp.tform_from_pose(pose))
        monkeypatch.setattr(core, "validate_dual_arm_bar_pose", lambda **kwargs: True)
        monkeypatch.setattr(api, "_build_cfab_collision_fn", lambda *args: lambda conf: False)
        self.start, self.given = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        left, right = (pp.pose_from_tform(ssik_inprocess.fk(arm, self.given[ssik_ik.ARM_SLICE[arm]])) for arm in ARMS)
        self.bar = left
        self.scene = {"robot": 0, "arm_joints": None, "tool_link_left": None, "tool_link_right": None,
                      "grasp_bar_from_left": pp.unit_pose(),
                      "grasp_bar_from_right": pp.multiply(pp.invert(left), right)}

    def pick(self, pinned: bool):
        planner = type("Planner", (), {"set_robot_cell_state": lambda self, state: None})()
        return api._goal_on_start_solution(planner, None, [], self.scene, self.start, self.given, self.bar,
                                           goal_pinned=pinned, check_collision=True)


HOME = np.array([0.4, -1.3, 1.5, -0.6, 1.1, 0.3])
AWAY = np.array([-0.2, -1.0, 1.2, -0.9, 0.8, -0.4])


def test_the_real_endpoint_ik_finds_the_pair_on_the_starts_solutions(monkeypatch):
    start = np.concatenate([HOME, HOME])
    home_label = ik_labels.arm_label("left", HOME)
    # The goal given: the left arm on another solution than the start's, at the flange pose AWAY reaches.
    other = np.concatenate([next(q for q in solutions("left", AWAY)
                                 if not ik_labels.arm_label("left", q).same_solution(home_label)
                                 and ik_labels.arm_label("left", q).signs != ik_labels.arm_label("left", AWAY).signs),
                            AWAY])
    ends = RealEnds(monkeypatch, start, other)
    assert not ik_labels.same_solutions(start, other)
    goal, info, search = ends.pick(pinned=False)
    assert search and info["goal_repicked"] and ik_labels.same_solutions(start, goal)
    for arm in ARMS:  # the same flange poses as the goal given
        part = ssik_ik.ARM_SLICE[arm]
        assert np.allclose(ssik_inprocess.fk(arm, goal[part]), ssik_inprocess.fk(arm, other[part]), atol=1e-6)
    # Pinned: refused as it is, with the same pair to plan to instead.
    goal_pinned, info, search = ends.pick(pinned=True)
    assert not search and goal_pinned is ends.given
    assert np.allclose(info["goal_on_start_solutions"]["joints"], goal)


def test_the_real_endpoint_ik_offers_the_whole_turn_copy_on_the_starts_half_turns(monkeypatch):
    # * The start's left wrist_2 is in the half turn from -240 to -180 degrees; the goal given has it a whole turn
    # * up. The same signs, another solution: the pair found is the copy a whole turn down.
    start, given = np.concatenate([HOME, HOME]), np.concatenate([AWAY, AWAY])
    start[ik_labels.WRIST_2], given[ik_labels.WRIST_2] = np.radians(-200.0), np.radians(150.0)
    ends = RealEnds(monkeypatch, start, given)
    assert ik_labels.conf_labels(start)["left"].signs == ik_labels.conf_labels(given)["left"].signs
    goal, info, search = ends.pick(pinned=False)
    assert search and info["goal_repicked"]
    assert goal[ik_labels.WRIST_2] == pytest.approx(np.radians(150.0 - 360.0))


def test_the_real_endpoint_ik_says_when_the_starts_solution_lies_past_a_joint_limit(monkeypatch):
    # * As above with the goal's wrist_2 at 60 degrees: its copy a whole turn down, -300, is past the -240 limit.
    start, given = np.concatenate([HOME, HOME]), np.concatenate([AWAY, AWAY])
    start[ik_labels.WRIST_2], given[ik_labels.WRIST_2] = np.radians(-200.0), np.radians(60.0)
    for pinned in (True, False):
        goal, info, search = RealEnds(monkeypatch, start, given).pick(pinned)
        assert not search and not info["goal_repicked"]
        assert info["goal_on_start_solutions"] == {"joints": None, "reason": "past_joint_limit",
                                                   "arms": {"left": "past_joint_limit"}}
