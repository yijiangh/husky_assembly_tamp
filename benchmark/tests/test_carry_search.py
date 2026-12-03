"""Checks for ``carry_search``: the BiRRT's own choice of a loading posture and a goal posture.

No robot and no cell: the postures, the search and the two checks of a path's ends are stand-ins (``Carry``); only
the pairing uses the real IK labels. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_carry_search.py -q
"""
from __future__ import annotations

from contextlib import contextmanager
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest

from husky_assembly_tamp.motion_planner import api, carry_search, ik_labels
from husky_assembly_tamp.motion_planner.holding_prm.holding import arm_limits

TURN = 2.0 * np.pi
# A posture well away from every singularity (a loading posture of bar B39), and the index of the left elbow.
POSTURE = np.array([0.405, -1.135, 1.138, -2.316, 1.292, 1.270, 1.869, 0.007, 1.292, -0.013, 0.820, -2.729])
LEFT_ELBOW, LEFT_WRIST_3 = 2, 5
CLASSES = ("horizontal", "vertical", "back")


MADE = count()


def start(label: str, pose: int = 0, conf=None, carry: str = "horizontal") -> dict:
    """A loading posture as ``start_postures`` gives it; without joints, each a little further from ``POSTURE``."""
    return {"conf": np.array(POSTURE - 1e-3 * next(MADE) if conf is None else conf, dtype=float), "pose": pose,
            "carry": carry,
            "label": label, "source": "file", "midpoint": [0.0, 0.0, 1.0], "roll_deg": 0.0}


# -----------------------------------------------------------------------------
# * Candidates and pairs
# -----------------------------------------------------------------------------


def test_pairs_are_the_ends_on_the_same_ik_solutions_nearest_first():
    assert not ik_labels.near_singularity(POSTURE)
    near, far, other = POSTURE + 0.1, POSTURE + 0.3, POSTURE.copy()
    other[LEFT_ELBOW] = -other[LEFT_ELBOW]  # the left elbow the other way: another IK solution
    pairs = carry_search.pair_up([start("a")], [far, other, near], arm_limits())
    assert [pair["start"]["label"] for pair in pairs] == ["a", "a"]
    assert np.allclose(pairs[0]["goal"], near) and np.allclose(pairs[1]["goal"], far)
    assert pairs[0]["joint_distance"] == pytest.approx(np.linalg.norm(near - POSTURE))
    assert pairs[0]["joint_distance"] < pairs[1]["joint_distance"]


def test_a_pairs_goal_sits_on_the_whole_turns_nearest_its_start():
    goal = POSTURE + 0.1
    goal[LEFT_WRIST_3] -= TURN  # the same posture, the wrist a whole turn back (inside its limits)
    pairs = carry_search.pair_up([start("a")], [goal], arm_limits())
    assert len(pairs) == 1 and np.allclose(pairs[0]["goal"], POSTURE + 0.1)


def test_start_postures_are_every_posture_of_every_loading_pose_with_its_pose_noted(monkeypatch):
    asked = []
    monkeypatch.setattr(carry_search, "carry_bar_pose", lambda model, carry, midpoint, roll: np.eye(4) * roll)
    monkeypatch.setattr(carry_search, "expand_bar_pose", lambda tools, pose, turns, counters, allow_rescue: (
        asked.append((pose, turns)) or [{"conf": [float(len(asked))] * 12}] * len(asked)))
    tools = SimpleNamespace(model=SimpleNamespace(home_conf12=np.full(12, 0.25)))
    poses = [{"carry": "horizontal", "midpoint": [0.4, 0.0, 1.2], "roll_deg": 90.0, "label": "h", "source": "file"},
             {"carry": "back", "midpoint": [0.0, 0.0, 1.1], "roll_deg": -90.0, "label": "b", "source": "file"}]
    found = carry_search.start_postures(tools, 2.0 * np.eye(4), poses, {})
    # One posture at the first pose, two at the second.
    assert [(posture["pose"], posture["label"], posture["carry"]) for posture in found] == [
        (0, "h", "horizontal"), (1, "b", "back"), (1, "b", "back")]
    assert all(turns == [("home", [0.25] * 12)] for _pose, turns in asked)
    # The loading pose is given in the robot's frame: the bar pose asked for is the robot's pose times it.
    assert np.allclose(asked[0][0], 2.0 * np.eye(4) * np.radians(90.0))
    assert found[1]["midpoint"] == [0.0, 0.0, 1.1] and found[1]["roll_deg"] == -90.0


def test_listed_poses_are_offered_at_every_roll_about_the_bar():
    listed = {"carry": "vertical", "midpoint": [0.8, 0.0, 0.6], "roll_deg": 60.0, "label": "v", "source": "file"}
    offered = carry_search.with_rolls([listed])
    assert offered[0] == listed and len(offered) == 12
    assert sorted(pose["roll_deg"] for pose in offered) == list(np.arange(-180.0, 180.0, 30.0))
    assert all(pose["source"] == "roll" and pose["midpoint"] == listed["midpoint"] for pose in offered[1:])


def test_the_grid_holds_poses_of_the_three_classes_marked_as_grid():
    grid = carry_search.grid_poses(0.3)
    assert {pose["carry"] for pose in grid} == {"horizontal", "vertical", "back"}
    assert all(pose["source"] == "grid" and pose["label"] == f"grid_{pose['carry']}" for pose in grid)


def test_a_posture_is_asked_about_once_and_its_refusal_kept():
    asked = []
    verdicts = carry_search.Verdicts(lambda conf: asked.append(conf) or ("too low" if conf[0] < 0.0 else ""))
    low, fine = -np.ones(12), np.ones(12)
    assert [verdicts(low), verdicts(fine), verdicts(low), verdicts(low + 1e-6)] == ["too low", "", "too low",
                                                                                   "too low"]
    assert len(asked) == 2 and [entry["reason"] for entry in verdicts.refused] == ["too low"]
    assert carry_search.Verdicts(None)(low) == ""


# -----------------------------------------------------------------------------
# * The plan: the classes in order, the drive in first, searches in rounds, the reasons
# -----------------------------------------------------------------------------


class Carry:
    """``plan_carry`` with stand-ins for the scene, the postures and the search; what was searched and asked is kept.

    Attributes:
        tiers: "listed" and "grid" -> that tier's loading postures (``start``), of any class.
        goals: the goal pose's free postures; ``branch_pairs`` how many there were before the collision check.
        connects: label of a loading posture -> the time limit from which its search finds a path.
        refuse_start, refuse_goal: labels whose loading posture, or whose path's end, is refused.
        drive_length: label -> the length of its drive in (``start_accept``'s ``summary``).
        searched: per search, (label, time limit); ``asked``: per question, ("goal" or "start", label).
    """

    def __init__(self, monkeypatch, tiers=None):
        self.tiers = {"grid": [], **(tiers if tiers is not None else {"listed": [start("a"), start("b", pose=1)]})}
        self.goals, self.branch_pairs = [POSTURE + 0.1], 4
        self.connects, self.refuse_start, self.refuse_goal, self.post_fails = {}, set(), set(), set()
        self.drive_length = {}
        self.searched, self.asked, self.solved = [], [], []
        self.now = 0.0
        monkeypatch.setattr(carry_search, "perf_counter", lambda: self.now)
        monkeypatch.setattr(carry_search, "strict_carry_state", lambda state: (state, [("bar", "mate")]))
        monkeypatch.setattr(carry_search, "floor_added", self.floor)
        monkeypatch.setattr(carry_search, "holding_model", lambda *args: (
            SimpleNamespace(limits=arm_limits(), home_conf12=np.zeros(12)), np.eye(4)))
        monkeypatch.setattr(carry_search, "fast_collision_fn", lambda *args: None)
        monkeypatch.setattr(carry_search, "expand_bar_pose", self.goal_postures)
        monkeypatch.setattr(carry_search, "start_postures", self.start_postures)
        monkeypatch.setattr(carry_search, "grid_poses", lambda step: [
            {"carry": carry, "tier": "grid"} for carry in CLASSES if self.tiers["grid"]])
        monkeypatch.setattr(carry_search, "with_rolls", lambda poses: list(poses))
        monkeypatch.setattr(api, "_arm_joint_names", lambda cell: (["l"] * 6, ["r"] * 6))
        monkeypatch.setattr(api, "_state_with_conf12", lambda state, conf, names: conf)
        monkeypatch.setattr(api, "plan_constrained_dual_arm", self.search)
        self.planner = SimpleNamespace(client=SimpleNamespace(robot_cell=None),
                                       set_robot_cell_state=lambda state: None)

    @contextmanager
    def floor(self, planner, state):
        yield state

    def goal_postures(self, tools, pose, turns, counters):
        counters["endpoint_pairs"] = self.branch_pairs
        return [{"conf": list(goal)} for goal in self.goals]

    def start_postures(self, tools, world_from_robot, poses, counters):
        tier, classes = poses[0]["tier"], {pose["carry"] for pose in poses}
        self.solved.append(tier if len(classes) == 3 else (tier, *sorted(classes)))
        return [posture for posture in self.tiers[tier] if posture["carry"] in classes]

    def label_of(self, conf) -> str:
        return next(s["label"] for tier in self.tiers.values() for s in tier if s["conf"] is conf)

    def search(self, planner, start_conf, *, goal_conf, accept_found, max_time, **options):
        """A search of ``max_time`` seconds from a loading posture: a path, when the posture connects by then."""
        label = self.label_of(start_conf)
        self.searched.append((label, max_time))
        assert options["goal_turns_free"] and not options["floor"] and not options["strict_contacts"]
        if max_time < self.connects.get(label, np.inf):
            self.now += max_time
            return None, {"failure_reason": "max_time"}
        self.now += 1.0
        # Each loading posture's path ends on joints of its own (other whole turns, say).
        goal_conf = np.asarray(goal_conf) + 0.001 * sum(map(ord, label))
        why_not = accept_found([start_conf, goal_conf])
        if why_not:
            return None, {"failure_reason": "path_refused", "refused": why_not}
        self.now += 5.0  # the steps after the search
        if label in self.post_fails:
            return None, {"failure_reason": "dense_check_collision"}
        return [start_conf, goal_conf], {"profile": {"outcome": "connected"}}

    def goal_accept(self, conf) -> str:
        label = self.searched[-1][0]
        self.asked.append(("goal", label))
        self.now += 2.0
        return "insert: no path" if label in self.refuse_goal else ""

    def __call__(self, conf) -> str:
        """The drive in (``start_accept``)."""
        label = self.label_of(conf)
        self.asked.append(("start", label))
        self.now += 4.0
        return "no drive path from the station" if label in self.refuse_start else ""

    def summary(self, conf) -> dict:
        return {"direct": False, "length_m": self.drive_length.get(self.label_of(conf), 1.0)}

    def plan(self, **options):
        options = {"max_time": 1000.0, "pair_times": (3.0, 10.0), "log": lambda line: None, "class_order": None,
                   **options}
        return carry_search.plan_carry(
            self.planner, "state", active_bar_id="bar", goal_ee_frames={}, home_conf=np.zeros(12),
            loading_poses=[{"carry": carry, "tier": "listed"} for carry in CLASSES + ("horizontal",)],
            goal_accept=self.goal_accept, start_accept=self, **options)


def test_the_drive_in_is_asked_first_and_the_first_pair_whose_path_ends_are_taken_is_the_carry(monkeypatch):
    carry = Carry(monkeypatch)
    carry.connects = {"b": 3.0}
    confs, info = carry.plan()
    assert confs is not None and carry.searched == [("a", 3.0), ("b", 3.0)]
    # Both loading poses were asked about before any search; then only the end of the found path.
    assert carry.asked == [("start", "a"), ("start", "b"), ("goal", "b")]
    record = info["carry_search"]
    assert record["searches"] == 2 and record["routes_found"] == 1
    assert record["start"]["label"] == "b" and record["start"]["carry"] == "horizontal"
    assert np.allclose(info["derived_start_conf"], carry.tiers["listed"][1]["conf"])
    assert info["planner"] == "birrt_carry"
    assert info["strict_contacts"] == {"allowances_removed": 1}
    # The time of each part: two drive-in checks, a failed search of 3 s and one of 1 s, the end's check, the rest.
    assert record["timings"] == pytest.approx({"enumerate_s": 0.0, "drive_in_s": 8.0, "drive_first_s": 8.0,
                                               "search_s": 4.0, "follow_on_s": 2.0, "post_process_s": 5.0,
                                               "total_s": 19.0})
    tried = record["classes"]["horizontal/vertical/back"]
    assert tried["outcome"] == "carry" and tried["drive_passed"] == 2 and tried["pairs"] == 2
    assert [entry["passed"] for entry in tried["drive_in"]] == [True, True]


def test_every_pair_gets_a_short_search_before_any_gets_a_long_one(monkeypatch):
    carry = Carry(monkeypatch)
    carry.connects = {"a": 10.0}
    confs, info = carry.plan()
    assert confs is not None and carry.searched == [("a", 3.0), ("b", 3.0), ("a", 10.0)]
    assert info["carry_search"]["start"]["search_limit_s"] == 10.0


def test_the_grid_is_solved_only_once_the_listed_poses_had_their_first_round(monkeypatch):
    tiers = {"listed": [start("a")], "grid": [start("g", conf=POSTURE + 0.01)]}
    carry = Carry(monkeypatch, tiers)
    carry.connects = {"a": 3.0}
    assert carry.plan()[0] is not None and carry.solved == ["listed"]
    carry = Carry(monkeypatch, tiers)
    carry.connects = {"a": 10.0, "g": 10.0}
    confs, info = carry.plan()
    assert carry.solved == ["listed", "grid"] and carry.searched == [("a", 3.0), ("g", 3.0), ("a", 10.0)]
    assert info["carry_search"]["start"]["tier"] == "listed"


def test_the_next_class_gets_its_turn_only_when_a_class_gives_no_carry(monkeypatch):
    def tiers():
        return {"listed": [start("h"), start("v", pose=1, carry="vertical")],
                "grid": [start("gv", conf=POSTURE + 0.01, carry="vertical"), start("gb", carry="back")]}

    # The bar upright connects in the second round: the classes after it are never searched.
    carry = Carry(monkeypatch, tiers())
    carry.connects = {"h": 3.0, "gb": 3.0, "v": 10.0}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert carry.searched == [("v", 3.0), ("gv", 3.0), ("v", 10.0)]
    assert info["carry_search"]["picked_because"] == "vertical is the most wanted class"
    # The drive in was asked about every class before the first search: the back's grid too, its only poses.
    assert carry.asked[:3] == [("start", "v"), ("start", "gb"), ("start", "h")]
    assert carry.solved[:4] == [("listed", "vertical"), ("listed", "back"), ("grid", "back"),
                                ("listed", "horizontal")]
    # No path with the bar upright: the bar over the back is next; the bar across the front never.
    carry = Carry(monkeypatch, tiers())
    carry.connects = {"h": 3.0, "gb": 3.0}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert carry.searched == [("v", 3.0), ("gv", 3.0), ("v", 10.0), ("gv", 10.0), ("gb", 3.0)]
    record = info["carry_search"]
    assert record["start"]["carry"] == "back" and record["start"]["tier"] == "grid"
    assert record["picked_because"] == ("back is the next class after vertical: no search connected: 4 search(es) "
                                        "in 30 s, every pair had all its rounds")
    assert [tried["outcome"] for tried in record["classes"].values()] == ["no_route", "carry", None]
    # A class left out of the order is not used at all.
    carry = Carry(monkeypatch, tiers())
    carry.connects = {"h": 3.0}
    assert carry.plan(class_order=("vertical", "back"))[0] is None and ("h", 3.0) not in carry.searched


def test_a_class_the_drive_in_refuses_is_not_searched(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("b", pose=1, carry="back")]})
    carry.connects, carry.refuse_start = {"v": 3.0, "b": 3.0}, {"v"}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert confs is not None and carry.searched == [("b", 3.0)]
    vertical = info["carry_search"]["classes"]["vertical"]
    assert vertical["outcome"] == "no_drive_in" and vertical["searches"] == 0
    assert vertical["drive_in"][0]["reason"] == "no drive path from the station"
    assert "vertical: the drive in refused all 1 loading pose(s) asked about" in info["carry_search"]["picked_because"]


def test_the_poses_the_drive_in_takes_are_searched_easiest_drive_first(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("near"), start("far", pose=1, conf=POSTURE - 0.2)]})
    carry.drive_length = {"near": 5.0, "far": 2.0}
    carry.plan()
    assert carry.asked[:2] == [("start", "near"), ("start", "far")]  # asked nearest the goal posture first
    assert carry.searched[:2] == [("far", 3.0), ("near", 3.0)]


def test_the_drive_in_is_asked_about_a_classs_nearest_few_poses_only(monkeypatch):
    many = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.01 * n, carry="vertical") for n in range(6)]
    carry = Carry(monkeypatch, {"listed": many})
    carry.plan(class_order=("vertical",))
    asked = [f"v{n}" for n in range(carry_search.DRIVE_CHECKS)]
    assert carry.asked == [("start", label) for label in asked]
    assert [label for label, limit in carry.searched if limit == 3.0] == asked


def test_another_arm_posture_of_a_taken_pose_that_cannot_drive_in_takes_the_pose_out(monkeypatch):
    # Two arm postures of loading pose 0: the nearest was asked about and taken, the other's path is found.
    nearest, twin = start("a", pose=0, conf=POSTURE + 0.05), start("a2", pose=0, conf=POSTURE + 0.02)
    carry = Carry(monkeypatch, {"listed": [nearest, twin, start("b", pose=1)]})
    carry.connects, carry.refuse_start = {"a2": 3.0, "b": 10.0}, {"a2"}
    confs, info = carry.plan()
    assert confs is not None
    assert carry.searched == [("a", 3.0), ("a2", 3.0), ("b", 3.0), ("b", 10.0)]
    rejected = info["carry_search"]["starts_rejected"]
    assert [entry["label"] for entry in rejected] == ["a2"] and "no drive path" in rejected[0]["reason"]


def test_a_refused_end_posture_drops_its_pair_and_the_search_goes_on(monkeypatch):
    carry = Carry(monkeypatch)
    carry.connects, carry.refuse_goal = {"a": 3.0, "b": 3.0}, {"a"}
    confs, info = carry.plan()
    assert confs is not None and carry.searched == [("a", 3.0), ("b", 3.0)]
    assert carry.asked[2:] == [("goal", "a"), ("goal", "b")]
    assert info["carry_search"]["goals_rejected"][0]["reason"] == "insert: no path"


def test_a_class_stops_searching_when_its_share_of_the_time_is_up(monkeypatch):
    carry = Carry(monkeypatch)
    confs, info = carry.plan(max_time=5.0)
    # 3 s for the first pair, the 2 s left for the second, none for the second round.
    assert confs is None and carry.searched == [("a", 3.0), ("b", 2.0)]
    assert info["failure_reason"] == "carry_no_route" and "its time ran out" in info["carry_search"]["why"]
    # Two classes share the time evenly, and a class's unused time goes to the next.
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("b", pose=1, carry="back")]})
    carry.plan(max_time=20.0, class_order=("vertical", "back"), pair_times=(3.0, 30.0))
    assert carry.searched == [("v", 3.0), ("v", 7.0), ("b", 3.0), ("b", 7.0)]


@pytest.mark.parametrize("setup, reason, words", [
    (dict(goals=[]), "carry_goal_unholdable", "all 4 posture(s) at the goal pose collide"),
    (dict(goals=[], branch_pairs=0), "carry_goal_unholdable", "out of an arm's reach"),
    (dict(tiers={"listed": []}), "carry_no_loading_posture", "none of its 4 loading pose(s) can be held"),
    (dict(goals=[POSTURE * np.array([1, 1, -1] + [1] * 9)]), "carry_no_start_on_goal_solutions",
     "2 loading posture(s), none on the IK solutions of a goal posture"),
    (dict(refuse_start={"a", "b"}), "carry_starts_refused",
     "the drive in refused all 2 loading pose(s) asked about (no drive path from the station)"),
    (dict(), "carry_no_route", "no search connected: 4 search(es) in 26 s, every pair had all its rounds"),
    (dict(connects={"a": 3.0, "b": 3.0}, refuse_goal={"a", "b"}), "carry_goals_refused",
     "2 path(s) found, none kept: 2 end posture(s) refused by the follow-on check (insert: no path)"),
    (dict(connects={"a": 3.0, "b": 3.0}, post_fails={"a", "b"}), "carry_post_failed",
     "2 path(s) failed after the search (dense_check_collision)"),
    (dict(connects={"a": 3.0, "b": 3.0}, post_fails={"a"}, refuse_goal={"b"}), "carry_ends_refused",
     "1 end posture(s) refused by the follow-on check (insert: no path); 1 path(s) failed after the search"),
])
def test_without_a_carry_the_result_says_why(monkeypatch, setup, reason, words):
    carry = Carry(monkeypatch, setup.pop("tiers", None))
    for name, value in setup.items():
        setattr(carry, name, value)
    confs, info = carry.plan()
    assert confs is None and info["failure_reason"] == reason
    assert words in info["carry_search"]["why"]


def test_the_failure_is_how_far_the_best_class_got(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("b", pose=1, carry="back")]})
    carry.refuse_start = {"v"}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert confs is None and info["failure_reason"] == "carry_no_route"
    why = info["carry_search"]["why"]
    assert why.startswith("vertical: the drive in refused all 1 loading pose(s) asked about")
    assert "; back: no search connected: 2 search(es)" in why
    assert why.endswith("horizontal: none of its 2 loading pose(s) can be held free of collision")


# -----------------------------------------------------------------------------
# * The search's own options the carry plan uses
# -----------------------------------------------------------------------------


def test_the_latest_stage_that_is_free_between_its_rows_is_kept():
    stages = [("search", "poses 0", [np.zeros(2), np.ones(2)]), ("smoothed", "poses 1", [np.zeros(2), -np.ones(2)])]
    hits_below_zero = lambda dense: [bool(conf[0] < -0.5) for conf in dense]  # noqa: E731
    kept, report = api._latest_dense_free(stages, hits_below_zero, 1.0, lambda conf: [("bar", "post")])
    assert kept[0] == "poses 0" and report["ok"] and report["used"] == "search"
    assert [failed["path"] for failed in report["failed"]] == ["smoothed"]
    assert report["failed"][0]["pairs"] == [("bar", "post")]
    kept, report = api._latest_dense_free(stages, lambda dense: [True] * len(dense), 1.0, lambda conf: [])
    assert kept is None and not report["ok"] and len(report["failed"]) == 2
