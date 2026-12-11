"""Checks for ``carry_search``: the BiRRT's own choice of a loading posture and a goal posture.

No robot and no cell: the postures, the search and the two checks of a path's ends are stand-ins (``Carry``); only
the pairing uses the real IK labels. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_carry_search.py -q
"""
from __future__ import annotations

import copy
import inspect
import os
import time
from contextlib import contextmanager
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest

from husky_assembly_tamp.motion_planner import api, carry_search, ik_labels
from husky_assembly_tamp.motion_planner.holding_prm import sampling
from husky_assembly_tamp.motion_planner.holding_prm.holding import arm_limits

TURN = 2.0 * np.pi
# A posture well away from every singularity (a loading posture of bar B39), and the index of the left elbow.
POSTURE = np.array([0.405, -1.135, 1.138, -2.316, 1.292, 1.270, 1.869, 0.007, 1.292, -0.013, 0.820, -2.729])
LEFT_ELBOW, LEFT_WRIST_3 = 2, 5
CLASSES = ("horizontal", "vertical", "back")


MADE = count()
# The real search's signature: the stand-in search refuses a keyword the real one does not take.
SEARCH_SIGNATURE = inspect.signature(api.plan_constrained_dual_arm)


def start(label: str, pose: int = 0, conf=None, carry: str = "horizontal") -> dict:
    """A loading posture as ``start_postures`` gives it; without joints, each a little further from ``POSTURE``."""
    return {"conf": np.array(POSTURE - 1e-3 * next(MADE) if conf is None else conf, dtype=float), "pose": pose,
            "carry": carry,
            "label": label, "source": "file", "midpoint": [0.0, 0.0, 1.0], "roll_deg": 0.0}


# -----------------------------------------------------------------------------
# * Candidates and pairs
# -----------------------------------------------------------------------------


def test_pairs_are_those_the_ik_labels_of_the_two_postures_do_not_clearly_tell_apart():
    rng = np.random.default_rng(0)
    starts = [start(str(index), conf=POSTURE + rng.uniform(-1.5, 1.5, 12)) for index in range(6)]
    goals = [POSTURE + rng.uniform(-1.5, 1.5, 12) for _ in range(6)]
    limits = arm_limits()
    wanted = {(s["label"], index) for s in starts for index, goal in enumerate(goals)
              if not ik_labels.clear_differences(s["conf"], carry_search.rebranch12(goal, s["conf"], limits))}
    pairs = carry_search.pair_up(starts, goals, limits)
    got = {(pair["start"]["label"], next(index for index, goal in enumerate(goals) if np.allclose(
        carry_search.rebranch12(goal, pair["start"]["conf"], limits), pair["goal"]))) for pair in pairs}
    assert got == wanted and 0 < len(wanted) < 36


def test_pairs_are_the_ends_on_the_same_ik_solutions_nearest_first():
    assert not ik_labels.near_singularity(POSTURE)
    near, far, other = POSTURE + 0.1, POSTURE + 0.3, POSTURE.copy()
    other[LEFT_ELBOW] = -other[LEFT_ELBOW]  # the left elbow the other way: another IK solution
    pairs = carry_search.pair_up([start("a")], [far, other, near], arm_limits())
    assert [pair["start"]["label"] for pair in pairs] == ["a", "a"]
    assert np.allclose(pairs[0]["goal"], near) and np.allclose(pairs[1]["goal"], far)
    assert pairs[0]["joint_distance"] == pytest.approx(np.linalg.norm(near - POSTURE))
    assert pairs[0]["joint_distance"] < pairs[1]["joint_distance"]


def test_the_listing_checks_only_the_postures_the_pairing_would_pair_with_a_goal():
    rng = np.random.default_rng(1)
    limits, home = arm_limits(), np.zeros(12)
    goals = [POSTURE + rng.uniform(-1.5, 1.5, 12) for _ in range(4)]
    wanted = carry_search.on_a_goals_solutions(goals, home, limits)
    taken = 0
    for index in range(200):
        # Half of them near a goal posture, some joints whole turns away; the others anywhere.
        raw = (goals[index % 4] + rng.uniform(-0.3, 0.3, 12) + TURN * rng.integers(-1, 2, 12) if index % 2
               else POSTURE + rng.uniform(-3.0, 3.0, 12))
        listed = api._on_roomiest_turns(carry_search.rebranch12(raw, home, limits))  # as start_postures lists it
        paired = bool(carry_search.pair_up([start("a", conf=listed)], goals, limits))
        assert wanted(raw) == paired
        taken += paired
    assert 30 < taken < 190


def test_a_pairs_goal_sits_on_the_whole_turns_nearest_its_start():
    goal = POSTURE + 0.1
    goal[LEFT_WRIST_3] -= TURN  # the same posture, the wrist a whole turn back (inside its limits)
    pairs = carry_search.pair_up([start("a")], [goal], arm_limits())
    assert len(pairs) == 1 and np.allclose(pairs[0]["goal"], POSTURE + 0.1)


def test_start_postures_are_every_posture_of_every_loading_pose_with_its_pose_noted(monkeypatch):
    asked = []
    monkeypatch.setattr(carry_search, "carry_bar_pose", lambda model, carry, midpoint, roll: np.eye(4) * roll)
    monkeypatch.setattr(carry_search, "expand_bar_pose", lambda tools, pose, turns, counters, allow_rescue, wanted: (
        asked.append((pose, turns, wanted)) or [{"conf": [float(len(asked))] * 12}] * len(asked)))
    tools = SimpleNamespace(model=SimpleNamespace(home_conf12=np.full(12, 0.25)))
    poses = [{"carry": "horizontal", "midpoint": [0.4, 0.0, 1.2], "roll_deg": 90.0, "label": "h", "source": "file"},
             {"carry": "back", "midpoint": [0.0, 0.0, 1.1], "roll_deg": -90.0, "label": "b", "source": "file"}]
    found = carry_search.start_postures(tools, 2.0 * np.eye(4), poses, {}, wanted="the filter")
    # One posture at the first pose, two at the second.
    assert [(posture["pose"], posture["label"], posture["carry"]) for posture in found] == [
        (0, "h", "horizontal"), (1, "b", "back"), (1, "b", "back")]
    assert all(turns == [("home", [0.25] * 12)] and wanted == "the filter" for _pose, turns, wanted in asked)
    # The loading pose is given in the robot's frame: the bar pose asked for is the robot's pose times it.
    assert np.allclose(asked[0][0], 2.0 * np.eye(4) * np.radians(90.0))
    assert found[1]["midpoint"] == [0.0, 0.0, 1.1] and found[1]["roll_deg"] == -90.0


def test_room_is_measured_to_what_is_not_on_the_robot_but_the_floor_and_the_ground(monkeypatch):
    built = {}

    class Check:
        """``SearchCheck`` with set distances: what its pairs within ``margin`` would be."""

        def __init__(self, mirror, names, margin=0.0, self_margin=None, pair_margins=None):
            built.update(margin=margin, self_margin=self_margin)

        def distances(self, values):
            return {("robot/left_ur_arm_forearm_link", "bar"): 0.001, ("bar", "floor"): 0.0,
                    ("robot/right_ur_arm_wrist_1_link", "ground/sheet"): 0.002, ("bar", "joints/J1"): 0.06,
                    ("robot/left_ur_arm_wrist_2_link", "belle_tool"): 0.03}

    def body(link=None):
        return SimpleNamespace(attached_to_link=link, attached_to_tool=None, is_hidden=False)

    monkeypatch.setattr(sampling, "SearchCheck", Check)
    state = SimpleNamespace(rigid_body_states={"bar": body("left_tool"), "floor": body(), "ground/sheet": body(),
                                               "joints/J1": body()},
                            tool_states={"AT3L": SimpleNamespace(attached_to_group="left"),
                                         "belle_tool": SimpleNamespace(attached_to_group=None)})
    planner = SimpleNamespace(client=SimpleNamespace(robot_cell=None), set_robot_cell_state=lambda state: None,
                              set_robot_cell=lambda *args: None)
    room = sampling.room_fn(planner, state, ["j"] * 12, 0.1, lambda name: name == "floor" or name.startswith("ground/"))
    # The bar against the robot's own arm, the floor and the ground are not room; another robot's tool is.
    assert room(np.zeros(12)) == (0.03, ("robot/left_ur_arm_wrist_2_link", "belle_tool"))
    assert built == {"margin": 0.1, "self_margin": 0.0}


def test_listed_poses_are_offered_at_every_roll_about_the_bar():
    listed = {"carry": "vertical", "midpoint": [0.8, 0.0, 0.6], "roll_deg": 60.0, "label": "v", "source": "file"}
    offered = carry_search.with_rolls([listed])
    assert offered[0] == listed and len(offered) == 12
    assert sorted(pose["roll_deg"] for pose in offered) == list(np.arange(-180.0, 180.0, 30.0))
    assert all(pose["source"] == "roll" and pose["midpoint"] == listed["midpoint"] for pose in offered[1:])
    assert all(pose["label"] == f"v@{pose['roll_deg']:.0f}" for pose in offered[1:])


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


def test_a_refusal_for_lack_of_time_is_kept_apart_and_can_be_asked_again_with_more_time():
    class Drive:
        time_limit, refused, again = 8.0, [], []

        def __call__(self, conf):
            reason = "no path found in 4 s" if conf[0] < 0.0 else "in collision at the goal" if conf[0] > 5.0 else ""
            if reason:
                self.refused.append({"reason": reason, "timed_out": conf[0] < 0.0})
            return reason

        def ask_again(self, conf, time_limit):
            self.again.append(time_limit)
            return ""

    drive = Drive()
    verdicts = carry_search.Verdicts(drive)
    late, proven = -np.ones(12), 9.0 * np.ones(12)
    assert verdicts(late) and verdicts(proven)
    assert verdicts.timed_out(late) and not verdicts.timed_out(proven)
    assert [entry["timed_out"] for entry in verdicts.refused] == [True, False]
    # Only the one refused for lack of time is asked again, with three times the time; its new answer is kept.
    assert verdicts.again(proven, 3.0) == "in collision at the goal" and drive.again == []
    assert verdicts.again(late, 3.0) == "" and drive.again == [24.0]
    assert verdicts(late) == "" and not verdicts.timed_out(late)


def test_a_posture_a_forked_child_took_is_asked_here_and_an_answer_here_stays():
    asked = []
    parent = carry_search.Verdicts(lambda conf: asked.append(float(conf[0])) or ("too low" if conf[0] < 0.0 else ""))
    took, also_took, refused, refused_here = 0.3 * np.ones(12), 0.6 * np.ones(12), -2.0 * np.ones(12), -np.ones(12)
    before = parent.learned()
    # A forked child whose own drive in takes what the parent's refuses; the parent asks about one posture meanwhile.
    child = copy.deepcopy(parent)
    child.accept = lambda conf: "" if conf[0] > -1.5 else "the child's: too low"
    assert [child(took), child(also_took), child(refused), child(refused_here)] == ["", "", "the child's: too low", ""]
    assert parent(refused_here) == "too low" and asked == [-1.0]
    parent.take_over(before, child.learned())
    # The child's refusal is kept; its acceptances are asked here, as their drive paths stayed in the child; the
    # parent's own refusal stays.
    assert parent(refused) == "the child's: too low" and asked == [-1.0]
    assert parent(took) == "" and asked == [-1.0, 0.3]
    assert parent.tell(also_took) == "" and asked == [-1.0, 0.3, 0.6]
    assert parent.tell(refused_here) == "too low" and parent.tell(took) == "" and asked == [-1.0, 0.3, 0.6]
    # A carry another child found from a posture this child refused is asked here.
    assert parent.tell(refused) == "too low" and asked == [-1.0, 0.3, 0.6, -2.0]


# -----------------------------------------------------------------------------
# * The plan: the classes in order, the drive in first, searches in rounds, the reasons
# -----------------------------------------------------------------------------


class Carry:
    """``plan_carry`` with stand-ins for the scene, the postures and the search; what was searched and asked is kept.

    Attributes:
        tiers: "listed" and "grid" -> that tier's loading postures (``start``), of any class.
        goals: the goal pose's free postures; ``branch_pairs`` how many there were before the collision check.
        connects: label of a loading posture -> the time limit from which its search finds a path.
        refuse_start: labels whose loading posture is refused; refuse_goal: indices of the goal postures refused,
            as a path's end and when asked about before a search.
        stuck: indices of the goal postures no search connects to: each search grows its goal tree by
            ``POCKET_WALKS`` local walks and leaves it in its pocket; of those in ``cut`` the time limit cuts the
            growth. ``trees``: per search, the goal tree it was handed.
        drive_length: label -> the length of its drive in (``start_accept``'s ``summary``); room: label -> its
            room at the goal (``room_fn``), ``ROOM_ENOUGH_M`` when not given.
        searched: per search, (label, time limit); ``asked``: per question, ("goal" or "start", label), or
            ("goal posture", index) for one asked about before a search.
        seeds_file: when set, each search adds a line "label seed searches" to this file, the last how many
            searches made the goal tree it was handed (0 for none).
        near: label of a loading posture, or index of a goal posture -> its pairs closer than their margins, with
            how close (``plan(margins=True)``); ``margins``: per search, the margins it was handed.
    """

    def __init__(self, monkeypatch, tiers=None):
        self.tiers = {"grid": [], **(tiers if tiers is not None else {"listed": [start("a"), start("b", pose=1)]})}
        self.goals, self.branch_pairs = [POSTURE + 0.1], 4
        self.connects, self.refuse_start, self.refuse_goal, self.post_fails = {}, set(), set(), set()
        self.drive_length, self.stuck, self.cut, self.trees = {}, set(), set(), []
        # Labels the drive in refuses for lack of time, and those of them it takes when asked again.
        self.late, self.late_passes, self.refused, self.time_limit = set(), set(), [], 8.0
        self.searched, self.asked, self.solved, self.ends_asked = [], [], [], []
        self.seeds_file = None
        self.room = {}  # label -> its room at the goal, metres; ``ROOM_ENOUGH_M`` when not given
        self.near, self.margins = {}, []
        # Per search, the goal posture it went to; only_goal: the one goal posture searches connect to (None: any).
        self.goals_searched, self.only_goal = [], None
        # Index of a goal posture -> the room the follow-on check found for its insert and retreat (``room_at``),
        # metres; None: a check that tells no room.
        self.goal_rooms = None
        self.now = 0.0
        monkeypatch.setattr(carry_search, "_PlacedWorld", self.world)
        monkeypatch.setattr(carry_search, "least_distances", lambda rules, path, step: {
            "self": {"mm": 12.0, "pair": ["robot/a", "robot/b"], "row": len(path) - 1}})
        monkeypatch.setattr(carry_search, "perf_counter", lambda: self.now)
        monkeypatch.setattr(carry_search, "strict_carry_state", lambda state: (state, [("bar", "mate")]))
        monkeypatch.setattr(carry_search, "floor_added", self.floor)
        monkeypatch.setattr(carry_search, "holding_model", lambda *args: (
            SimpleNamespace(limits=arm_limits(), home_conf12=np.zeros(12)), np.eye(4)))
        monkeypatch.setattr(carry_search, "fast_collision_fn", lambda *args: None)
        monkeypatch.setattr(carry_search, "room_fn", lambda *args: lambda conf: (
            self.room.get(self.label_of(conf), carry_search.ROOM_ENOUGH_M), ("bar", "joints/J1")))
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

    def world(self, planner, state):
        """The placed world the margins measure in: a robot with a tool on its left arm and a held bar."""
        def near(conf):
            off = [np.abs((np.asarray(conf) - goal + np.pi) % TURN - np.pi).max() for goal in self.goals]
            key = int(np.argmin(off)) if min(off) < 1e-9 else self.label_of(conf)
            return {tuple(sorted(pair)): distance for pair, distance in self.near.get(key, {}).items()}

        return SimpleNamespace(
            robot_id="robot", cell=SimpleNamespace(
                robot_model=SimpleNamespace(links=[SimpleNamespace(name=f"left_ur_arm_wrist_{n}_link")
                                                   for n in (1, 3)]),
                get_end_effector_link_name=lambda group: "left_ur_arm_tool0"),
            state=SimpleNamespace(
                tool_states={"tool": SimpleNamespace(is_hidden=False, attached_to_group="left")},
                rigid_body_states={name: SimpleNamespace(is_hidden=False, attached_to_link=link)
                                   for name, link in (("bar", "left_ur_arm_tool0"), ("built", None))}),
            search_check=lambda names, margin=0.0, self_margin=None, pair_margins=None: SimpleNamespace(
                distances=near))

    def goal_postures(self, tools, pose, turns, counters):
        counters["endpoint_pairs"] = self.branch_pairs
        return [{"conf": list(goal)} for goal in self.goals]

    def start_postures(self, tools, world_from_robot, poses, counters, wanted=None):
        tier, classes = poses[0]["tier"], {pose["carry"] for pose in poses}
        postures = [posture for posture in self.tiers[tier] if posture["carry"] in classes]
        if wanted is None:  # a tier with no posture on a goal posture's IK solutions, listed in full for the reason
            return postures
        self.solved.append(tier if len(classes) == 3 else (tier, *sorted(classes)))
        return [posture for posture in postures if carry_search.pair_up([posture], self.goals, arm_limits())]

    def label_of(self, conf) -> str:
        return next(s["label"] for tier in self.tiers.values() for s in tier if np.array_equal(s["conf"], conf))

    def search(self, planner, start_conf, *, goal_conf, accept_found, max_time, **options):
        """A search of ``max_time`` seconds from a loading posture: a path, when the posture connects by then."""
        SEARCH_SIGNATURE.bind(planner, start_conf, goal_conf=goal_conf, accept_found=accept_found, max_time=max_time,
                              **options)
        label = self.label_of(start_conf)
        self.searched.append((label, max_time))
        if self.seeds_file is not None:  # a file, so the searches in forked children are kept too
            with open(self.seeds_file, "a") as out:
                out.write(f"{label} {options['random_seed']} {(options['goal_tree'] or {}).get('searches', 0)}\n")
        assert options["goal_turns_free"] and not options["floor"] and not options["strict_contacts"]
        # The smoothing is ended by its rows, not by the clock: the same on any machine.
        assert options["smooth_max_time"] is None and options["smooth_max_rows"] == carry_search.SMOOTH_ROWS
        posture = int(np.argmin([np.abs((np.asarray(goal_conf) - goal + np.pi) % TURN - np.pi).max()
                                 for goal in self.goals]))
        self.trees.append(options["goal_tree"])
        self.margins.append(options.get("search_margins"))
        self.goals_searched.append(posture)
        if self.only_goal not in (None, posture):
            self.now += max_time
            return None, {"failure_reason": "max_time", "profile": {"tree_b": {}, "local_growth": None}}
        if posture in self.stuck:
            self.now += max_time
            searches = 1 + (options["goal_tree"] or {"searches": 0})["searches"]
            # The first search gets the tree 10 cm far, the later ones a millimetre farther each.
            complete = posture not in self.cut
            return None, {"failure_reason": "max_time", "profile": {
                "tree_b": {"searches": 99}, "local_tree": {"searches": searches} if complete else None,
                "extend_stop_reasons": {"collision": 5, "seam_whole_turns": 2},
                "local_growth": {"walks": carry_search.POCKET_WALKS, "nodes": 9, "reach_m": 0.1 + 1e-3 * searches,
                                 "out": False, "complete": complete}}}
        if max_time < self.connects.get(label, np.inf):
            self.now += max_time
            return None, {"failure_reason": "max_time", "profile": {"tree_b": {}, "local_growth": None}}
        self.now += 1.0
        # Each loading posture's path ends on joints of its own (other whole turns, say).
        goal_conf = np.asarray(goal_conf) + 1e-5 * sum(map(ord, label))
        why_not = accept_found([start_conf, goal_conf])
        if why_not:
            return None, {"failure_reason": "path_refused", "refused": why_not}
        self.now += 5.0  # the steps after the search
        if label in self.post_fails:
            return None, {"failure_reason": "dense_check_collision"}
        return [start_conf, goal_conf], {"profile": {"outcome": "connected"}}

    def goal_accept(self, conf) -> str:
        # A goal posture itself, on any whole turns, is asked about before a search; a path ends a little off it.
        off = [np.abs((np.asarray(conf) - goal + np.pi) % TURN - np.pi).max() for goal in self.goals]
        posture = int(np.argmin(off))
        if off[posture] < 1e-9:
            self.asked.append(("goal posture", posture))
        else:
            self.asked.append(("goal", self.searched[-1][0]))
            self.ends_asked.append(conf)
        self.now += 2.0
        return "insert: no path" if posture in self.refuse_goal else ""

    def follow_on(self):
        """``goal_accept``, with ``room_at`` when ``goal_rooms`` is set."""
        if self.goal_rooms is None:
            return self.goal_accept

        def check(conf) -> str:
            return self.goal_accept(conf)

        check.room_at = lambda conf: self.goal_rooms.get(int(np.argmin(
            [np.abs((np.asarray(conf) - goal + np.pi) % TURN - np.pi).max() for goal in self.goals])))
        return check

    def __call__(self, conf) -> str:
        """The drive in (``start_accept``)."""
        label = self.label_of(conf)
        self.asked.append(("start", label))
        self.now += 4.0
        if label in self.late:
            self.refused.append({"reason": "no path found in 4 s", "timed_out": True})
            return "no path found in 4 s"
        return "no drive path from the station" if label in self.refuse_start else ""

    def ask_again(self, conf, time_limit) -> str:
        label = self.label_of(conf)
        self.asked.append(("again", label, time_limit))
        self.now += time_limit
        if label in self.late_passes:
            return ""
        self.refused.append({"reason": "no path found in 12 s", "timed_out": True})
        return "no path found in 12 s"

    def summary(self, conf) -> dict:
        return {"direct": False, "length_m": self.drive_length.get(self.label_of(conf), 1.0)}

    def plan(self, **options):
        options = {"max_time": 1000.0, "pair_times": (3.0, 10.0), "log": lambda line: None, "class_order": None,
                   **options}
        return carry_search.plan_carry(
            self.planner, "state", active_bar_id="bar", goal_ee_frames={}, home_conf=np.zeros(12),
            loading_poses=[{"carry": carry, "tier": "listed"} for carry in CLASSES + ("horizontal",)],
            goal_accept=self.follow_on(), start_accept=self, **options)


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
    # Where the carry's path comes closest to a joint limit: the right wrist 3 at the loading end, its goal end 0.1 rad
    # farther from the limit.
    least = info["path_least_room"]
    assert (least["row"], least["joint"]) == (0, "r") and not least["near"]
    assert least["value_deg"] == pytest.approx(np.degrees(confs[0][-1]))
    assert info["strict_contacts"] == {"allowances_removed": 1}
    # The time of each part: two drive-in checks, a failed search of 3 s and one of 1 s, the end's check, the rest.
    assert record["timings"] == pytest.approx({"enumerate_s": 0.0, "drive_in_s": 8.0, "drive_first_s": 8.0,
                                               "search_s": 4.0, "follow_on_s": 2.0, "post_process_s": 5.0,
                                               "total_s": 19.0})
    tried = record["classes"]["horizontal/vertical/back"]
    assert tried["outcome"] == "carry" and tried["drive_passed"] == 2 and tried["pairs"] == 2
    assert [entry["passed"] for entry in tried["drive_in"]] == [True, True]
    # The follow-on check was asked about the joints the path really ends on.
    assert len(carry.ends_asked) == 1 and np.allclose(carry.ends_asked[0], confs[-1])


def test_every_pair_gets_a_short_search_before_any_gets_a_long_one(monkeypatch):
    carry = Carry(monkeypatch)
    carry.connects = {"a": 10.0}
    confs, info = carry.plan()
    assert confs is not None and carry.searched == [("a", 3.0), ("b", 3.0), ("a", 10.0)]
    assert info["carry_search"]["start"]["search_limit_s"] == 10.0


def test_the_grid_is_not_listed_when_the_first_round_gives_the_carry(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("a")], "grid": [start("g", conf=POSTURE + 0.01)]})
    carry.connects = {"a": 3.0}
    confs, info = carry.plan()
    assert confs is not None and carry.solved == ["listed"] and carry.searched == [("a", 3.0)]
    assert info["carry_search"]["start"]["tier"] == "listed"


def test_the_grid_is_listed_and_asked_about_before_a_classs_second_round(monkeypatch):
    tiers = {"listed": [start("a")], "grid": [start("g", conf=POSTURE + 0.01)]}
    carry = Carry(monkeypatch, tiers)
    carry.connects = {"a": 10.0, "g": 10.0}
    confs, info = carry.plan()
    # The grid pose, nearer the goal posture, is asked about before the second round and leads it.
    assert carry.solved == ["listed", "grid"] and carry.searched == [("a", 3.0), ("g", 10.0)]
    assert carry.asked == [("start", "a"), ("start", "g"), ("goal", "g")]
    assert info["carry_search"]["start"]["tier"] == "grid"


@pytest.mark.parametrize("connects, refuse_goal, refuse_start", [
    ({"d": 3.0}, set(), set()),  # the fourth pair's path: found in the second batch of three
    ({"b": 3.0, "c": 3.0}, {0}, set()),  # the second pair's end refused: its goal posture goes, the other is taken
    ({"a": 10.0, "e": 10.0}, set(), set()),  # nothing in the first round: the longer searches of the second
    ({"b": 3.0, "c": 3.0, "d": 3.0}, set(), {"b"}),  # a loading posture refused takes its pose's other pairs out
    ({}, set(), set()),  # no carry at all
    ({"a": 3.0, "b": 3.0, "d": 3.0}, {"post a", "post b"}, set()),  # two paths failed by the steps after the search
])
def test_pairs_searched_side_by_side_count_in_rank_order_as_if_searched_in_turn(monkeypatch, connects, refuse_goal,
                                                                                refuse_start):
    # Five loading poses; "b" and "c" are two postures of one pose.
    listed = [start("a"), start("b", pose=1), start("c", pose=1), start("d", pose=2), start("e", pose=3)]

    def plan(processes: int):
        carry = Carry(monkeypatch, {"listed": listed})
        carry.goals = [POSTURE + 0.1, POSTURE + 0.12]
        carry.connects, carry.refuse_goal = dict(connects), {item for item in refuse_goal if isinstance(item, int)}
        carry.post_fails = {label[5:] for label in refuse_goal if str(label).startswith("post ")}
        asked = carry.__call__
        # The drive in takes every pose when asked first, and refuses a posture only once its path is found.
        monkeypatch.setattr(Carry, "__call__", lambda self, conf: (
            "no drive path" if self.searched and self.label_of(conf) in refuse_start else asked(conf)))
        confs, info = carry.plan(processes=processes, max_time=40.0, random_seed=5)
        record = info["carry_search"]
        tried = record["classes"]["horizontal/vertical/back"]
        return (None if confs is None else [list(conf) for conf in confs], record.get("start"), record["searches"],
                record["routes_found"], tried["goals_rejected"], tried["starts_rejected"], tried["post_failed"],
                tried["timed_out"],
                info.get("failure_reason"), record["timings"]["search_s"])

    # Only the follow-on's time differs: a carry found in a child has its ends asked about here once more. And the
    # search time, by a search made side by side to a goal posture that a result before it refused: it is not counted.
    in_turn, side_by_side = plan(1), plan(3)
    for one, other in zip(in_turn[1:-1], side_by_side[1:-1]):
        assert one == other
    assert side_by_side[-1] == in_turn[-1] + (1.0 if refuse_goal == {0} else 0.0)
    assert (in_turn[0] is None) == (side_by_side[0] is None)
    assert in_turn[0] is None or np.allclose(in_turn[0], side_by_side[0])


def test_a_search_gets_the_same_seed_whether_pairs_are_searched_side_by_side_or_in_turn(monkeypatch, tmp_path):
    # Three postures of loading pose 1: "y" cannot drive in and is not searched, the others are.
    listed = [start("x", pose=1), start("y", pose=1), start("z", pose=1), start("w", pose=2)]

    def seeds(processes: int) -> dict:
        carry = Carry(monkeypatch, {"listed": listed})
        carry.connects, carry.refuse_start = {"y": 3.0, "w": 3.0}, {"y"}
        carry.seeds_file = tmp_path / f"seeds_{processes}"
        confs, info = carry.plan(processes=processes, random_seed=5)
        assert info["carry_search"]["start"]["label"] == "w"
        out = {}  # per label, the seeds its searches were handed, in order
        for line in carry.seeds_file.read_text().split("\n")[:-1]:
            label, seed = line.split()[:2]
            out.setdefault(label, []).append(int(seed))
        return out

    in_turn, side_by_side = seeds(1), seeds(3)
    assert sorted(in_turn) == sorted(side_by_side) == ["w", "x", "z"]
    assert all(side_by_side[label] == got for label, got in in_turn.items())
    assert len({got[0] for got in side_by_side.values()}) == 3


def test_searches_side_by_side_to_a_stuck_goal_posture_get_its_goal_tree_as_when_searched_in_turn(monkeypatch,
                                                                                                    tmp_path):
    # "a", "b" and "c" pair with both goal postures; the nearer one is stuck: its second search grows on from the
    # first's goal tree and gets it no farther, which closes it.
    listed = [start("a"), start("b", pose=1), start("c", pose=2)]

    def plan(processes: int):
        carry = Carry(monkeypatch, {"listed": listed})
        carry.goals, carry.stuck, carry.connects = [POSTURE + 0.1, POSTURE + 0.12], {0}, {"c": 3.0}
        carry.seeds_file = tmp_path / f"searches_{processes}"
        confs, info = carry.plan(processes=processes, random_seed=5)
        record = info["carry_search"]
        searches = carry.seeds_file.read_text().split("\n")[:-1]
        return ({line.split()[0] + line.split()[2] for line in searches}, len(searches), record["start"],
                record["searches"], record["timings"]["search_s"], [list(conf) for conf in confs])

    in_turn, side_by_side = plan(1), plan(3)
    assert in_turn[2:] == side_by_side[2:]
    # In turn, only "b" is handed a tree. Side by side "b" is searched next to "a" without it, and then again with
    # it, as "c" is after "b"; those searches do not count, not even their time.
    assert in_turn[0] == {"a0", "b0", "b1", "c0"} and side_by_side[0] == in_turn[0] | {"c1"}
    assert side_by_side[1] > side_by_side[3]


@pytest.mark.parametrize("refused", [False, True])
def test_a_search_made_again_leaves_nothing_of_its_first_making(monkeypatch, refused):
    # One goal posture, stuck for "a" and "b": in turn, "b" grows on from "a"'s tree, gets it no farther and closes it,
    # and "c" is never searched. Side by side, "b" and "c" are searched beside "a" and made again: "c"'s path, found
    # in a child and its end taken or refused there, adds no time and asks nothing here.
    listed = [start("a"), start("b", pose=1), start("c", pose=2)]

    def plan(processes: int):
        carry = Carry(monkeypatch, {"listed": listed})
        carry.stuck, carry.connects, carry.refuse_goal = {0}, {"c": 3.0}, {0} if refused else set()
        search = carry.search

        def c_connects(planner, start_conf, **options):
            stuck, carry.stuck = carry.stuck, set() if carry.label_of(start_conf) == "c" else carry.stuck
            try:
                return search(planner, start_conf, **options)
            finally:
                carry.stuck = stuck

        monkeypatch.setattr(api, "plan_constrained_dual_arm", c_connects)
        confs, info = carry.plan(processes=processes, random_seed=5)
        record = info["carry_search"]
        return (confs, {key: seconds for key, seconds in record["timings"].items() if key != "total_s"}, carry.asked,
                record["searches"], record["routes_found"])

    in_turn = plan(1)
    assert in_turn[0] is None and in_turn[3] == 2 and in_turn[1]["search_s"] == 6.0
    assert plan(3) == in_turn


@pytest.mark.parametrize("connects", [{"b2": 3.0, "c": 3.0}, {"b2": 3.0}])
def test_a_posture_the_drive_in_refuses_here_is_not_searched_in_another_process(monkeypatch, connects):
    # "b2", a second posture of pose 1, would get its path in a child; the drive in refuses it here, before any search.
    carry = Carry(monkeypatch, {"listed": [start("a"), start("b", pose=1), start("b2", pose=1), start("c", pose=2)]})
    carry.connects = dict(connects)
    here, asked = os.getpid(), carry.__call__
    monkeypatch.setattr(Carry, "__call__", lambda self, conf: (
        "no path found in 8 s" if os.getpid() == here and self.label_of(conf) == "b2" else asked(conf)))
    confs, info = carry.plan(processes=3, random_seed=5)
    record = info["carry_search"]
    asked = record["classes"]["horizontal/vertical/back"]["drive_in"]
    assert [entry["label"] for entry in asked if not entry["passed"]] == ["b2"] and not record["starts_rejected"]
    if "c" in connects:
        assert confs is not None and record["start"]["label"] == "c"
    else:
        assert confs is None and record["routes_found"] == 0


def test_the_drive_ins_searches_of_the_poses_asked_next_run_ahead_in_other_processes(monkeypatch):
    class Drive:
        """A drive in whose searches can run elsewhere: it takes a pose whose search came back with its label."""
        time_limit = 8.0

        def __init__(self, carry):
            self.carry, self.expected, self.taken = carry, {}, []

        def search(self, conf, time_limit=None):
            return self.carry.label_of(conf), os.getpid()

        def expect(self, conf, result):
            self.expected[self.carry.label_of(conf)] = result

        def __call__(self, conf):
            label = self.carry.label_of(conf)
            self.taken.append((label, self.expected.pop(label, lambda: None)()))
            return self.carry(conf)

    many = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.01 * n, carry="vertical") for n in range(6)]

    def plan(processes: int):
        carry = Carry(monkeypatch, {"listed": many})
        carry.refuse_start, carry.connects = {"v1", "v2"}, {"v5": 3.0}
        drive = Drive(carry)
        monkeypatch.setattr(Carry, "plan", lambda self, **options: carry_search.plan_carry(
            self.planner, "state", active_bar_id="bar", goal_ee_frames={}, home_conf=np.zeros(12),
            loading_poses=[{"carry": "vertical", "tier": "listed"}], goal_accept=self.goal_accept,
            start_accept=drive, pair_times=(3.0, 10.0), log=lambda line: None, **options))
        confs, info = carry.plan(class_order=("vertical",), max_time=1000.0, processes=processes)
        return carry, drive, confs, info["carry_search"]["classes"]["vertical"]

    carry, drive, confs, tried = plan(1)
    assert confs is not None and drive.expected == {} and all(got is None for _label, got in drive.taken)
    ahead, drive, confs_ahead, tried_ahead = plan(3)
    # The same questions in the same order with the same answers, and as many searches after them.
    assert (ahead.asked, tried_ahead["drive_in"], tried_ahead["searches"]) == (
        carry.asked, tried["drive_in"], tried["searches"])
    assert np.allclose(confs, confs_ahead)
    # Every pose but the first of each time the drive in is asked had its search run ahead, in another process;
    # the searches for the carry in between end those still running (v4's and v5's).
    assert [label for label, _got in drive.taken[:6]] == [f"v{n}" for n in range(6)]
    assert [got is None for _label, got in drive.taken[:6]] == [True, False, False, False, True, False]
    assert all(got[0] == label and got[1] != os.getpid() for label, got in drive.taken[:6] if got is not None)


@pytest.mark.parametrize("call, words, timed_out", [
    (lambda: 1 / 0, "ZeroDivisionError: division by zero (File ", False),  # an error in the child
    (lambda: (lambda: 0), "Can't pickle", False),  # a result that does not pickle
    (lambda: os._exit(3), "it ended without an answer", False),  # a child that died
    (lambda: time.sleep(60), "no answer within 0 s, ended", True),  # a child that hangs
])
def test_a_forked_copy_that_gives_no_answer_says_why_in_a_line(call, words, timed_out):
    lines = []
    child = carry_search._Child(call, 0.3, lines.append)
    began = time.monotonic()
    assert child.result() is None and child.timed_out == timed_out and child.pid == 0
    assert time.monotonic() - began < 5.0
    assert len(lines) == 1 and "\n" not in lines[0] and words in lines[0], lines
    assert carry_search._Child(lambda: [1, 2], 5.0, lines.append).result() == [1, 2] and len(lines) == 1


@pytest.mark.parametrize("hangs", [True, False])
def test_a_pair_whose_forked_search_hangs_is_dropped_and_one_that_fails_is_searched_here(monkeypatch, hangs):
    carry = Carry(monkeypatch, {"listed": [start("a"), start("b", pose=1), start("c", pose=2)]})
    carry.connects = {"c": 0.2}
    here, search = os.getpid(), carry.search

    def failing(planner, start_conf, **options):
        if os.getpid() != here and carry.label_of(start_conf) == "b":
            if hangs:
                time.sleep(60)
            raise RuntimeError("the search broke")
        return search(planner, start_conf, **options)

    monkeypatch.setattr(api, "plan_constrained_dual_arm", failing)
    monkeypatch.setattr(carry_search, "CHILD_ALLOWANCE_S", 0.3)
    lines = []
    confs, info = carry.plan(processes=3, pair_times=(0.2,), log=lines.append)
    record = info["carry_search"]
    assert confs is not None and record["start"]["label"] == "c"
    # A hung search is not counted and not searched again, but noted, also in its class's text; a failed one was
    # searched here.
    assert record["searches"] == (2 if hangs else 3)
    assert ("b", 0.2) in carry.searched or hangs
    tried = record["classes"]["horizontal/vertical/back"]
    text = carry_search.class_text({**tried, "outcome": "no_route"})
    assert tried["hung"] == int(hangs) and ("1 more gave no answer, every other pair had all its rounds" in text
                                            if hangs else text.endswith("every pair had all its rounds"))
    said = [line for line in lines if "a forked copy gave no answer" in line]
    assert len(said) == 1 and ("no answer within" if hangs else "RuntimeError: the search broke") in said[0]


def test_the_next_class_gets_its_turn_only_when_a_class_gives_no_carry(monkeypatch):
    def tiers():
        return {"listed": [start("h"), start("v", pose=1, carry="vertical")],
                "grid": [start("gv", conf=POSTURE + 0.01, carry="vertical"), start("gb", carry="back")]}

    # The bar upright connects in the second round: the classes after it are never searched.
    carry = Carry(monkeypatch, tiers())
    carry.connects = {"h": 3.0, "gb": 3.0, "v": 10.0}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert carry.searched == [("v", 3.0), ("gv", 10.0), ("v", 10.0)]
    assert info["carry_search"]["picked_because"] == "vertical is the most wanted class"
    # The drive in was asked about every class before the first search: the back's grid too, its only poses.
    assert carry.asked[:3] == [("start", "v"), ("start", "gb"), ("start", "h")]
    assert carry.solved[:4] == [("listed", "vertical"), ("listed", "back"), ("grid", "back"),
                                ("listed", "horizontal")]
    # No path with the bar upright: the bar over the back is next; the bar across the front never.
    carry = Carry(monkeypatch, tiers())
    carry.connects = {"h": 3.0, "gb": 3.0}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert carry.searched == [("v", 3.0), ("gv", 10.0), ("v", 10.0), ("gb", 3.0)]
    record = info["carry_search"]
    assert record["start"]["carry"] == "back" and record["start"]["tier"] == "grid"
    assert record["picked_because"] == ("back is the next class after vertical: no search connected: 3 search(es) "
                                        "in 27 s, every pair had all its rounds")
    assert [tried["outcome"] for tried in record["classes"].values()] == ["no_route", "carry", None]
    # A class left out of the order is not used at all.
    carry = Carry(monkeypatch, tiers())
    carry.connects = {"h": 3.0}
    assert carry.plan(class_order=("vertical", "back"))[0] is None and ("h", 3.0) not in carry.searched
    assert carry_search.failure({"goal": {"free": 1}, "classes": {}})[0] == "carry_no_class"


def test_the_wanted_class_has_longer_searches_on_its_best_pairs_before_the_next_class(monkeypatch):
    many = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.01 * n, carry="vertical") for n in range(4)]
    carry = Carry(monkeypatch, {"listed": many + [start("b", pose=9, carry="back")]})
    carry.connects = {"b": 3.0}
    carry.plan(class_order=("vertical", "back"), pair_times=(3.0, 10.0, 30.0), max_time=180.0)
    # A 90 s share: four pairs briefly, the best three for 10 s, the best one for 30 s; then the back.
    assert carry.searched == ([(f"v{n}", 3.0) for n in range(4)] + [(f"v{n}", 10.0) for n in range(3)]
                              + [("v0", 30.0), ("b", 3.0)])


def test_a_class_the_drive_in_refuses_is_not_searched(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("b", pose=1, carry="back")]})
    carry.connects, carry.refuse_start = {"v": 3.0, "b": 3.0}, {"v"}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert confs is not None and carry.searched == [("b", 3.0)]
    vertical = info["carry_search"]["classes"]["vertical"]
    assert vertical["outcome"] == "no_drive_in" and vertical["searches"] == 0
    assert vertical["drive_in"][0]["reason"] == "no drive path from the station"
    assert ("vertical: the drive in took none of the 1 loading pose(s) asked about"
            in info["carry_search"]["picked_because"])


def test_the_poses_the_drive_in_takes_are_searched_easiest_drive_first(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("near"), start("far", pose=1, conf=POSTURE - 0.2)]})
    carry.drive_length = {"near": 5.0, "far": 2.0}
    carry.plan()
    assert carry.asked[:2] == [("start", "near"), ("start", "far")]  # asked nearest the goal posture first
    assert carry.searched[:2] == [("far", 3.0), ("near", 3.0)]


def test_a_loading_posture_with_too_little_room_at_the_goal_is_refused_and_counted(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("close"), start("roomy", pose=1, conf=POSTURE - 0.2)]})
    carry.room = {"close": carry_search.ROOM_M - 0.01, "roomy": carry_search.ROOM_M}
    carry.connects = {"close": 3.0, "roomy": 3.0}
    confs, info = carry.plan()
    # Nearer the goal posture, the close one would have been asked and searched first; it is neither.
    assert confs is not None and carry.searched == [("roomy", 3.0)]
    assert ("start", "close") not in carry.asked
    record = info["carry_search"]
    assert record["classes"]["horizontal/vertical/back"]["room_refused"] == 1
    assert record["start"]["room_m"] == pytest.approx(carry_search.ROOM_M)


def test_a_class_whose_postures_all_lack_room_says_so_and_the_next_class_is_tried(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("b", pose=1, carry="back")]})
    carry.room, carry.connects = {"v": 0.0}, {"v": 3.0, "b": 3.0}
    confs, info = carry.plan(class_order=carry_search.CLASS_ORDER)
    assert confs is not None and carry.searched == [("b", 3.0)]
    vertical = info["carry_search"]["classes"]["vertical"]
    assert vertical["outcome"] == "no_room" and vertical["room_refused"] == 1
    assert "vertical: all 1 loading posture(s) on a goal posture's IK solutions have less than 5 cm room" in (
        info["carry_search"]["picked_because"])
    # With no other class, the plan's failure says it; another outcome's text adds the count.
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical")]})
    carry.room = {"v": 0.0}
    confs, info = carry.plan(class_order=("vertical",))
    assert confs is None and info["failure_reason"] == "carry_no_room_at_goal"
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("w", carry="vertical")]})
    carry.room, carry.refuse_start = {"v": 0.0}, {"w"}
    confs, info = carry.plan(class_order=("vertical",))
    assert info["failure_reason"] == "carry_starts_refused"
    assert info["carry_search"]["why"].endswith("; 1 loading posture(s) refused for less than 5 cm room at the goal")


def test_more_room_at_the_goal_is_asked_about_and_searched_first(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("near"), start("far", pose=1, conf=POSTURE - 0.2)]})
    # Nearer the goal posture, "near" would be asked and searched first (as in the test above).
    carry.room = {"near": 0.06, "far": 0.08}
    carry.plan()
    assert carry.asked[:2] == [("start", "far"), ("start", "near")]
    assert carry.searched[:2] == [("far", 3.0), ("near", 3.0)]
    # Room is ranked in whole centimetres, up to ``ROOM_ENOUGH_M``: then the nearer goes first again.
    for room in ({"near": 0.061, "far": 0.064}, {"near": carry_search.ROOM_ENOUGH_M, "far": 0.5}):
        carry = Carry(monkeypatch, {"listed": [start("near"), start("far", pose=1, conf=POSTURE - 0.2)]})
        carry.room = room
        carry.plan()
        assert carry.asked[:2] == [("start", "near"), ("start", "far")]


def test_a_pair_that_swings_a_shoulder_pan_is_asked_about_and_searched_after_the_others(monkeypatch):
    """B52 on 8 Dec: its carry turned the left shoulder pan by 202 deg, the arms swinging past each other."""
    swung = POSTURE.copy()
    swung[0] -= np.radians(140.0)  # the left pan; the same IK solutions, and within the pan's limits
    lines = []
    carry = Carry(monkeypatch, {"listed": [start("swings", conf=swung), start("far", pose=1, conf=POSTURE - 0.2)]})
    # With more room at the goal "swings" would go first (as in the test above).
    carry.room = {"swings": 0.08, "far": 0.06}
    carry.connects = {"swings": 3.0}
    confs, info = carry.plan(log=lines.append)
    assert carry.asked[:2] == [("start", "far"), ("start", "swings")]
    assert carry.searched == [("far", 3.0), ("swings", 3.0)]
    # It comes last, but is not refused: it gives the carry when the others give none, and the record says its turn.
    assert confs is not None and info["carry_search"]["start"]["label"] == "swings"
    assert info["carry_search"]["start"]["pan_travel_deg"] == pytest.approx(140.0 + np.degrees(0.1))
    assert "1 of 2 pair(s) turn a shoulder pan by more than 135 deg, they come last" in "\n".join(lines)
    # Up to the limit a pan's turn does not rank: 120 deg goes first for its room.
    swung[0] = POSTURE[0] - np.radians(120.0)
    carry = Carry(monkeypatch, {"listed": [start("turns", conf=swung), start("far", pose=1, conf=POSTURE - 0.2)]})
    carry.room = {"turns": 0.08, "far": 0.06}
    carry.plan()
    assert carry.asked[:2] == [("start", "turns"), ("start", "far")]


def test_a_pairs_pan_travel_is_the_further_of_its_two_shoulder_pans():
    first = POSTURE.copy()
    first[[0, 6]] += [-0.4, 1.3]
    first[LEFT_ELBOW] += 0.05  # another joint does not count
    pair, = carry_search.pair_up([start("a", conf=first)], [POSTURE], arm_limits())
    assert pair["pan_travel"] == pytest.approx(1.3) and carry_search.PAN_JOINTS == (0, 6)


def test_the_drive_in_is_asked_about_a_few_poses_first_and_about_more_before_each_further_round(monkeypatch):
    many = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.01 * n, carry="vertical") for n in range(6)]
    carry = Carry(monkeypatch, {"listed": many})
    carry.plan(class_order=("vertical",))
    first = [f"v{n}" for n in range(carry_search.DRIVE_CHECKS)]
    assert carry.asked == [("start", f"v{n}") for n in range(6)]
    # The first four are searched briefly, then the best three for longer; the two asked about later briefly.
    assert carry.searched == ([(label, 3.0) for label in first] + [(f"v{n}", 10.0) for n in range(3)]
                              + [("v4", 3.0), ("v5", 3.0)])


def test_a_class_asks_the_drive_in_on_until_a_pose_is_taken(monkeypatch):
    many = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.01 * n, carry="vertical") for n in range(6)]
    carry = Carry(monkeypatch, {"listed": many})
    carry.refuse_start, carry.connects = {f"v{n}" for n in range(5)}, {"v5": 3.0}
    confs, info = carry.plan(class_order=("vertical",))
    assert confs is not None and carry.searched == [("v5", 3.0)]
    assert carry.asked[:6] == [("start", f"v{n}") for n in range(6)]
    tried = info["carry_search"]["classes"]["vertical"]
    assert tried["drive_passed"] == 1 and len(tried["drive_in"]) == 6
    # The questions after the first few are within the class's share of the time: 8 s allow two more (4 s each).
    carry = Carry(monkeypatch, {"listed": many})
    carry.refuse_start, carry.connects = {f"v{n}" for n in range(6)}, {}
    confs, info = carry.plan(class_order=("vertical",), max_time=8.0)
    assert len(info["carry_search"]["classes"]["vertical"]["drive_in"]) == 6
    assert info["failure_reason"] == "carry_starts_refused"
    # And up to a number of poses: a class none of whose first poses drives in is given up, the next one tried.
    more = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.005 * n, carry="vertical") for n in range(12)]
    carry = Carry(monkeypatch, {"listed": more + [start("b", pose=12, carry="back")]})
    carry.refuse_start, carry.connects = {f"v{n}" for n in range(11)}, {"v11": 3.0, "b": 3.0}
    confs, info = carry.plan(class_order=("vertical", "back"))
    assert len(info["carry_search"]["classes"]["vertical"]["drive_in"]) == carry_search.DRIVE_GIVE_UP
    assert confs is not None and info["carry_search"]["start"]["label"] == "b"
    # The class's text says how many poses were left unasked.
    vertical = info["carry_search"]["classes"]["vertical"]
    assert vertical["poses_not_asked"] == 4
    assert "took none of the 8 loading pose(s) asked about (4 more not asked), " in carry_search.class_text(vertical)


def test_a_pose_refused_for_lack_of_time_is_asked_again_before_its_class_is_given_up(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("w", pose=1, carry="vertical")]})
    carry.late, carry.late_passes, carry.connects = {"v", "w"}, {"w"}, {"w": 3.0}
    confs, info = carry.plan(class_order=("vertical",))
    assert confs is not None and carry.searched == [("w", 3.0)]
    assert carry.asked[:4] == [("start", "v"), ("start", "w"), ("again", "v", 24.0), ("again", "w", 24.0)]
    asked = info["carry_search"]["classes"]["vertical"]["drive_in"]
    assert [(entry["passed"], entry["timed_out"], entry["asked_again"]) for entry in asked] == [
        (False, True, False), (False, True, False), (False, True, True), (True, False, True)]
    # Still refused: the reason says it was for lack of time, not proven.
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical")]})
    carry.late = {"v"}
    confs, info = carry.plan(class_order=("vertical",))
    assert confs is None and "1 of them refused for lack of time only, not proven" in info["carry_search"]["why"]


def test_another_arm_posture_of_a_taken_pose_is_asked_about_itself_and_leaves_the_pose_in(monkeypatch):
    # Two arm postures of loading pose 0: one drives in, the other, whose search would find a path, does not.
    nearest, twin = start("a", pose=0, conf=POSTURE + 0.05), start("a2", pose=0, conf=POSTURE + 0.02)
    carry = Carry(monkeypatch, {"listed": [nearest, twin, start("b", pose=1)]})
    carry.connects, carry.refuse_start = {"a2": 3.0, "b": 10.0}, {"a2"}
    confs, info = carry.plan()
    assert confs is not None
    assert carry.searched == [("a", 3.0), ("b", 3.0), ("a", 10.0), ("b", 10.0)]
    refused = [entry for entry in info["carry_search"]["classes"]["horizontal/vertical/back"]["drive_in"]
               if not entry["passed"]]
    assert [entry["label"] for entry in refused] == ["a2"] and "no drive path" in refused[0]["reason"]


def test_a_refused_end_takes_its_goal_posture_out_and_the_next_is_asked_about_before_a_search(monkeypatch):
    carry = Carry(monkeypatch)
    carry.goals, carry.refuse_goal, carry.connects = [POSTURE + 0.1, POSTURE + 0.12], {0}, {"a": 3.0, "b": 3.0}
    confs, info = carry.plan()
    # "a" to the nearer goal posture: found, its end refused. "b" is not searched to it; the other is asked about.
    assert confs is not None and carry.searched == [("a", 3.0), ("a", 3.0)]
    assert carry.asked[2:] == [("goal", "a"), ("goal posture", 1), ("goal", "a")]
    record = info["carry_search"]
    assert record["goals_rejected"][0]["reason"] == "insert: no path" and record["goal"]["refused"] == 1
    # A goal posture refused when asked about: no search goes to it either.
    carry = Carry(monkeypatch)
    carry.goals, carry.refuse_goal, carry.connects = [POSTURE + 0.1, POSTURE + 0.12], {0, 1}, {"a": 3.0}
    confs, info = carry.plan()
    assert confs is None and carry.searched == [("a", 3.0)] and carry.asked[2:] == [("goal", "a"), ("goal posture", 1)]
    assert info["failure_reason"] == "carry_goals_refused"
    assert ("4 pair(s) left out for a goal posture the follow-on check refused on the whole turns asked"
            in info["carry_search"]["why"])


def authored_first(monkeypatch, only_goal=None, reference=None):
    """A plan with a vertical and a horizontal loading posture and two goal postures, the second the authored one
    (given a wrist's whole turn away)."""
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("h", pose=1)]})
    carry.goals, carry.only_goal = [POSTURE + 0.1, POSTURE + 0.12], only_goal
    carry.connects = {"h": 3.0} if only_goal is None else {"v": 10.0, "h": 3.0}
    if reference is None:
        reference = POSTURE + 0.12
        reference[LEFT_WRIST_3] -= TURN
    lines = []
    confs, info = carry.plan(class_order=("vertical", "horizontal"), goal_reference=reference, log=lines.append)
    return carry, confs, info["carry_search"], "\n".join(lines)


def test_the_authored_goal_posture_is_searched_to_first_in_every_class_before_any_other(monkeypatch):
    """B20 on 8 Dec: its carry ended 204 deg from Rhino's posture, a forearm 3 cm over the floor; Rhino's had room."""
    carry, confs, record, said = authored_first(monkeypatch)
    # Vertical does not connect; horizontal does, to the authored posture: no search went to the other.
    assert confs is not None and carry.goals_searched == [1, 1, 1]
    assert carry.searched == [("v", 3.0), ("v", 10.0), ("h", 3.0)]
    assert record["goal"]["authored"] == 1 and record["goal"]["nearest_authored_off_deg"] == pytest.approx(0.0)
    assert record["start"]["label"] == "h" and record["start"]["goal_authored"] and record["start"]["goal_posture"] == 1
    assert record["picked_because"] == "horizontal is the first class with a carry to the authored goal posture"
    assert "goal posture 1 is the authored one: pairs that end on it are searched first" in said
    assert "vertical: no carry to the authored goal posture (1 pair(s) end on it, 13 s of searches)" in said


def test_the_other_goal_postures_get_their_turn_when_no_class_has_a_carry_to_the_authored_one(monkeypatch):
    carry, confs, record, _said = authored_first(monkeypatch, only_goal=0)
    # Both classes search to the authored posture first; then vertical, the wanted class, to the other.
    assert carry.goals_searched == [1, 1, 1, 1, 0, 0]
    assert [label for label, _limit in carry.searched] == ["v", "v", "h", "h", "v", "v"]
    assert confs is not None and record["start"]["label"] == "v" and not record["start"]["goal_authored"]
    assert record["picked_because"] == "vertical is the most wanted class"
    # The authored posture had half of each class's time: 500 of 1000 s for the first class, 250 of the rest.
    assert carry_search.AUTHORED_SHARE == 0.5


def test_the_other_goal_postures_are_searched_to_in_order_of_their_room_for_the_insert_and_retreat(monkeypatch):
    """B20 on 8 Dec fell back to a goal posture whose forearm passed 3 cm over the floor on the insert."""
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical")]})
    # Three goal postures, the second the authored one; no search connects to it, nor to the first.
    carry.goals, carry.only_goal = [POSTURE + 0.1, POSTURE + 0.12, POSTURE + 0.14], 2
    carry.connects, carry.goal_rooms = {"v": 3.0}, {0: 0.03, 2: 0.08}
    lines = []
    confs, info = carry.plan(class_order=("vertical",), goal_reference=POSTURE + 0.12, log=lines.append)
    record = info["carry_search"]
    # After the authored posture, the roomiest: posture 2, though posture 0 is nearer in joint space.
    assert confs is not None and carry.goals_searched == [1, 1, 2]
    assert record["start"]["goal_posture"] == 2 and record["goal"]["room_m"] == {"0": 0.03, "2": 0.08}
    assert ("goal posture", 0) in carry.asked and ("goal posture", 2) in carry.asked
    assert "most room for the insert and the retreat first: 2 (8 cm), 0 (3 cm)" in "".join(lines)


def test_a_goal_posture_the_follow_on_refuses_when_asked_for_its_room_is_not_searched_to(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical")]})
    carry.goals, carry.only_goal, carry.refuse_goal = [POSTURE + 0.1, POSTURE + 0.12, POSTURE + 0.14], 0, {2}
    carry.connects, carry.goal_rooms = {"v": 3.0}, {0: 0.03, 2: 0.08}
    confs, info = carry.plan(class_order=("vertical",), goal_reference=POSTURE + 0.12)
    assert confs is not None and carry.goals_searched == [1, 1, 0]
    assert info["carry_search"]["goal"]["room_m"] == {"0": 0.03}


def test_of_loading_poses_that_rank_the_same_the_one_with_the_bar_nearer_the_base_comes_first(monkeypatch):
    """B20 on 8 Dec, carried 0.65 m ahead of the base, was on the edge of tipping forward; 0.45 m did as well."""
    far, near = start("far"), start("near", pose=1)
    far["midpoint"], near["midpoint"] = [0.65, 0.0, 1.0], [0.45, 0.0, 1.0]
    carry = Carry(monkeypatch, {"listed": [far, near]})
    carry.connects = {"far": 3.0, "near": 3.0}
    confs, info = carry.plan()
    # "far" is the nearer in joint space, and was first before.
    assert confs is not None and carry.searched == [("near", 3.0)]
    assert info["carry_search"]["start"]["forward_reach_m"] == pytest.approx(0.45)


def test_without_the_authored_posture_among_the_free_goal_postures_none_comes_first(monkeypatch):
    carry, confs, record, said = authored_first(monkeypatch, reference=POSTURE + 0.5)
    assert confs is not None and record["goal"]["authored"] is None and record["goal"]["nearest_authored"] == 1
    assert "! no free goal posture is the authored one: the nearest, 1, is" in said
    # As without a reference: each class in turn over all its pairs, the nearer goal posture first.
    assert carry.goals_searched[:2] == [0, 1] and not record["start"]["goal_authored"]


def test_poses_whose_pairs_all_end_on_refused_goal_postures_are_not_asked_about_nor_searched(monkeypatch):
    many = [start(f"v{n}", pose=n, conf=POSTURE + 0.09 - 0.01 * n, carry="vertical") for n in range(6)]
    carry = Carry(monkeypatch, {"listed": many + [start("b", pose=6, carry="back")]})
    carry.refuse_goal, carry.connects = {0}, {"v0": 3.0}
    confs, info = carry.plan(class_order=("vertical", "back"))
    # The drive in is asked about the first poses of both classes, as before any search; then about none.
    assert confs is None and carry.searched == [("v0", 3.0)]
    assert carry.asked == [("start", f"v{n}") for n in range(carry_search.DRIVE_CHECKS)] + [("start", "b"),
                                                                                           ("goal", "v0")]
    back = info["carry_search"]["classes"]["back"]
    assert back["outcome"] == "goals_refused" and back["pairs_left_out"] == back["pairs"] == 1
    assert back["goal_postures_refused"] == [{"goal_posture": 0, "reason": "insert: no path"}]
    assert info["failure_reason"] == "carry_goals_refused"
    assert ("back: its 1 pair(s) all end on goal postures the follow-on check refused, each on the whole turns "
            "asked (insert: no path)"
            in info["carry_search"]["why"])


def test_a_goal_posture_whose_goal_tree_does_not_leave_its_pocket_gets_no_more_searches(monkeypatch):
    listed = [start("a"), start("b", pose=1), start("c", pose=2)]
    carry = Carry(monkeypatch, {"listed": listed})
    carry.goals, carry.stuck, carry.connects = [POSTURE + 0.1, POSTURE + 0.12], {0}, {"c": 3.0}
    confs, info = carry.plan()
    # The second search to the nearer goal posture gets its tree no farther: "c" is searched to the other one only.
    assert confs is not None and carry.searched == [(label, 3.0) for label in "ababc"]
    # Each search to a goal posture grows on from the tree the one before it left; the other posture has none.
    assert carry.trees == [None, {"searches": 1}, None, None, None]
    # A growth the time limit cut is neither kept nor counted: the searches to its goal posture go on, from no tree.
    carry = Carry(monkeypatch, {"listed": listed})
    carry.goals, carry.stuck, carry.cut = [POSTURE + 0.1, POSTURE + 0.12], {0}, {0}
    confs, info = carry.plan()
    assert carry.trees == [None] * len(carry.searched) and len(carry.searched) > 5
    # Nor is the growth of a search that got only the rest of its class's time: the second one here, which would
    # have closed the goal posture.
    carry, lines = Carry(monkeypatch, {"listed": listed}), []
    carry.goals, carry.stuck = [POSTURE + 0.1], {0}
    confs, info = carry.plan(max_time=5.0, log=lines.append)
    assert carry.searched == [("a", 3.0), ("b", 2.0)] and not [line for line in lines if "no farther" in line]
    # Every goal posture stuck: the class's searches stop, and the next class has none.
    carry = Carry(monkeypatch, {"listed": [start(label, pose, carry="vertical") for pose, label in enumerate("abc")]
                                + [start("d", pose=3, carry="back")]})
    carry.stuck = {0}
    confs, info = carry.plan(class_order=("vertical", "back"))
    assert confs is None and carry.searched == [("a", 3.0), ("b", 3.0)]
    assert info["failure_reason"] == "carry_no_route"
    classes = info["carry_search"]["classes"]
    # The joins that failed where the trees met are added up over the class's searches.
    assert classes["vertical"]["seams"] == {"whole_turns": 4} and classes["back"]["seams"] == {}
    stopped = "the goal tree did not leave its pocket"
    assert classes["vertical"]["stopped"] == classes["back"]["stopped"] == stopped
    why = info["carry_search"]["why"]
    assert f"vertical: no search connected: 2 search(es) in 6 s, searches stopped: {stopped}" in why
    assert f"back: no search connected: 0 search(es) in 0 s, searches stopped: {stopped}" in why


def test_a_growth_not_kept_is_counted_and_said_in_a_line(monkeypatch):
    listed = [start("a"), start("b", pose=1), start("c", pose=2)]
    # The only goal posture is stuck, and every search's time limit cuts its growth.
    carry, lines = Carry(monkeypatch, {"listed": listed}), []
    carry.goals, carry.stuck, carry.cut = [POSTURE + 0.1], {0}, {0}
    confs, info = carry.plan(log=lines.append)
    cut = [line for line in lines if "the search's time limit cut it" in line]
    assert info["carry_search"]["classes"]["horizontal/vertical/back"]["growths_cut"] == len(cut)
    assert len(cut) == len(carry.searched) > 3
    # The second search got only the 2 s left of the class's time.
    carry, lines = Carry(monkeypatch, {"listed": listed}), []
    carry.goals, carry.stuck = [POSTURE + 0.1], {0}
    confs, info = carry.plan(max_time=5.0, log=lines.append)
    assert carry.searched == [("a", 3.0), ("b", 2.0)]
    assert info["carry_search"]["classes"]["horizontal/vertical/back"]["growths_cut"] == 1
    assert [line for line in lines if "got less than the round's time limit" in line]


def test_a_pair_whose_found_path_compas_fab_refuses_is_not_searched_again(monkeypatch):
    carry = Carry(monkeypatch)
    carry.connects = {"b": 10.0}
    search = carry.search

    def refused_for_a(planner, start_conf, **options):
        if carry.label_of(start_conf) != "a":
            return search(planner, start_conf, **options)
        carry.searched.append(("a", options["max_time"]))
        return None, {"failure_reason": "search_path_collision"}

    monkeypatch.setattr(api, "plan_constrained_dual_arm", refused_for_a)
    confs, info = carry.plan()
    assert confs is not None and carry.searched == [("a", 3.0), ("b", 3.0), ("b", 10.0)]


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


def test_the_steps_after_a_path_that_fail_it_do_not_take_from_the_classs_search_time(monkeypatch):
    carry = Carry(monkeypatch)
    carry.connects, carry.post_fails = {"a": 3.0, "b": 2.0}, {"a"}
    confs, info = carry.plan(max_time=5.0)
    # "a": 1 s of search and 2 s for its end, then 5 s of steps that fail it; "b" still has the 2 s that are left.
    assert confs is not None and carry.searched == [("a", 3.0), ("b", 2.0)]
    assert info["carry_search"]["timings"]["post_process_s"] == pytest.approx(10.0)


@pytest.mark.parametrize("setup, reason, words", [
    (dict(goals=[]), "carry_goal_unholdable", "all 4 posture(s) at the goal pose collide"),
    (dict(goals=[], branch_pairs=0), "carry_goal_unholdable", "out of an arm's reach"),
    (dict(tiers={"listed": []}), "carry_no_loading_posture", "none of its 4 loading pose(s) can be held"),
    (dict(goals=[POSTURE * np.array([1, 1, -1] + [1] * 9)]), "carry_no_start_on_goal_solutions",
     "2 loading posture(s), none on the IK solutions of a goal posture"),
    (dict(refuse_start={"a", "b"}), "carry_starts_refused",
     "the drive in took none of the 2 loading pose(s) asked about, 0 of them refused for lack of time only"),
    (dict(), "carry_no_route", "no search connected: 4 search(es) in 26 s, every pair had all its rounds"),
    (dict(connects={"a": 3.0, "b": 3.0}, refuse_goal={0}), "carry_goals_refused",
     "1 path(s) found, none kept: 1 end posture(s) refused by the follow-on check (insert: no path)"),
    (dict(connects={"a": 3.0, "b": 3.0}, post_fails={"a", "b"}), "carry_post_failed",
     "2 path(s) failed after the search (dense_check_collision)"),
    (dict(goals=[POSTURE + 0.1, POSTURE + 0.12], connects={"a": 3.0, "b": 3.0}, post_fails={"a", "b"},
          refuse_goal={1}), "carry_ends_refused",
     "1 end posture(s) refused by the follow-on check (insert: no path); 2 path(s) failed after the search"),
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
    assert why.startswith("vertical: the drive in took none of the 1 loading pose(s) asked about")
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


# -----------------------------------------------------------------------------
# * The monitor's arm plan margins
# -----------------------------------------------------------------------------

WRIST, WRIST_3 = "robot/left_ur_arm_wrist_1_link", "robot/left_ur_arm_wrist_3_link"


def test_without_margins_the_searches_are_contact_only_and_nothing_is_measured(monkeypatch):
    carry = Carry(monkeypatch)
    monkeypatch.setattr(carry_search, "_PlacedWorld", lambda *args: pytest.fail("measured without margins"))
    carry.connects, carry.near = {"b": 3.0}, {"a": {("bar", "built"): 0.002}}
    confs, info = carry.plan()
    assert confs is not None and carry.margins == [None, None]
    record = info["carry_search"]
    assert record["margins"] is None and "keeps" not in record and "margins_s" not in record["timings"]


def test_with_margins_each_search_keeps_them_clamped_where_its_own_ends_are_closer(monkeypatch):
    carry = Carry(monkeypatch)
    # "a" holds the bar 2.2 mm from a built bar and its tool 0.3 mm from its own wrist_3; the goal posture has the
    # bar 4 mm from the built bar; "b" keeps the margins.
    carry.connects = {"a": 10.0}
    carry.near = {"a": {("bar", "built"): 0.0022, ("tool", WRIST_3): 0.0003}, 0: {("bar", "built"): 0.004}}
    lines = []
    confs, info = carry.plan(margins=True, log=lines.append)
    # A pair closer at an end is clamped, not refused: "a" is searched, and gives the carry.
    assert confs is not None and info["carry_search"]["start"]["label"] == "a"
    by_label = dict(zip([label for label, _ in carry.searched], carry.margins))
    built, own, own_3 = frozenset(("bar", "built")), frozenset(("tool", WRIST)), frozenset(("tool", WRIST_3))
    assert by_label["a"]["margin"] == by_label["b"]["margin"] == 0.01
    assert by_label["a"]["pair_margins"] == {built: pytest.approx(0.002), own: 0.0015, own_3: 0.0}
    # "b" is clamped by the goal posture only, and a tool keeps its 1.5 mm from its own wrist_1.
    assert by_label["b"]["pair_margins"] == {built: pytest.approx(0.0035), own: 0.0015, own_3: 0.0005}
    keeps = info["carry_search"]["keeps"]
    assert [keeps[key] for key in ("plan_mm", "floor_mm", "own_arm_mm", "wrist_1_mm")] == [10.0, 50.0, 0.5, 1.5]
    assert keeps == {**info["carry_search"]["margins"], "start_clamps": 2, "least_mm": {
        "self": {"mm": 12.0, "pair": ["robot/a", "robot/b"], "row": 1}}, "clamps": [
        {"pair": sorted((WRIST_3, "tool")), "kept_mm": 0.0, "usual_mm": 0.5, "own_arm": True},
        {"pair": ["bar", "built"], "kept_mm": pytest.approx(2.0), "usual_mm": 10.0, "own_arm": False}]}
    assert "margins_s" in info["carry_search"]["timings"]
    said = "\n".join(lines)
    assert "goal posture 0: closer than the margins for bar - built 3.5 mm (usual 10)" in said
    assert "listed: 1 of 2 loading posture(s) keep the margins; closer for: " in said
    assert "but only robot/left_ur_arm_wrist_3_link - tool 0 mm (usual 0.5), bar - built 2 mm (usual 10)" in said


def test_with_margins_ends_that_keep_them_are_asked_about_and_searched_first(monkeypatch):
    tiers = {"listed": [start("near"), start("far", pose=1, conf=POSTURE - 0.2)]}
    carry = Carry(monkeypatch, tiers)
    carry.near = {"near": {("bar", "built"): 0.002}}
    carry.plan(margins=True)
    # Nearer the goal posture, "near" would go first; it has a pair closer than its margin, "far" has none.
    assert carry.asked[:2] == [("start", "far"), ("start", "near")]
    assert carry.searched[:2] == [("far", 3.0), ("near", 3.0)]
    carry = Carry(monkeypatch, tiers)
    carry.near = {"near": {("bar", "built"): 0.002}}
    carry.plan()
    assert carry.asked[:2] == [("start", "near"), ("start", "far")]


def test_a_goal_tree_is_grown_on_only_by_a_search_whose_pairs_keep_no_more(monkeypatch):
    def searches(near):
        carry = Carry(monkeypatch, {"listed": [start("a"), start("b", pose=1)]})
        carry.stuck, carry.near = {0}, near
        carry.plan(margins=True)
        return [label for label, _ in carry.searched][:2], carry.trees[:2]

    # A goal tree's nodes are not checked again. "b" keeps the margins and "a" has its bar 2 mm from a built bar:
    # "a" grows on from the tree "b" left, whose nodes keep the centimetre.
    assert searches({"a": {("bar", "built"): 0.0022}}) == (["b", "a"], [None, {"searches": 1}])
    # "b" has its tool close to its wrist instead: the nodes "a" grew may be closer there than "b" may come.
    assert searches({"a": {("bar", "built"): 0.0022}, "b": {("tool", WRIST_3): 0.0002}}) == (["a", "b"], [None, None])
    looser = {"margin": 0.01, "pair_margins": {frozenset("ab"): 0.002}}
    stricter = {"margin": 0.01, "pair_margins": {}}
    assert carry_search._covers(stricter, looser) and not carry_search._covers(looser, stricter)
    assert carry_search._covers(None, None) and carry_search._covers(looser, None)
    assert not carry_search._covers(None, looser)


def test_a_loading_posture_with_a_tool_close_to_its_own_wrist_1_is_refused_and_counted(monkeypatch):
    """B168's saved loading posture had its right tool 1.5 mm from its wrist_1, past wrist_3's band: the monitor's
    travel to load found no path to it. The one found instead keeps 30 mm."""
    tiers = {"listed": [start("behind"), start("clear", pose=1, conf=POSTURE - 0.2)]}
    carry = Carry(monkeypatch, tiers)
    carry.near = {"behind": {("tool", WRIST): 0.0015}, "clear": {("tool", WRIST_3): 0.002}}
    carry.connects = {"behind": 3.0, "clear": 3.0}
    lines = []
    confs, info = carry.plan(margins=True, log=lines.append)
    # Nearer the goal posture, "behind" would have been asked and searched first; it is neither.
    assert confs is not None and carry.searched == [("clear", 3.0)] and ("start", "behind") not in carry.asked
    tried = info["carry_search"]["classes"]["horizontal/vertical/back"]
    assert (tried["reach_refused"], tried["room_refused"], tried["pairs"]) == (1, 0, 1)
    assert ("2 free posture(s) on a goal posture's IK solutions, 1 of them with a tool less than 10 mm from its own "
            "wrist_1 (the travel to load may not reach them), 1 pair(s)") in "\n".join(lines)
    # A tool just under the room is refused, one at it is not; at contact only nothing is measured or refused.
    for distance, searched in ((carry_search.LOADING_WRIST_1_ROOM - 1e-4, ["clear"]), (0.01, ["behind"])):
        carry = Carry(monkeypatch, tiers)
        carry.near, carry.connects = {"behind": {("tool", WRIST): distance}}, {"behind": 3.0, "clear": 3.0}
        carry.plan(margins=True)
        assert [label for label, _ in carry.searched] == searched
    carry = Carry(monkeypatch, tiers)
    carry.near, carry.connects = {"behind": {("tool", WRIST): 0.0015}}, {"behind": 3.0, "clear": 3.0}
    assert carry.plan()[1]["carry_search"]["classes"]["horizontal/vertical/back"]["reach_refused"] == 0
    assert carry.searched == [("behind", 3.0)]


def test_a_class_whose_postures_all_have_a_tool_close_to_its_wrist_1_says_so_and_the_next_class_is_tried(monkeypatch):
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("b", pose=1, carry="back")]})
    carry.near, carry.connects = {"v": {("tool", WRIST): 0.004}}, {"v": 3.0, "b": 3.0}
    confs, info = carry.plan(margins=True, class_order=carry_search.CLASS_ORDER)
    assert confs is not None and carry.searched == [("b", 3.0)]
    vertical = info["carry_search"]["classes"]["vertical"]
    assert vertical["outcome"] == "no_reach" and vertical["reach_refused"] == 1
    assert ("vertical: all 1 loading posture(s) with room at the goal have a tool less than 10 mm from its own "
            "wrist_1 (the travel to load may not reach them)") in info["carry_search"]["picked_because"]
    # With no other class, the plan's failure says it; another outcome's text adds the count.
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical")]})
    carry.near = {"v": {("tool", WRIST): 0.004}}
    confs, info = carry.plan(margins=True, class_order=("vertical",))
    assert confs is None and info["failure_reason"] == "carry_loading_behind_wrist_band"
    carry = Carry(monkeypatch, {"listed": [start("v", carry="vertical"), start("w", carry="vertical")]})
    carry.near, carry.refuse_start = {"v": {("tool", WRIST): 0.004}}, {"w"}
    confs, info = carry.plan(margins=True, class_order=("vertical",))
    assert info["failure_reason"] == "carry_starts_refused"
    assert info["carry_search"]["why"].endswith(
        "; 1 loading posture(s) refused with a tool less than 10 mm from its own wrist_1 (the travel to load may "
        "not reach them)")
