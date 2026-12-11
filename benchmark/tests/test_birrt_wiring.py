"""Checks for what ``api.plan_constrained_dual_arm`` does around the bar-space search: what it hands the search, the
final check of the found path, the end test after each later step and what it records about the path's end.

No robot and no cell: the planner, the search, the collision checks and the kinematics are stand-ins (``Wiring``).
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_birrt_wiring.py -q
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pybullet_planning as pp
import pytest
from compas.geometry import Frame
from compas_fab.robots import RobotCellState
from compas_robots import Configuration

from husky_assembly_tamp.keyframe.ssik_inprocess import joint_limits
from husky_assembly_tamp.motion_planner import api
from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt import core, smooth

IDENTITY = (0.0, 0.0, 0.0, 1.0)
START_POSE, GOAL_POSE = ((0.0, 0.0, 1.0), IDENTITY), ((0.3, 0.0, 1.0), IDENTITY)
NAMES = [f"{side}_ur_arm_{suffix}" for side in ("left", "right") for suffix in api._ARM_SUFFIXES]
PAN = 6  # the right arm's shoulder pan among the twelve: two whole turns inside its limits
TURN = 2.0 * np.pi


def path_between(start, end, rows: int = 4):
    """A found path: ``rows`` bar poses along x and joints on the straight line from ``start`` to ``end``."""
    shares = np.linspace(0.0, 1.0, rows)
    poses = [((0.3 * share, 0.0, 1.0), IDENTITY) for share in shares]
    return poses, [(1.0 - share) * np.asarray(start) + share * np.asarray(end) for share in shares]


class Wiring:
    """``plan_constrained_dual_arm`` with stand-ins for everything it calls; what the search was handed is kept."""

    def __init__(self, monkeypatch):
        self.start, self.picked = np.full(12, 0.5), np.full(12, 0.8)
        self.found = path_between(self.start, self.picked)  # what the search returns; None for a failed search
        self.profile = {"outcome": "connected"}
        self.colliding = []  # the joints compas_fab's check refuses
        self.search = True  # what the label check answers
        self.smoothed = None  # the path the smoothing returns; None leaves the path as it is
        self.asked = {}
        cell = SimpleNamespace(get_configurable_joint_names=lambda group: NAMES[:6] if group == api.LEFT_GROUP
                               else NAMES[6:])
        self.planner = SimpleNamespace(client=SimpleNamespace(robot_cell=cell, robot_puid=0),
                                       set_robot_cell_state=lambda state: None)
        self.state = SimpleNamespace(robot_configuration=dict(zip(NAMES, self.start)))
        for name, value in (("joints_from_names", lambda robot, names: list(range(12))),
                            ("link_from_name", lambda robot, name: 0), ("get_pose", lambda body: START_POSE),
                            ("WorldSaver", lambda: pytest.MonkeyPatch.context())):
            monkeypatch.setattr(pp, name, value)
        check = lambda conf, *args: any(np.allclose(conf, other) for other in self.colliding)  # noqa: E731
        check.explain = lambda conf: [("bar", "mate")]
        for name, value in (
                ("_bar_body_id", lambda planner, bar: 0), ("_collect_obstacle_puids", lambda planner, exclude: []),
                ("_fk_link_pose_pp", lambda *args: pp.unit_pose()), ("_pp_pose_from_frame", lambda frame: GOAL_POSE),
                ("_ik_dual_arm_at_frames", lambda *args: self.picked.copy()),
                ("_goal_on_start_solution", lambda *args, **kwargs: (args[5], {"same": self.search}, self.search)),
                ("_planning_context", lambda *args: {"goal_conf": [float(v) for v in args[3]]}),
                ("_build_cfab_collision_fn", lambda *args: check), ("_search_collision_fn", lambda *args: check),
                ("strict_carry_state", lambda state: (state, [("bar", "mate")]))):
            monkeypatch.setattr(api, name, value)
        monkeypatch.setattr(core, "plan_pose_birrt", self.birrt)
        monkeypatch.setattr(smooth, "smooth_dual_arm_pose_path", self.smooth)

    def birrt(self, **asked):
        self.asked = asked
        asked["debug_tree_out"].update(self.profile)
        return self.found if self.found is not None else (None, None)

    def smooth(self, *, path_poses, path_confs, **_kwargs):
        return self.smoothed if self.smoothed is not None else (path_poses, path_confs)

    def plan(self, pinned: bool, **options):
        """One plan to the picked goal: as pinned joints, or as two flange poses."""
        goal = {"goal_conf": self.picked.copy()} if pinned else {"goal_ee_frames": {"left": "L", "right": "R"}}
        options = {"floor": False, "strict_contacts": False, "densify_step": 0.0, **options}
        return api.plan_constrained_dual_arm(self.planner, self.state, active_bar_id="bar", **goal, **options)


def test_only_a_goal_given_as_poses_leaves_the_search_its_whole_turns(monkeypatch):
    wiring = Wiring(monkeypatch)
    for pinned in (True, False):
        confs, info = wiring.plan(pinned)
        assert confs is not None and wiring.asked["goal_turns_free"] is (not pinned)
        assert np.allclose(wiring.asked["goal_conf"], wiring.picked) and np.allclose(wiring.asked["start_conf"], 0.5)
        # The search's own check is the fast one's stand-in, the ends' the full one's.
        assert wiring.asked["joint_collision_fn"] is wiring.asked["endpoint_collision_fn"]
        assert np.allclose(info["goal_conf"], wiring.picked) and info["end_check"]["dropped"] == []
        assert info["end_check"]["off_goal_rad"] == pytest.approx(0.0)
        assert info.get("goal_whole_turns") == (None if pinned else [0] * 12)
        assert info["context"]["goal_conf"] == pytest.approx(list(wiring.picked))


def test_a_path_ending_whole_turns_off_the_picked_goal_hands_back_its_own_end_as_the_goal(monkeypatch):
    wiring = Wiring(monkeypatch)
    end = wiring.picked.copy()
    end[PAN] -= TURN
    end[9] = joint_limits("right")[3][0] + np.radians(2.0)  # wrist_1, two degrees inside its lower limit
    wiring.picked[9] = end[9]
    wiring.found = path_between(wiring.start, end)
    confs, info = wiring.plan(pinned=False)
    assert np.allclose(confs[-1], end)
    assert info["goal_whole_turns"] == [0] * 6 + [-1] + [0] * 5
    assert info["end_check"]["off_goal_rad"] == pytest.approx(0.0)
    assert np.allclose(info["goal_conf"], end) and np.allclose(info["context"]["goal_conf"], end)
    assert np.allclose(info["context"]["goal_conf_picked"], wiring.picked)
    near = {entry["joint"]: entry for entry in info["goal_near_limit"]}
    assert set(near) == {NAMES[9]} and near[NAMES[9]]["room_deg"] == pytest.approx(2.0)


def test_a_found_path_compas_fab_refuses_fails_with_the_waypoint_and_the_pairs(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.colliding = [wiring.found[1][2]]
    confs, info = wiring.plan(pinned=True)
    assert confs is None and info["failure_reason"] == "search_path_collision"
    assert info["final_check"]["ok"] is False and info["final_check"]["waypoint"] == 2
    assert info["final_check"]["pairs"] == [("bar", "mate")] and info["final_check"]["n_waypoints"] == 4
    # A clean path: every waypoint was asked.
    wiring.colliding = []
    confs, info = wiring.plan(pinned=True)
    assert confs is not None and info["final_check"]["ok"] and info["final_check"]["n_waypoints"] == 4


@pytest.mark.parametrize("pinned", (True, False))
def test_a_smoothing_that_moves_the_end_is_dropped(monkeypatch, pinned):
    wiring = Wiring(monkeypatch)
    moved = wiring.picked.copy()
    moved[3] += 0.4  # another posture at the goal pose
    wiring.smoothed = path_between(wiring.start, moved, rows=3)
    confs, info = wiring.plan(pinned)
    assert len(confs) == 4 and np.allclose(confs[-1], wiring.picked) and len(info["path_poses"]) == 4
    assert [entry["step"] for entry in info["end_check"]["dropped"]] == ["smoothing"]
    assert info["end_check"]["dropped"][0]["moved_rad"] == pytest.approx(0.4)
    # Solver noise at the end is no move.
    moved = wiring.picked.copy()
    moved[3] += 1e-5
    wiring.smoothed = path_between(wiring.start, moved, rows=3)
    confs, info = wiring.plan(pinned)
    assert len(confs) == 3 and info["end_check"]["dropped"] == [] and len(info["path_poses"]) == 3


def test_a_dropped_step_says_so_in_its_own_report(monkeypatch):
    wiring = Wiring(monkeypatch)
    moved = wiring.picked.copy()
    moved[3] += 0.4
    wiring.smoothed = path_between(wiring.start, moved, rows=3)

    def rounded(path_poses, path_confs, *, profile_out, **_kwargs):
        profile_out.update(rounded=True, reason=None, radii=[0.05], rounds=1, wall_s=0.0)
        return path_between(wiring.start, moved, rows=5)

    def densified(path_poses, path_confs, *, profile_out, **_kwargs):
        profile_out.update(split=1, kept=2, added=1)
        return path_between(wiring.start, moved, rows=5)

    monkeypatch.setattr(smooth, "round_dual_arm_pose_path", rounded)
    monkeypatch.setattr(smooth, "densify_dual_arm_path", densified)
    confs, info = wiring.plan(pinned=True, round_corners={}, densify_step=0.1)
    assert len(confs) == 4 and np.allclose(confs[-1], wiring.picked)
    assert [entry["step"] for entry in info["end_check"]["dropped"]] == ["smoothing", "round_corners", "densify"]
    for key in ("smooth_profile", "round_profile", "densify_profile"):
        assert info[key]["dropped"] and info[key]["reason"] == "moved an end of the path"
    assert not info["round_profile"]["rounded"] and info["densify_profile"]["added"] == 0
    # A step kept says nothing of the sort.
    wiring.smoothed = None
    monkeypatch.setattr(smooth, "densify_dual_arm_path", lambda poses, confs, *, profile_out, **_kwargs: (
        profile_out.update(split=0, kept=3, added=0) or (poses, confs)))
    confs, info = wiring.plan(pinned=True, densify_step=0.1)
    assert "dropped" not in info["smooth_profile"] and "dropped" not in info["densify_profile"]


def test_a_smoothing_that_moves_the_first_row_is_dropped(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.smoothed = path_between(wiring.start + 0.3, wiring.picked, rows=3)
    confs, info = wiring.plan(pinned=True)
    assert len(confs) == 4 and np.allclose(confs[0], wiring.start)
    assert [entry["step"] for entry in info["end_check"]["dropped"]] == ["smoothing"]


def test_a_caller_refusing_the_found_path_stops_the_plan_before_the_steps_after_it(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.smoothed = "never asked for"
    seen = []
    confs, info = wiring.plan(pinned=True, accept_found=lambda path: seen.append(path) or "cannot retreat")
    assert confs is None and info["failure_reason"] == "path_refused" and info["refused"] == "cannot retreat"
    # The caller is asked about the joints the search's path really has, its last row the end.
    assert len(seen) == 1 and np.allclose(seen[0][-1], wiring.picked) and np.allclose(seen[0][0], wiring.start)
    assert "smooth_profile" not in info
    # A path the caller takes goes on, its end pinned through the steps after it.
    wiring.smoothed = None
    confs, info = wiring.plan(pinned=False, accept_found=lambda path: "")
    assert confs is not None and "refused" not in info


def test_pinned_goal_joints_can_leave_the_search_its_whole_turns(monkeypatch):
    wiring = Wiring(monkeypatch)
    confs, info = wiring.plan(pinned=True, goal_turns_free=True)
    assert confs is not None and wiring.asked["goal_turns_free"] is True
    assert np.allclose(wiring.asked["goal_conf"], wiring.picked)


def test_a_path_colliding_between_its_rows_at_every_stage_fails_the_dense_check(monkeypatch):
    wiring = Wiring(monkeypatch)
    between = lambda conf, *args: 0.63 < conf[0] < 0.67  # noqa: E731  (the rows are at 0.5, 0.6, 0.7 and 0.8)
    between.explain = lambda conf: [("bar", "post")]
    monkeypatch.setattr(api, "_search_collision_fn", lambda *args: between)
    confs, info = wiring.plan(pinned=True, dense_check_step_deg=1.0)
    assert confs is None and info["failure_reason"] == "dense_check_collision"
    assert [failed["path"] for failed in info["dense_check"]["failed"]] == ["smoothed", "search"]
    assert info["dense_check"]["failed"][0]["pairs"] == [("bar", "mate")]  # named by the full check
    # Without the check the same path is handed back.
    assert wiring.plan(pinned=True)[0] is not None


def test_a_dense_check_falling_back_to_an_earlier_stage_splits_that_stage_and_says_which_steps_went(monkeypatch):
    wiring = Wiring(monkeypatch)
    high = lambda conf, *args: conf[1] > 2.0  # noqa: E731
    high.explain = lambda conf: [("bar", "post")]
    monkeypatch.setattr(api, "_search_collision_fn", lambda *args: high)
    split = []

    def rounded(path_poses, path_confs, *, profile_out, **_kwargs):
        profile_out.update(rounded=True, reason=None, radii=[0.05], rounds=1, wall_s=0.0)
        poses, confs = path_between(wiring.start, wiring.picked, rows=5)
        confs[2][1] = 5.0  # the rounded path swings through something
        return poses, confs

    def densified(path_poses, path_confs, *, profile_out, **_kwargs):
        split.append(len(path_confs))
        profile_out.update(split=1, kept=2, added=1)
        return path_poses, path_confs

    monkeypatch.setattr(smooth, "round_dual_arm_pose_path", rounded)
    monkeypatch.setattr(smooth, "densify_dual_arm_path", densified)
    confs, info = wiring.plan(pinned=True, round_corners={}, densify_step=0.1, dense_check_step_deg=1.0)
    # The rounded path (5 rows) and its split collide; the smoothed one (4 rows) is free, and is split again.
    assert len(confs) == 4 and split == [5, 4]
    assert info["dense_check"]["used"] == "smoothed, densified"
    assert [failed["path"] for failed in info["dense_check"]["failed"]] == ["densified", "rounded"]
    assert info["round_profile"]["dropped"] and not info["round_profile"]["rounded"]
    assert "dropped" not in info["densify_profile"] and info["densify_profile"]["added"] == 1


def test_a_path_off_pinned_goal_joints_is_flagged_not_failed(monkeypatch):
    wiring = Wiring(monkeypatch)
    off = wiring.picked.copy()
    off[2] += 0.01
    wiring.found = path_between(wiring.start, off)
    confs, info = wiring.plan(pinned=True)
    assert confs is not None and info["end_check"]["off_goal_rad"] == pytest.approx(0.01)
    assert info["end_check"]["off_pinned_goal"] is True
    # Within the tolerance, or a goal given as poses: no flag.
    off[2] = wiring.picked[2] + 1e-4
    wiring.found = path_between(wiring.start, off)
    assert "off_pinned_goal" not in wiring.plan(pinned=True)[1]["end_check"]
    off[2] = wiring.picked[2] + 0.01
    wiring.found = path_between(wiring.start, off)
    assert "off_pinned_goal" not in wiring.plan(pinned=False)[1]["end_check"]


def test_a_smoothing_that_ends_a_whole_turn_away_is_kept_only_for_a_goal_given_as_poses(monkeypatch):
    wiring = Wiring(monkeypatch)
    turned = wiring.picked.copy()
    turned[PAN] -= TURN
    wiring.smoothed = path_between(wiring.start, turned, rows=3)
    confs, info = wiring.plan(pinned=False)
    assert len(confs) == 3 and info["end_check"]["dropped"] == [] and info["goal_whole_turns"][PAN] == -1
    assert np.allclose(info["goal_conf"], turned)
    confs, info = wiring.plan(pinned=True)
    assert len(confs) == 4 and np.allclose(confs[-1], wiring.picked)
    assert [entry["step"] for entry in info["end_check"]["dropped"]] == ["smoothing"]


def test_a_search_stopped_for_whole_turns_hands_on_the_joints_its_paths_arrive_on(monkeypatch):
    wiring = Wiring(monkeypatch)
    arrives = wiring.picked.copy()
    arrives[PAN] -= TURN
    wiring.found, wiring.profile = None, {"outcome": "goal_on_other_whole_turns", "arrives_on": list(arrives)}
    confs, info = wiring.plan(pinned=True)
    assert confs is None and info["failure_reason"] == "goal_on_other_whole_turns"
    assert np.allclose(info["path_arrives_on"], arrives)


def test_the_strict_contacts_plan_keeps_a_refusal_for_the_ends_solutions_or_whole_turns(monkeypatch):
    # * The goal joints touch only the pending mate's parts, which renames a failure at the goal.
    wiring = Wiring(monkeypatch)
    wiring.found, wiring.profile = None, {"outcome": "goal_in_collision"}
    confs, info = wiring.plan(pinned=True, strict_contacts=True)
    assert info["failure_reason"] == "goal_touches_pending_mate"
    assert info["goal_failure_before_strict"] == "goal_in_collision"
    wiring.profile = {"outcome": "goal_on_other_whole_turns", "arrives_on": list(wiring.picked)}
    assert wiring.plan(pinned=True, strict_contacts=True)[1]["failure_reason"] == "goal_on_other_whole_turns"
    wiring.search = False
    confs, info = wiring.plan(pinned=True, strict_contacts=True)
    assert confs is None and info["failure_reason"] == "ends_on_different_ik_solutions"
    assert info["strict_contacts"] == {"allowances_removed": 1}


def test_compas_fab_checks_the_rows_the_steps_after_the_search_left(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.smoothed = path_between(wiring.start, wiring.picked, rows=3)
    confs, info = wiring.plan(pinned=True)
    assert len(confs) == 3 and info["post_check"]["ok"] and info["post_check"]["n_waypoints"] == 3
    # A row only the smoothed path has, which the check refuses: the row is named, and the found path comes back.
    wiring.colliding = [np.full(12, 0.65)]
    confs, info = wiring.plan(pinned=True)
    assert len(confs) == 4 and np.allclose(confs, wiring.found[1]) and len(info["path_poses"]) == 4
    assert info["final_check"]["ok"] and info["post_check"]["waypoint"] == 1
    assert info["post_check"]["pairs"] == [("bar", "mate")]
    assert info["post_check"]["fallback"] == {"used": "search", "failed": []}
    assert info["smooth_profile"]["dropped"] and "post check" in info["smooth_profile"]["reason"]


def test_a_path_whose_rows_compas_fab_refuses_falls_back_to_the_found_path_split_where_it_is_free(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.smoothed = path_between(wiring.start, wiring.picked, rows=3)
    wiring.colliding = [np.full(12, 0.65)]  # the smoothed path's middle row

    def densified(path_poses, path_confs, *, profile_out, **_kwargs):
        """The smoothed path as it is; the found path split into six rows, none at 0.65."""
        profile_out.update(split=1, kept=len(path_confs), added=2)
        return (path_poses, path_confs) if len(path_confs) == 3 else path_between(wiring.start, wiring.picked, 6)

    monkeypatch.setattr(smooth, "densify_dual_arm_path", densified)
    confs, info = wiring.plan(pinned=True, densify_step=0.1)
    assert len(confs) == 6 and info["post_check"]["fallback"] == {"used": "search, densified", "failed": []}
    assert "dropped" not in info["densify_profile"] and info["smooth_profile"]["dropped"]
    # The found path collides between its rows (the fast check, densely): the plan fails after all.
    high = lambda conf, *args: conf[1] > 2.0  # noqa: E731
    high.explain = lambda conf: [("bar", "post")]
    monkeypatch.setattr(api, "_search_collision_fn", lambda *args: high)
    monkeypatch.setattr(smooth, "densify_dual_arm_path", lambda poses, confs, *, profile_out, **_kwargs: (
        profile_out.update(split=0, kept=len(confs), added=0) or (poses, confs)))
    wiring.found[1][1][1] = 3.0
    confs, info = wiring.plan(pinned=True, densify_step=0.1, dense_check_step_deg=1.0)
    assert confs is None and info["failure_reason"] == "post_path_collision"
    assert info["post_check"]["fallback"] == {"used": None, "failed": ["search, densified", "search"]}


def test_search_margins_reach_the_fast_check_only_and_the_default_is_contact(monkeypatch):
    """The margins a caller gives go to the search's fast check, as given; without them it is asked for none. The
    roadmap and the stages without full collision refuse them."""
    wiring = Wiring(monkeypatch)
    free = lambda conf, *args: False  # noqa: E731
    free.explain = lambda conf: []
    asked = []
    monkeypatch.setattr(api, "_search_collision_fn", lambda *args: asked.append(args[3:]) or free)
    margins = {"margin": 0.01, "pair_margins": {frozenset(("bar", "floor")): 0.05}}
    confs, info = wiring.plan(pinned=True, search_margins=margins)
    assert confs is not None and asked == [(margins,)] and info["search_margins"] is True
    # The search, and so every step after it, runs on that check.
    assert wiring.asked["joint_collision_fn"] is free
    confs, info = wiring.plan(pinned=True)
    assert confs is not None and asked[1] == (None,) and info["search_margins"] is False
    for refused in ({"backend": "prm"}, {"stage": 2}):
        with pytest.raises(ValueError, match="search_margins"):
            wiring.plan(pinned=True, search_margins=margins, **refused)


def test_the_compas_fab_check_leaves_the_state_it_was_given_unchanged():
    template = RobotCellState(Frame.worldXY(), Configuration.from_revolute_values([0.5] * 12, joint_names=NAMES),
                              {}, {})
    seen = []
    planner = SimpleNamespace(
        check_collision=lambda state, options: seen.append(list(state.robot_configuration.joint_values)))
    collides = api._build_cfab_collision_fn(planner, template, NAMES)
    for value in (0.1, 0.9):
        assert not collides(np.full(12, value))
    assert seen == [[0.1] * 12, [0.9] * 12]
    assert list(template.robot_configuration.joint_values) == [0.5] * 12


def test_the_compas_fab_check_hands_over_one_state_that_compas_fab_does_not_copy_again():
    template = RobotCellState(Frame.worldXY(), Configuration.from_revolute_values([0.5] * 12, joint_names=NAMES),
                              {}, {})
    handed = []
    planner = SimpleNamespace(check_collision=lambda state, options: handed.append(state))
    collides = api._build_cfab_collision_fn(planner, template, NAMES)
    assert not collides(np.full(12, 0.1)) and not collides(np.full(12, 0.9))
    # compas_fab calls ``copy`` on the state of every check: it gets the same private state back, at the new joints.
    assert handed[0] is handed[1] is handed[0].copy() and handed[0] is not template
    assert list(handed[0].robot_configuration.joint_values) == [0.9] * 12
    assert template.copy() is not template


def cancelling_checks(monkeypatch, abort: threading.Event, at: int) -> list:
    """Hand the plan collision checks that set ``abort`` in their call number ``at`` (0: never); returns the list
    each check that ran is noted in, True for one that ran with the flag already set."""
    ran = []

    def check(conf, *args):
        ran.append(abort.is_set())
        if len(ran) == at:
            abort.set()
        return False

    check.explain = lambda conf: [("bar", "mate")]
    monkeypatch.setattr(api, "_build_cfab_collision_fn", lambda *args: check)
    monkeypatch.setattr(api, "_search_collision_fn", lambda *args: check)
    return ran


def test_a_plan_cancelled_at_any_check_after_the_search_runs_no_further_check_and_answers_cancelled(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.smoothed = path_between(wiring.start, wiring.picked, rows=3)  # so the post check runs too
    steps = {"dense_check_step_deg": 1.0, "strict_contacts": True}
    # Not cancelled: the final check, the dense check and the post check all run, and the flag changes nothing.
    ran = cancelling_checks(monkeypatch, threading.Event(), at=0)
    confs, info = wiring.plan(pinned=True, abort=threading.Event(), **steps)
    total = len(ran)
    assert confs is not None and info["dense_check"]["ok"] and info["post_check"]["ok"] and total > 20
    for at in range(1, total):
        abort = threading.Event()
        ran = cancelling_checks(monkeypatch, abort, at)
        confs, info = wiring.plan(pinned=True, abort=abort, **steps)
        # ! "cancelled" also from the strict contacts' plan: never explained as the pending mate at the goal.
        assert confs is None and info["failure_reason"] == "cancelled", at
        assert len(ran) == at and not any(ran), at


def test_a_plan_cancelled_during_the_search_or_between_two_steps_answers_cancelled(monkeypatch):
    wiring = Wiring(monkeypatch)
    abort = threading.Event()
    found = wiring.birrt

    def search(**asked):
        # The search is handed the flag, and checks that look at it.
        assert asked["abort"] is abort
        abort.set()
        asked["joint_collision_fn"](wiring.start)
        return found(**asked)

    monkeypatch.setattr(core, "plan_pose_birrt", search)
    confs, info = wiring.plan(pinned=True, abort=abort)
    assert confs is None and info == {"failure_reason": "cancelled"}

    # Set by the smoothing's last row: the next step does not start.
    abort = threading.Event()
    monkeypatch.setattr(core, "plan_pose_birrt", found)
    monkeypatch.setattr(smooth, "smooth_dual_arm_pose_path",
                        lambda *, path_poses, path_confs, **_kwargs: (abort.set(), (path_poses, path_confs))[1])
    rounded = []
    monkeypatch.setattr(api, "_round_corners", lambda *args: rounded.append(1))
    confs, info = wiring.plan(pinned=True, abort=abort, round_corners={})
    assert confs is None and info["failure_reason"] == "cancelled" and not rounded


def free_plan(monkeypatch, wiring: Wiring, abort: threading.Event, **options):
    """``plan_free_dual_arm`` from ``wiring``'s start to its picked joints, its search a stand-in that checks the
    start five times and finds the straight line."""
    for name in ("set_joint_positions", "get_sample_fn", "get_distance_fn", "get_extend_fn"):
        monkeypatch.setattr(pp, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(pp, "solve_motion_plan", lambda start, goal, distance_fn, sample_fn, extend_fn, collision_fn,
                        **kwargs: [collision_fn(start) for _ in range(5)] and [start, goal])
    return api.plan_free_dual_arm(wiring.planner, wiring.state, wiring.picked, abort=abort, **options)


def test_a_free_plan_cancelled_during_its_search_answers_cancelled_and_keeps_its_settings(monkeypatch):
    wiring = Wiring(monkeypatch)
    abort = threading.Event()
    # The start and the goal are checked first, then the search sets the flag in its first check.
    ran = cancelling_checks(monkeypatch, abort, at=3)
    path, info = free_plan(monkeypatch, wiring, abort, max_time=7.0, joint_resolution=0.02)
    assert path is None and info["failure_reason"] == "cancelled"
    assert (info["max_time"], info["joint_resolution"], info["search_margins"]) == (7.0, 0.02, False)
    assert len(ran) == 3 and not any(ran)
    # Not cancelled: the path.
    cancelling_checks(monkeypatch, threading.Event(), at=0)
    path, info = free_plan(monkeypatch, wiring, threading.Event())
    assert path is not None and "failure_reason" not in info


def test_a_free_plan_whose_flag_is_set_before_it_starts_checks_nothing_and_answers_cancelled(monkeypatch):
    wiring = Wiring(monkeypatch)
    abort = threading.Event()
    abort.set()
    ran = cancelling_checks(monkeypatch, abort, at=0)
    path, info = free_plan(monkeypatch, wiring, abort)
    assert path is None and info["failure_reason"] == "cancelled" and ran == []


def test_each_step_after_the_search_says_that_it_starts(monkeypatch):
    wiring = Wiring(monkeypatch)
    wiring.smoothed = path_between(wiring.start, wiring.picked, rows=3)
    lines = []
    monkeypatch.setattr(core.logger, "info", lines.append)
    assert wiring.plan(pinned=True, dense_check_step_deg=1.0)[0] is not None
    assert lines == ["held plan: path of 4 rows found (connected); final check of its rows",
                     "held plan: smoothing 4 rows", "held plan: dense check between 3 rows, every 1 deg",
                     "held plan: post check of 3 rows"]
