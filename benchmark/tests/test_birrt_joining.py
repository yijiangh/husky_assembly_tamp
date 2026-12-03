"""Checks for how the bar-space BiRRT joins its two trees into one joint path (``core.plan_pose_birrt``).

No robot: the dual-arm IK is replaced by a stand-in with two solutions per bar pose. Its joints are the bar's position
times SCALE, and one joint that is +OFFSET or -OFFSET (the two solutions), the nearer to the seed winning.
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_birrt_joining.py -q
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt import core

IDENTITY = (0.0, 0.0, 0.0, 1.0)
START, GOAL = ((0.0, 0.0, 1.0), IDENTITY), ((1.0, 0.0, 1.0), IDENTITY)
SCALE, OFFSET, BRANCH = 1.0, 1.0, 3
GATE = core.DEFAULT_JOINT_CONTINUITY_THRESHOLD_RAD


def joints_of(pose, solution: int, spread=lambda x: 1.0) -> np.ndarray:
    """The stand-in's joints at a bar pose on solution -1 or +1; ``spread`` scales how far apart the two are."""
    conf = np.zeros(12)
    conf[:3] = SCALE * np.asarray(pose[0], dtype=float)
    conf[BRANCH] = solution * OFFSET * spread(float(pose[0][0]))
    return conf


def fake_ik(spread=lambda x: 1.0):
    """Stands in for ``solve_dual_arm_pose_ik``: of the two solutions the nearer to the seed, -1 on a tie."""
    def solve(*, bar_pose, seed_conf, **_kwargs):
        return min((joints_of(bar_pose, solution, spread) for solution in (-1, 1)),
                   key=lambda conf: abs(conf[BRANCH] - seed_conf[BRANCH]))
    return solve


def plan(monkeypatch, start_conf, goal_conf, spread=lambda x: 1.0, collides=None, ik=None, **options):
    """One search straight between the two poses (each tree always aims at the other's root); ``ik`` replaces the
    stand-in IK."""
    monkeypatch.setattr(core, "solve_dual_arm_pose_ik", ik or fake_ik(spread))
    profile = {}
    context = dict.fromkeys(("robot", "arm_joints", "tool_link_left", "tool_link_right", "grasp_bar_from_left",
                             "grasp_bar_from_right"))
    poses, confs = core.plan_pose_birrt(
        robot=0, bar_body=0, obstacle_bodies=[], start_pose=START, goal_pose=GOAL, start_conf=start_conf,
        goal_conf=goal_conf, goal_sample_prob=1.0, position_res=0.01, rotation_res=0.025, random_seed=0,
        max_iterations=4, max_attempts=options.pop("max_attempts", 1), enable_ik=True, ik_context=context,
        joint_collision_fn=collides,
        joint_continuity_threshold_rad=GATE, use_draw=False, debug_tree_out=profile, **options)
    return poses, confs, profile


def assert_joined(confs, start_conf, goal_conf):
    """The path runs from the start's joints to the goal's, every step inside the gate."""
    assert np.allclose(confs[0], start_conf) and np.allclose(confs[-1], goal_conf)
    assert np.max(np.abs(np.diff(np.asarray(confs), axis=0))) <= GATE


def test_a_path_that_would_end_on_another_goal_posture_is_refused(monkeypatch):
    # * The ends are on different solutions everywhere: the start's side reaches the goal pose on its own solution,
    # * a whole OFFSET * 2 from the goal joints asked for.
    poses, confs, profile = plan(monkeypatch, joints_of(START, -1), joints_of(GOAL, 1))
    assert poses is None and confs is None
    assert profile["extend_stop_reasons"]["stitch_goal_mismatch"] >= 1
    assert profile["extend_stop_reasons"]["stitch_endpoint_mismatch"] >= 1


def test_the_goal_side_is_kept_when_the_start_side_can_be_solved_again_from_the_seam(monkeypatch):
    # * The two solutions are one at the start and part over the first 40 cm. The start's tree takes solution -1,
    # * which collides past x = 0.6; the goal's tree, on +1, comes to meet it there.
    spread = lambda x: float(np.clip((x - 0.2) / 0.2, 0.0, 1.0))  # noqa: E731
    start_conf, goal_conf = joints_of(START, 1, spread), joints_of(GOAL, 1, spread)
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, spread,
                                 collides=lambda conf: conf[BRANCH] < 0.0 and conf[0] > 0.6 * SCALE)
    assert poses is not None and len(poses) == len(confs) == 101
    assert_joined(confs, start_conf, goal_conf)
    # The seam is mid-way: the backward walk started from the goal tree's joints there, not from the goal's.
    assert profile["extend_stop_reasons"]["stitch_collision"] == 1
    assert "stitch_continuity_fail" not in profile["extend_stop_reasons"]
    assert all(conf[BRANCH] >= 0.0 for conf in confs)


def test_a_goal_side_solved_again_off_the_goal_joints_falls_back_to_the_goal_tree(monkeypatch):
    # * As above without the collision: the start's tree walks to the goal pose on solution -1. That path is
    # * refused, and the start side is solved again from the goal's joints.
    spread = lambda x: float(np.clip((x - 0.2) / 0.2, 0.0, 1.0))  # noqa: E731
    start_conf, goal_conf = joints_of(START, 1, spread), joints_of(GOAL, 1, spread)
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, spread)
    assert poses is not None
    assert_joined(confs, start_conf, goal_conf)
    assert profile["extend_stop_reasons"]["stitch_goal_mismatch"] == 1


def test_a_goal_given_as_poses_may_be_reached_a_whole_turn_away(monkeypatch):
    # * The goal joints sit a whole turn off where the start's side arrives (joint 5 does not depend on the pose).
    start_conf, goal_conf = joints_of(START, -1), joints_of(GOAL, -1)
    goal_conf[5] = 2.0 * np.pi
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf)
    assert poses is None and profile["extend_stop_reasons"]["stitch_goal_mismatch"] >= 1
    assert profile["outcome"] == "max_iterations" and "arrives_on" not in profile  # one arrival is not enough
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, goal_turns_free=True)
    assert poses is not None and np.allclose(confs[-1], joints_of(GOAL, -1))
    assert "stitch_goal_mismatch" not in profile["extend_stop_reasons"]
    # Another posture stays refused, whole turns or not.
    poses, confs, profile = plan(monkeypatch, start_conf, joints_of(GOAL, 1), goal_turns_free=True)
    assert poses is None and profile["extend_stop_reasons"]["stitch_goal_mismatch"] >= 1


def test_pinned_goal_joints_whole_turns_off_stop_the_search_with_the_joints_arrived_on(monkeypatch):
    start_conf, goal_conf = joints_of(START, -1), joints_of(GOAL, -1)
    goal_conf[5] = 2.0 * np.pi
    # * Every attempt's one connection arrives a whole turn off: the search stops with the third of its ten.
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, max_attempts=10)
    assert poses is None and profile["outcome"] == "goal_on_other_whole_turns"
    assert profile["extend_stop_reasons"]["stitch_goal_mismatch"] == core.GOAL_WHOLE_TURN_MISSES
    assert np.allclose(profile["arrives_on"], joints_of(GOAL, -1))
    # Another posture at the goal pose is no whole turn off: that search runs on to its end.
    poses, confs, profile = plan(monkeypatch, start_conf, joints_of(GOAL, 1), max_attempts=10)
    assert poses is None and profile["outcome"] == "max_iterations" and "arrives_on" not in profile
    assert profile["extend_stop_reasons"]["stitch_goal_mismatch"] >= 10


def test_the_whole_turn_stop_counts_each_set_of_turns_on_its_own(monkeypatch):
    # * Attempts alternate between arriving one whole turn under the goal's joint 5 and one over: the third arrival
    # * on the same turns, the fifth in all, stops the search, with the joints of those turns.
    turns = iter([0.0, 2.0] * 5)
    attempt = {"turns": 0.0}
    recorder = SimpleNamespace(reset=lambda: attempt.update(turns=next(turns)), add=lambda *args, **kwargs: None,
                               export=lambda *args: None)

    def solve(*, bar_pose, seed_conf, **_kwargs):
        conf = fake_ik()(bar_pose=bar_pose, seed_conf=seed_conf)
        conf[5] = attempt["turns"] * 2.0 * np.pi * float(bar_pose[0][0])  # 0 at the start, the turns at the goal
        return conf

    start_conf, goal_conf = joints_of(START, -1), joints_of(GOAL, -1)
    goal_conf[5] = 2.0 * np.pi
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, max_attempts=10, ik=solve,
                                 recorder=recorder)
    assert poses is None and profile["outcome"] == "goal_on_other_whole_turns"
    assert profile["extend_stop_reasons"]["stitch_goal_mismatch"] == 2 * core.GOAL_WHOLE_TURN_MISSES - 1
    assert np.allclose(profile["arrives_on"], joints_of(GOAL, -1))
