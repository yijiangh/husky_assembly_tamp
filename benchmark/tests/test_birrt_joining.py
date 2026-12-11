"""Checks for how the bar-space BiRRT joins its two trees into one joint path (``core.plan_pose_birrt``).

No robot: the dual-arm IK is replaced by a stand-in with two solutions per bar pose. Its joints are the bar's position
times SCALE, and one joint that is +OFFSET or -OFFSET (the two solutions), the nearer to the seed winning.
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_birrt_joining.py -q
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from husky_assembly_tamp.motion_planner.cancel import PlanningCancelled, stopping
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
        goal_conf=goal_conf, goal_sample_prob=options.pop("goal_sample_prob", 1.0), position_res=0.01,
        rotation_res=0.025, random_seed=0,
        max_iterations=options.pop("max_iterations", 4), max_attempts=options.pop("max_attempts", 1),
        enable_ik=True, ik_context=context,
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
    # Where the trees met their joints were on the two solutions, not whole turns apart.
    assert profile["extend_stop_reasons"]["seam_other_solution"] >= 1
    assert "seam_whole_turns" not in profile["extend_stop_reasons"]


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
    # Each time the trees met with their joints a whole turn apart.
    assert profile["extend_stop_reasons"]["seam_whole_turns"] == core.GOAL_WHOLE_TURN_MISSES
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


# -----------------------------------------------------------------------------
# * A stuck tree: the other tree's turns, local growth out of a pocket, a kept goal tree
# -----------------------------------------------------------------------------


def behind_a_plate(conf) -> bool:
    """A plate 10 cm in front of the goal, 20 cm wide and high: no straight walk between the two roots passes."""
    x, y, z = np.asarray(conf[:3]) / SCALE
    return 0.85 < x < 0.9 and abs(y) < 0.1 and abs(z - 1.0) < 0.1


def in_a_box(conf) -> bool:
    """Everything farther than 3 cm from the goal collides: the goal tree cannot grow."""
    return 0.03 < np.linalg.norm(np.asarray(conf[:3]) / SCALE - np.asarray(GOAL[0])) < 0.3


def sampler(drawn: list):
    """A ``sample_fn`` of bar poses in a box around the two roots, each kept in ``drawn``."""
    def sample(rng):
        drawn.append(((float(rng.uniform(-0.5, 1.5)), float(rng.uniform(-1.0, 1.0)), float(rng.uniform(0.0, 2.0))),
                      IDENTITY))
        return drawn[-1]
    return sample


def test_a_stuck_goal_tree_is_grown_locally_out_of_its_pocket(monkeypatch):
    start_conf, goal_conf = joints_of(START, -1), joints_of(GOAL, -1)
    poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, collides=behind_a_plate, max_iterations=400)
    grown = profile["local_growth"]
    assert grown["out"] and grown["nodes"] > 0 and grown["reach_m"] >= core.LOCAL_REACH_M
    assert poses is not None and not any(behind_a_plate(conf) for conf in confs)
    assert_joined(confs, start_conf, goal_conf)


def test_a_search_that_is_not_stuck_draws_as_it_did_without_local_growth(monkeypatch):
    start_conf, goal_conf = joints_of(START, -1), joints_of(GOAL, -1)
    runs = []
    for stuck_walks in (core.STUCK_WALKS, 10 ** 9):  # the second: no tree is ever stuck
        monkeypatch.setattr(core, "STUCK_WALKS", stuck_walks)
        drawn = []
        poses, confs, profile = plan(monkeypatch, start_conf, goal_conf, collides=behind_a_plate,
                                     max_iterations=400, goal_sample_prob=0.2, sample_fn=sampler(drawn))
        # Neither tree has ``STUCK_WALKS`` walks in a row that add no node: no step is handed to the other tree.
        assert poses is not None and profile["local_growth"] is None and profile["stuck_flips"] == 0
        runs.append((drawn, np.asarray(confs)))
    assert runs[0][0] == runs[1][0] and np.array_equal(runs[0][1], runs[1][1])


def test_a_stuck_tree_leaves_the_other_tree_every_second_step(monkeypatch):
    monkeypatch.setattr(core, "LOCAL_ROWS_PER_S", 1.0)  # 30 rows in the search's 30 s
    poses, _confs, profile = plan(monkeypatch, joints_of(START, -1), joints_of(GOAL, -1), collides=in_a_box,
                                  max_iterations=200, goal_sample_prob=0.2, sample_fn=sampler([]))
    grown = profile["local_growth"]
    assert poses is None and 30 <= grown["walks"] + grown["nodes"] < 30 + core.LOCAL_STEPS and not grown["out"]
    start_tree, goal_tree = (len(profile[tree]["points"]) for tree in ("tree_a", "tree_b"))
    # Grown only while it is the smaller tree, the start tree would stay about as small as the goal's.
    assert start_tree > 10 * goal_tree
    assert profile["stuck_flips"] > 50


def test_a_kept_goal_tree_is_grown_on_from_on_the_new_goals_whole_turns(monkeypatch):
    monkeypatch.setattr(core, "joint_limits", lambda arm: [(-7.0, 7.0)] * 6)
    turn = 2.0 * np.pi
    kept = {"points": [[1.0, 0.0, 1.0], [0.9, 0.0, 1.0], [0.8, 0.0, 1.0], [0.9, 0.1, 1.0]],
            "quaternions": [list(IDENTITY)] * 4, "edges": [[0, 1], [1, 2], [0, 3]],
            # The second node is 1 rad from a limit on the first joint: a whole turn more leaves the limits.
            "confs": [[0.0] * 12, [0.1] + [0.0] * 11, [0.2] * 12, [0.3] * 12]}
    kept["confs"][1][0] = 6.0

    def tree_on(root_conf):
        root = core.TreeNode((GOAL[0], IDENTITY))
        nodes, confs, vectors = [root], {id(root): np.asarray(root_conf, dtype=float)}, {}
        core.add_kept_tree(nodes, confs, vectors, kept, core.get_bar_feature_points())
        return nodes, confs, vectors

    nodes, confs, vectors = tree_on([0.0, turn] + [0.0] * 10)
    assert [node.config[0] for node in nodes] == [tuple(point) for point in kept["points"]]
    assert nodes[2].parent is nodes[1] and nodes[3].parent is nodes[0]
    assert np.allclose(confs[id(nodes[2])], [0.2, 0.2 + turn] + [0.2] * 10) and len(vectors) == 3
    # A whole turn more on the first joint: the second node is outside the limits, and the third hangs on it.
    nodes, confs, _vectors = tree_on([turn] + [0.0] * 11)
    assert [node.config[0] for node in nodes] == [GOAL[0], (0.9, 0.1, 1.0)]
    # Another posture at the root: nothing is taken over.
    assert len(tree_on([0.5] + [0.0] * 11)[0]) == 1


def test_a_tree_already_far_from_its_root_is_not_grown_locally():
    root = core.TreeNode((GOAL[0], IDENTITY))
    far = core.TreeNode(((GOAL[0][0] - core.LOCAL_REACH_M, 0.0, 1.0), IDENTITY), parent=root)
    walked = []
    grown = core.grow_locally([root, far], np.random.default_rng(0), lambda *walk: walked.append(walk),
                              core.get_bar_feature_points(), 0.01, 0.025, max_rows=100)
    assert grown == {"walks": 0, "nodes": 0, "reach_m": pytest.approx(core.LOCAL_REACH_M), "out": True,
                     "complete": True}
    assert not walked


def test_local_growth_ends_by_its_rows_and_the_kept_tree_is_the_tree_as_it_left_it(monkeypatch):
    monkeypatch.setattr(core, "LOCAL_ROWS_PER_S", 2.0)  # 60 rows in the search's 30 s
    trees = []
    # The search goes on for longer after the growth, with a time limit a part of a second longer: the kept tree
    # is the same.
    for steps, limit in ((200, 30.0), (300, 30.9)):
        _poses, _confs, profile = plan(monkeypatch, joints_of(START, -1), joints_of(GOAL, -1), collides=in_a_box,
                                       max_iterations=steps, max_time=limit, goal_sample_prob=0.2,
                                       sample_fn=sampler([]))
        grown = profile["local_growth"]
        assert grown["complete"] and 60 <= grown["walks"] + grown["nodes"] < 60 + core.LOCAL_STEPS
        trees.append(profile["local_tree"])
    assert trees[0] == trees[1] and len(trees[0]["points"]) > grown["nodes"]


def test_local_growth_cut_by_the_time_limit_says_so_and_its_tree_is_not_kept(monkeypatch):
    clock = iter(range(10 ** 6))
    monkeypatch.setattr(core.time, "time", lambda: float(next(clock)))
    root = core.TreeNode((GOAL[0], IDENTITY))
    grown = core.grow_locally([root], np.random.default_rng(0), lambda *walk: None, core.get_bar_feature_points(),
                              0.01, 0.025, max_rows=100, deadline=5.0)
    assert grown["walks"] == 5 and not grown["complete"]
    # In a search: the time limit ends the growth before its rows are through.
    monkeypatch.setattr(core, "LOCAL_ROWS_PER_S", 1000.0)
    _poses, _confs, profile = plan(monkeypatch, joints_of(START, -1), joints_of(GOAL, -1), collides=in_a_box,
                                   max_iterations=10 ** 6, max_time=40.0, goal_sample_prob=0.2,
                                   sample_fn=sampler([]))
    assert profile["local_growth"]["complete"] is False and profile["local_tree"] is None


def test_a_time_limit_under_a_second_gives_no_local_rows_and_says_the_growth_was_cut(monkeypatch):
    monkeypatch.setattr(core.time, "time", lambda: 0.0)  # the clock stands still: the steps end the search
    _poses, _confs, profile = plan(monkeypatch, joints_of(START, -1), joints_of(GOAL, -1), collides=in_a_box,
                                   max_iterations=200, max_time=0.5, goal_sample_prob=0.2, sample_fn=sampler([]))
    grown = profile["local_growth"]
    assert grown["walks"] == 0 and grown["complete"] is False and profile["local_tree"] is None


def test_a_local_walk_is_a_dozen_rows_that_move_the_bars_ends_two_position_steps_at_most():
    rng, step = np.random.default_rng(0), 0.01
    turn_step = step / core.BAR_LENGTH  # as the search walks locally: half the angle a row turns the bar by
    ends = [np.array([0.0, 0.0, sign * 0.5 * core.BAR_LENGTH]) for sign in (-1.0, 1.0)]
    for _ in range(50):
        rows = core.interpolate_bar_poses(START, core.local_target(rng, START, step, turn_step), step, turn_step)
        assert core.LOCAL_STEPS <= len(rows) - 1 <= core.LOCAL_STEPS + 1
        for before, after in zip(rows, rows[1:]):
            moved = [np.linalg.norm(np.subtract(core.pp.multiply(after, (end, IDENTITY))[0],
                                                core.pp.multiply(before, (end, IDENTITY))[0])) for end in ends]
            # A shift moves them a step; a turn about a point on the bar, up to 0.95 bar lengths from an end, two.
            assert max(moved) <= 2.0 * step + 1e-9


def test_a_search_whose_abort_flag_is_set_ends_at_its_next_check_or_step(monkeypatch):
    start, goal = joints_of(START, -1), joints_of(GOAL, -1)
    # Set by the search's own check number 5: no check runs after it.
    abort, ran = threading.Event(), []

    def collides(conf) -> bool:
        ran.append(1)
        if len(ran) == 5:
            abort.set()
        return False

    with pytest.raises(PlanningCancelled):
        plan(monkeypatch, start, goal, collides=stopping(collides, abort), abort=abort)
    assert len(ran) == 5
    # Set before a step that would check nothing: the search still ends there.
    with pytest.raises(PlanningCancelled):
        plan(monkeypatch, start, goal, abort=abort)
    # Without a flag the same search finds its path.
    assert plan(monkeypatch, start, goal, collides=collides)[1] is not None
