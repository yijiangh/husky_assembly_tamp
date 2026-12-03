"""Checks for what the bar-space search asks at each waypoint: the warm-started IK step and the collision checks.

No robot: the arm's own solver answers in its base frame; the walk's IK is a stand-in.
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_birrt_checks.py -q
"""
from __future__ import annotations

import numpy as np
import pytest
from pybullet_planning.motion_planners.rrt import TreeNode

from husky_assembly_tamp.keyframe import ssik_inprocess
from husky_assembly_tamp.motion_planner import ik_labels, ssik_ik
from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt import core

IDENTITY = (0.0, 0.0, 0.0, 1.0)


@pytest.fixture
def in_base_frame(monkeypatch):
    """``ssik_arm_step`` and ``ssik_arm_branches`` without PyBullet: the target is already in the arm's base frame."""
    monkeypatch.setattr(ssik_ik, "verify_ssik_joint_order", lambda *args, **kwargs: None)
    monkeypatch.setattr(ssik_ik, "target_in_arm_base", lambda robot, arm, target: target)


@pytest.mark.parametrize("arm", ("left", "right"))
def test_a_warm_step_is_the_nearest_branch_on_the_seeds_solution(in_base_frame, arm):
    rng = np.random.default_rng(7)
    limits = np.asarray(ssik_inprocess.joint_limits(arm))
    warm_steps = 0
    for _ in range(40):
        q = rng.uniform(np.maximum(limits[:, 0], -2.5), np.minimum(limits[:, 1], 2.5))
        for _ in range(10):
            target = ssik_inprocess.fk(arm, q + rng.uniform(-0.03, 0.03, 6))
            nearest = ssik_ik.ssik_arm_branches(0, arm, target, q, allow_rescue=False)[0]
            warm = ssik_ik.ssik_arm_step(0, arm, target, q)
            if warm is not None:
                warm_steps += 1
                assert np.allclose(warm, nearest, atol=1e-6)
                assert ik_labels.arm_label(arm, warm).same_solution(ik_labels.arm_label(arm, q))
            q = nearest
    assert warm_steps > 300


def test_a_warm_step_is_refused_where_it_is_not_safe(in_base_frame):
    q = np.array([0.3, -1.2, 1.4, -0.5, 1.0, 0.2])
    assert ssik_ik.ssik_arm_step(0, "left", ssik_inprocess.fk("left", q + 0.01), q) is not None
    # A joint move over WARM_STEP_RAD.
    far = q + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.15])
    assert ssik_ik.ssik_arm_step(0, "left", ssik_inprocess.fk("left", far), q) is None
    # Beside a straight wrist, and across it (wrist_2 leaves its half turn).
    straight = q.copy()
    straight[4] = 0.004
    assert ssik_ik.ssik_arm_step(0, "left", ssik_inprocess.fk("left", straight + 0.001), straight) is None
    across = straight.copy()
    across[4] = -0.004
    assert ssik_ik.ssik_arm_step(0, "left", ssik_inprocess.fk("left", across), straight) is None
    # Outside the joint limits.
    upper = ssik_inprocess.joint_limits("left")[3][1]
    edge = q.copy()
    edge[3] = upper - 0.005
    past = edge.copy()
    past[3] = upper + 0.005
    assert ssik_ik.ssik_arm_step(0, "left", ssik_inprocess.fk("left", past), edge) is None


def walk(monkeypatch, joint_collision_fn, enable_ik=True):
    """One ``extend_toward`` of 10 cm along x with a stand-in IK; returns the bar-only check's calls and the result."""
    monkeypatch.setattr(core, "solve_dual_arm_pose_ik",
                        lambda *, bar_pose, **_kwargs: np.concatenate([np.asarray(bar_pose[0], float), np.zeros(9)]))
    root = TreeNode(((0.0, 0.0, 1.0), IDENTITY))
    bar_only = []
    result = core.extend_toward(
        nodes=[root], source=root, target_pose=((0.1, 0.0, 1.0), IDENTITY),
        collision_fn=lambda pose: bar_only.append(pose) or False, joint_collision_fn=joint_collision_fn,
        draw_color=(0, 0, 0, 0), use_draw=False, position_res=0.01, rotation_res=0.025, dist_metric="feature",
        feature_points=core.get_bar_feature_points(), feature_vecs={}, enable_ik=enable_ik,
        node_confs={id(root): np.concatenate([[0.0, 0.0, 1.0], np.zeros(9)])},
        ik_context=dict.fromkeys(("robot", "arm_joints", "tool_link_left", "tool_link_right", "grasp_bar_from_left",
                                  "grasp_bar_from_right")),
        joint_continuity_threshold_rad=core.DEFAULT_JOINT_CONTINUITY_THRESHOLD_RAD)
    return bar_only, result


def test_the_bar_is_not_checked_alone_where_the_joint_check_ran(monkeypatch):
    asked = []
    bar_only, (_last, reached, reason) = walk(monkeypatch, lambda conf: asked.append(conf) or False)
    assert reached and reason == "reached" and len(asked) == 10 and bar_only == []
    # Without a joint check (stage 2) and without IK (stage 1) the bar-only check is all there is.
    assert len(walk(monkeypatch, None)[0]) == 10
    assert len(walk(monkeypatch, None, enable_ik=False)[0]) == 10


def test_the_two_ends_are_also_asked_of_the_full_check(monkeypatch):
    start, goal = np.zeros(12), np.ones(12)
    for colliding, outcome in ((start, "start_in_collision"), (goal, "goal_in_collision")):
        profile = {}
        poses, confs = core.plan_pose_birrt(
            robot=0, bar_body=0, obstacle_bodies=[], start_pose=((0.0, 0.0, 1.0), IDENTITY),
            goal_pose=((0.1, 0.0, 1.0), IDENTITY), start_conf=start, goal_conf=goal, enable_ik=True, ik_context={},
            joint_collision_fn=lambda conf: False,
            endpoint_collision_fn=lambda conf, colliding=colliding: np.array_equal(conf, colliding),
            use_draw=False, debug_tree_out=profile)
        assert poses is None and confs is None and profile["outcome"] == outcome
