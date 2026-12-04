"""Checks that bar poses are interpolated along the short arc whatever their quaternions' signs
(``core.interpolate_bar_poses`` and what walks it).

No robot. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_pose_interpolation.py -q
"""
from __future__ import annotations

import numpy as np
import pybullet_planning as pp
import pytest
from pybullet_planning.motion_planners.rrt import TreeNode

from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt import core, smooth

START = ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
#: 0.2 rad about z and 3 cm along x from START: four steps of 0.025 rad, the resolution being half the angle turned.
TURNED = ((0.03, 0.0, 1.0), tuple(pp.quat_from_euler(pp.Euler(yaw=0.2))))
FLIPPED = (TURNED[0], tuple(-v for v in TURNED[1]))


def test_a_flipped_sign_gives_the_same_poses():
    plain = core.interpolate_bar_poses(START, TURNED, 0.01, 0.025)
    flipped = core.interpolate_bar_poses(START, FLIPPED, 0.01, 0.025)
    assert len(plain) == len(flipped) == 5  # pybullet_planning alone: 123 for the flipped sign
    for a, b in zip(plain, flipped):
        assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1], atol=1e-7)
    # The last pose is the target, on the first pose's side; a target already there is handed back as it is.
    assert plain[-1] is TURNED and np.allclose(flipped[-1][1], TURNED[1])
    assert flipped[-1][0] is FLIPPED[0] and isinstance(flipped[-1][1], tuple)
    assert len(list(pp.interpolate_poses(START, FLIPPED, 0.01, 0.025))) > 100


def test_the_search_walks_a_flipped_target_in_as_many_steps():
    def nodes_added(target):
        root = TreeNode(START)
        nodes = [root]
        _last, reached, _reason = core.extend_toward(
            nodes=nodes, source=root, target_pose=target, collision_fn=lambda pose: False, joint_collision_fn=None,
            draw_color=(0, 0, 0, 0), use_draw=False, position_res=0.01, rotation_res=0.025, dist_metric="feature",
            feature_points=core.get_bar_feature_points(), feature_vecs={})
        assert reached
        return len(nodes) - 1
    assert nodes_added(TURNED) == nodes_added(FLIPPED) == 4


def test_the_shortcut_of_the_smoothing_takes_the_short_arc(monkeypatch):
    # * Three poses with a detour in the middle, the last with a flipped sign: the one shortcut is 0 -> 2.
    poses = [START, ((0.0, 0.2, 1.0), START[1]), FLIPPED]
    out, _confs = smooth.smooth_dual_arm_pose_path(poses, None, scene={}, position_res=0.01, rotation_res=0.025,
                                                   max_smooth_iterations=1, random_seed=0)
    assert len(out) == 5


def test_the_smoothing_tries_a_shortcut_that_did_not_hold_once_while_the_path_stays_as_it_is():
    # * The one shortcut (0 -> 2) collides: of twenty draws only the first checks it, and the path comes back.
    poses, checked = [START, ((0.0, 0.2, 1.0), START[1]), FLIPPED], []
    out, _confs = smooth.smooth_dual_arm_pose_path(
        poses, None, scene={}, position_res=0.01, rotation_res=0.025, max_smooth_iterations=20, random_seed=0,
        pose_collision_fn=lambda pose: checked.append(pose) or True)
    assert out == poses and len(checked) == 1


def test_the_smoothing_ends_once_it_has_checked_its_limit_of_rows(monkeypatch):
    # * A zigzag of five poses, and a re-solve that checks every row it is handed and then gives up.
    poses = [((0.1 * index, 0.2 * (index % 2), 1.0), START[1]) for index in range(5)]
    confs, attempts = [np.zeros(12)] * 5, []

    def resolve(scene, pose_path, start_conf, joint_collision_fn, **_kwargs):
        attempts.append(sum(1 for _pose in pose_path if not joint_collision_fn(start_conf)))
        return None, "no_candidate"

    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", resolve)
    options = dict(scene={}, joint_collision_fn=lambda conf: False, position_res=0.01, rotation_res=0.025,
                   max_smooth_iterations=50, random_seed=0)
    smooth.smooth_dual_arm_pose_path(poses, confs, **options)
    several = len(attempts)
    attempts.clear()
    smooth.smooth_dual_arm_pose_path(poses, confs, max_rows=1, **options)
    # Without a limit every shortcut is tried; with one, the first try's rows already use it up.
    assert several > 1 and len(attempts) == 1 and attempts[0] > 1


def test_the_smoothing_without_a_time_limit_ends_after_its_draws_when_no_row_gets_checked(monkeypatch):
    # * Every re-solve fails before a row is checked (IK, say): the rows never reach their limit, the draws end it.
    poses = [((0.1 * index, 0.2 * (index % 2), 1.0), START[1]) for index in range(5)]
    attempts = []
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path",
                        lambda **kwargs: attempts.append(1) or (None, "ik_failed"))
    smooth.smooth_dual_arm_pose_path(poses, [np.zeros(12)] * 5, scene={}, joint_collision_fn=lambda conf: False,
                                     position_res=0.01, rotation_res=0.025, max_smooth_iterations=30,
                                     max_time=None, max_rows=250, random_seed=0)
    assert 0 < len(attempts) <= 30


def test_the_plain_pose_distance_ignores_the_sign():
    as_arrays = lambda pose: (np.asarray(pose[0]), pose[1])  # noqa: E731
    plain = core.pose_distance(as_arrays(START), as_arrays(TURNED), "plain", [])
    assert core.pose_distance(as_arrays(START), as_arrays(FLIPPED), "plain", []) == pytest.approx(plain)
    assert plain == pytest.approx(float(np.hypot(0.03, 0.1)))  # half the 0.2 rad turned
