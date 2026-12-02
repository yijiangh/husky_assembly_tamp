"""Checks for the densified rows of a held bar's path (``dual_arm_task_space_rrt.smooth.densify_dual_arm_path``).

No robot: the IK walk along the bar poses is replaced by a stand-in whose joints are the bar's position, scaled.
Run with::

    .venv/bin/python -m pytest benchmark/tests/test_densify.py -q
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt import smooth
from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt.smooth import DENSE_JOINT_STEP, densify_dual_arm_path

IDENTITY = (0.0, 0.0, 0.0, 1.0)
#: Radians of joint per metre of bar: a 1 cm step moves a joint 0.1 rad (5.7°), four times DENSE_JOINT_STEP.
SCALE = 10.0


def joints_of(pose) -> np.ndarray:
    """The stand-in IK: twelve joints, the first three the bar's position times SCALE."""
    return np.concatenate([SCALE * np.asarray(pose[0], dtype=float), np.zeros(9)])


def line(steps: int, step: float = 0.01):
    """A straight bar path along x, ``step`` metres a row, and its joints."""
    poses = [((k * step, 0.0, 1.0), IDENTITY) for k in range(steps + 1)]
    return poses, [joints_of(pose) for pose in poses]


class FakeWalk:
    """Stands in for ``reconstruct_joint_path_for_pose_path``: each pose's stand-in joints, or a failure."""

    def __init__(self, fails=lambda pose: False, shift=0.0):
        self.fails, self.shift, self.calls = fails, shift, 0

    def __call__(self, scene, poses, start_conf, joint_collision_fn=None, threshold=None, *args):
        self.calls += 1
        if any(self.fails(pose) for pose in poses[1:]):
            return None, "collision_at_waypoint_1"
        walked = [np.asarray(start_conf, dtype=float)] + [joints_of(pose) for pose in poses[1:]]
        walked[-1] = walked[-1] + self.shift
        return walked, None


def steps_of(confs) -> np.ndarray:
    """The largest joint move of each step."""
    return np.max(np.abs(np.diff(np.asarray(confs), axis=0)), axis=1)


def test_large_steps_are_split_and_the_given_rows_kept(monkeypatch):
    poses, confs = line(5)
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", FakeWalk())
    profile = {}
    out_poses, out_confs = densify_dual_arm_path(poses, confs, scene={}, profile_out=profile)
    assert len(out_poses) == len(out_confs) == 5 * 4 + 1
    assert np.max(steps_of(out_confs)) <= DENSE_JOINT_STEP + 1e-9
    assert all(any(np.array_equal(conf, out) for out in out_confs) for conf in confs)
    assert profile["split"] == 5 and profile["added"] == 15 and profile["kept"] == 0
    for pose, conf in zip(out_poses, out_confs):
        assert np.allclose(joints_of(pose), conf)


def test_small_steps_are_left_alone(monkeypatch):
    poses, confs = line(5, step=0.002)
    fake = FakeWalk()
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", fake)
    out_poses, out_confs = densify_dual_arm_path(poses, confs, scene={})
    assert fake.calls == 0 and len(out_confs) == len(confs)
    assert all(np.array_equal(a, b) for a, b in zip(out_confs, confs))


def test_a_step_that_cannot_be_split_is_kept(monkeypatch):
    poses, confs = line(3)
    # * Every bar pose between rows 1 and 2 collides.
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", FakeWalk(lambda pose: 0.01 < pose[0][0] < 0.02))
    profile = {}
    _poses, out_confs = densify_dual_arm_path(poses, confs, scene={}, profile_out=profile)
    assert profile["split"] == 2 and profile["kept"] == 1 and len(out_confs) == 3 * 4 + 1 - 3
    assert math.isclose(float(np.max(steps_of(out_confs))), SCALE * 0.01)


def test_a_split_landing_on_another_branch_is_kept(monkeypatch):
    poses, confs = line(2)
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", FakeWalk(shift=1.0))
    profile = {}
    _poses, out_confs = densify_dual_arm_path(poses, confs, scene={}, profile_out=profile)
    assert profile["kept"] == 2 and len(out_confs) == 3


class Overshoot(FakeWalk):
    """A walk that swings the first joint far out and back, each step under the gate, ending on the next row."""

    def __call__(self, scene, poses, start_conf, joint_collision_fn=None, threshold=None, *args):
        walked, reason = super().__call__(scene, poses, start_conf, joint_collision_fn, threshold)
        for k in range(1, len(walked) - 1):
            walked[k] = walked[k].copy()
            walked[k][0] += 0.15 if k % 2 else -0.15
        return walked, reason


def test_a_split_with_a_step_larger_than_the_one_it_replaces_is_kept_as_it_was(monkeypatch):
    poses, confs = line(1)
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", Overshoot())
    profile = {}
    _poses, out_confs = densify_dual_arm_path(poses, confs, scene={}, profile_out=profile)
    assert profile["kept"] == 1 and len(out_confs) == 2


def test_rotating_poses_with_a_quaternion_sign_flip_split_on_the_short_arc(monkeypatch):
    turn = math.radians(10.0)
    quaternions = [(0.0, 0.0, math.sin(k * turn / 2), math.cos(k * turn / 2)) for k in range(3)]
    quaternions[1] = tuple(-v for v in quaternions[1])  # * the same turn, the other sign
    poses = [((k * 0.01, 0.0, 1.0), q) for k, q in enumerate(quaternions)]
    monkeypatch.setattr(smooth, "reconstruct_joint_path_for_pose_path", FakeWalk())
    out_poses, _confs = densify_dual_arm_path(poses, [joints_of(pose) for pose in poses], scene={})
    angles = [2.0 * math.atan2(abs(q[2]), abs(q[3])) for _p, q in out_poses]
    assert len(out_poses) == 9 and np.allclose(np.diff(angles), turn / 4, atol=1e-9)


def test_poses_and_joints_of_different_lengths_are_refused():
    poses, confs = line(3)
    with pytest.raises(ValueError, match="as many of each"):
        densify_dual_arm_path(poses, confs[:-1], scene={})
    with pytest.raises(ValueError, match="as many of each"):
        densify_dual_arm_path([], [], scene={})
