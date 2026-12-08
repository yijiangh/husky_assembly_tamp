"""A carry planned earlier, used again where the robot stands (``motion_planner.seed_reuse``).

On the synthetic two-arm model of the holding-roadmap tests: no scene, the analytical solvers only.
"""

from __future__ import annotations

import numpy as np
import pytest

from husky_assembly_tamp.motion_planner import seed_reuse
from husky_assembly_tamp.motion_planner.holding_prm.holding import (
    HoldingModel,
    arm_limits,
    bar_from_arm,
    holding_violation,
    invert_transform,
    matrix_from_pose,
    pose_from_matrix,
    tool_target_from_bar,
)
from husky_assembly_tamp.motion_planner.holding_prm.sampling import WorkerTools, arm_branches
from husky_assembly_tamp.motion_planner.holding_prm.tracking import walk_to_pose
from husky_assembly_tamp.motion_planner.seed_reuse import CUT_MARGIN_ROWS, reuse_seed, solve_again


def _model(shift: np.ndarray = np.eye(4)) -> HoldingModel:
    """Two arms on one base moved by ``shift``; the right flange holds the bar 15 cm along the bar's y axis."""
    grasp = {"left": np.eye(4), "right": np.eye(4)}
    grasp["right"][:3, 3] = [0.0, 0.15, 0.0]
    return HoldingModel(world_from_base={"left": shift.copy(), "right": shift.copy()}, grasp=grasp,
                        grasp_inv={arm: invert_transform(grasp[arm]) for arm in grasp}, limits=arm_limits(),
                        home_conf12=np.zeros(12), joint_names_12=[f"j{n}" for n in range(12)])


@pytest.fixture(scope="module")
def carry():
    """A carry of some thirty rows on the planned model, the robot's move since, and the model where it stands."""
    planned = _model()
    q_left = np.radians([20.0, -100.0, 110.0, -100.0, -70.0, 10.0])
    seed_right = np.radians([-20.0, -80.0, -110.0, -80.0, 70.0, -10.0])
    bar = bar_from_arm(planned, "left", q_left)
    right = arm_branches(planned, "right", tool_target_from_bar(planned, "right", bar), seed_right,
                         allow_rescue=False, counters={})
    start = np.concatenate([q_left, right[0]])
    goal_bar = bar.copy()
    goal_bar[:3, 3] += [0.10, 0.12, 0.05]
    walk = walk_to_pose(WorkerTools(planned, lambda conf: False), start, goal_bar, 0.01, 0.025, "all", {},
                        keep_confs=True)
    rows = [np.asarray(conf, dtype=float) for conf in walk["confs"]]
    assert len(rows) > 4 * CUT_MARGIN_ROWS, "the synthetic carry is long enough to cut"
    shift = matrix_from_pose([[0.02, -0.01, 0.015], [0.0, 0.0, np.sin(np.radians(1.0)), np.cos(np.radians(1.0))]])
    return planned, rows, shift, _model(shift)


def _goal(planned: HoldingModel, rows: list) -> tuple:
    """The bar's goal pose: where the planned carry ends, in the world the structure stands in."""
    position, quaternion = pose_from_matrix(bar_from_arm(planned, "left", rows[-1][:6]))
    return tuple(position), tuple(quaternion)


def _ask(carry, collision_fn, **changes):
    planned, rows, _shift, live = carry
    end = solve_again(live, rows, matrix_from_pose([list(part) for part in _goal(planned, rows)]))[0][-1]
    given = dict(seed_path=rows, start_conf=rows[0], goal_conf=end, world_from_bar_goal=_goal(planned, rows),
                 robot_puid=-1, grasp_bar_from_left=None, grasp_bar_from_right=None, joint_names_12=live.joint_names_12,
                 ik_context={}, collision_fn=collision_fn, position_res=0.01, rotation_res=0.025,
                 joint_continuity_threshold_rad=0.5, max_time=120.0, random_seed=0, model=live)
    return reuse_seed(**{**given, **changes})


def test_a_carry_free_where_the_robot_stands_is_used_again_ending_on_the_goal(carry):
    """Solved again for a robot 2 cm, 1.5 cm up and 1 deg off: every row holds the bar, the end is the goal."""
    planned, rows, _shift, live = carry
    poses, confs, report = _ask(carry, lambda conf: False)
    assert report["outcome"] == "reused" and len(confs) == len(rows) == len(poses)
    assert np.array_equal(confs[0], rows[0]), "the arms stand on the first row"
    assert max(max(holding_violation(live, row)) for row in confs) < 1e-6
    assert np.allclose(bar_from_arm(live, "left", confs[-1][:6]), bar_from_arm(planned, "left", rows[-1][:6]), atol=1e-6)
    assert not np.allclose(confs[-1], rows[-1], atol=1e-4), "the arms differ, the bar does not"
    assert report["rows_colliding"] == report["moves_colliding"] == report["rows_unsolved"] == 0


def test_rows_that_collide_here_are_cut_out_and_only_the_cut_is_searched(carry, monkeypatch):
    """Two colliding rows in the middle: the free rows before and after are the repair's two trees."""
    _planned, rows, _shift, _live = carry
    _poses, free, _report = _ask(carry, lambda conf: False)
    middle = len(rows) // 2
    bad = [free[middle], free[middle + 1]]
    asked = {}

    def bridge(ik_context, collision_fn, start_poses, start_confs, goal_poses, goal_confs, guide_poses, weights, **kw):
        asked.update(start=start_confs, goal=goal_confs, weights=list(weights), kw=kw)
        confs = list(start_confs) + list(goal_confs)[::-1]
        return list(start_poses) + list(goal_poses)[::-1], confs, {"success": True, "iterations": 1}

    monkeypatch.setattr(seed_reuse, "plan_seeded_birrt", bridge)
    _poses, confs, report = _ask(carry, lambda conf: any(np.allclose(conf, row) for row in bad))
    first, last = report["cut"]
    assert report["outcome"] == "repaired" and report["rows_colliding"] == 2
    assert first == middle - 1 - CUT_MARGIN_ROWS and last == middle + 1 + 1 + CUT_MARGIN_ROWS
    assert len(asked["start"]) == first + 1 and np.array_equal(asked["start"][0], rows[0])
    assert np.array_equal(asked["goal"][0], free[-1]) and len(asked["goal"]) == len(rows) - last
    assert asked["weights"][middle] > asked["weights"][0] and asked["kw"]["max_time"] == 60.0
    assert np.array_equal(confs[0], rows[0]) and np.array_equal(confs[-1], free[-1])

    most = _ask(carry, lambda conf: not (np.allclose(conf, free[0]) or np.allclose(conf, free[-1])))
    assert most[0] is None and "most of the carry" in most[2]["why"] and asked["goal"] is not None

    monkeypatch.setattr(seed_reuse, "plan_seeded_birrt", lambda *args, **kw: (None, None, {"success": False}))
    nothing, _confs, report = _ask(carry, lambda conf: any(np.allclose(conf, row) for row in bad))
    assert nothing is None and report["outcome"] == "none" and "repair" in report["why"]


def test_a_carry_for_another_posture_is_not_used(carry):
    """Arms away from its first row, goal joints away from its end, or an end that collides: the caller searches."""
    _planned, rows, _shift, _live = carry
    away = rows[0] + np.radians(10.0)
    assert "first row" in _ask(carry, lambda conf: False, start_conf=away)[2]["why"]
    _poses, free, _report = _ask(carry, lambda conf: False)
    assert "another posture" in _ask(carry, lambda conf: False, goal_conf=free[-1] + np.radians(10.0))[2]["why"]
    blocked = _ask(carry, lambda conf: np.allclose(conf, free[-1]))
    assert blocked[0] is None and "collides" in blocked[2]["why"]
