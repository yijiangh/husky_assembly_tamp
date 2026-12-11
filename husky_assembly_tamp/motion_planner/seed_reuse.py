"""A carry planned earlier, used again for the bar where the robot really stands: solved again, then repaired.

The search for a held transfer starts from nothing each time, though the bar's carry was planned and checked ahead.
The robot never stands exactly where the carry was planned (centimetres of base error, a build placed elsewhere), so
the saved joints cannot be replayed: the bar would end off its goal. This module keeps what the carry knows, the bar's
path past the structure, and solves the joints again:

1. **Solve again.** The carry's rows give the bar's path in the robot's frame. It is anchored at its end: the path is
   moved so that its last bar pose is the live goal pose, which puts it back where it was planned against the
   structure. From the first row (the arms are there) the bar's offset from that path shrinks with its travel, to
   nothing at ``SETTLE_FRACTION``; each row's joints are solved from the planned row's, so the arms keep their posture.
2. **Check.** Every row, and the straight joint moves between two rows, with the search's collision check.
3. **Repair.** The carry is kept wherever it holds. Each stretch of moves that fail is cut out, a few rows wider on
   both sides, and bridged on its own: the free rows before it are the start tree and the free rows after it the goal
   tree of a task-space BiRRT that samples around the planned path (``seeded.plan_seeded_birrt``). Stretches whose
   cuts touch are one cut. The carry is given up only when a bridge finds no way in its time.

No path here is not a failure of the plan: the caller searches as before (``api.plan_constrained_dual_arm``).

! Imports the planner core (through ``seeded``): never import this module from ``holding_prm``.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pybullet_planning import get_link_pose, link_from_name, tform_from_pose

from husky_assembly_tamp.motion_planner.dual_arm_task_space_rrt.seeded import plan_seeded_birrt
from husky_assembly_tamp.motion_planner.holding_prm.holding import (
    ARMS,
    HoldingModel,
    arm_limits,
    bar_from_arm,
    interpolate_pose,
    invert_transform,
    linf,
    matrix_from_pose,
    pose_from_matrix,
    pose_gap,
    tool_target_from_bar,
)
from husky_assembly_tamp.motion_planner.holding_prm.sampling import arm_branches_near
from husky_assembly_tamp.motion_planner.ssik_ik import ARM_BASE_LINK, ARM_SLICE

# * The bar is back on its planned path past the structure after this fraction of the carry (by bar travel): the
# * robot's offset is taken up while the bar is still out in the open, near the robot.
SETTLE_FRACTION = 0.5
# * A solved row may be this far (largest joint) from the row before it; more means an arm changed its posture.
CONTINUITY_RAD = float(np.radians(20.0))
# * Bar turn counted as travel when the offset is spread along the path, metres per radian.
TRAVEL_M_PER_RAD = 0.5
# * The arms must stand this near the carry's first row, and the goal joints this near its solved last row (largest
# * joint): else the carry is for another posture and is not used.
ENDS_NEAR_RAD = float(np.radians(3.0))
# * The straight joint move between two rows is checked at samples at most this far apart (largest joint).
BETWEEN_STEP_RAD = float(np.radians(0.5))
# * Free rows kept on each side of a cut are these fewer: the repair starts a little before the trouble.
CUT_MARGIN_ROWS = 3
# * How much more often the repair samples around the cut than around the rest of the path.
CUT_WEIGHT = 4.0
# * The repair's share of the plan's time, and its most, seconds, for all its cuts together: the plain search must
# * keep time if it fails.
REPAIR_TIME_SHARE = 0.5
REPAIR_MAX_S = 60.0

Pose = Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]


def _as_pose(matrix: np.ndarray) -> Pose:
    position, quaternion = pose_from_matrix(matrix)
    return tuple(float(v) for v in position), tuple(float(v) for v in quaternion)


def holding_model(robot_puid: int, grasp_bar_from_left: Any, grasp_bar_from_right: Any,
                  joint_names_12: Sequence[str]) -> HoldingModel:
    """The holding model of the robot where it stands in the live scene, with the bar's grasps."""
    grasp = {"left": matrix_from_pose(grasp_bar_from_left), "right": matrix_from_pose(grasp_bar_from_right)}
    bases = {arm: np.asarray(tform_from_pose(get_link_pose(robot_puid, link_from_name(robot_puid, ARM_BASE_LINK[arm]))),
                             dtype=float) for arm in ARMS}
    return HoldingModel(world_from_base=bases, grasp=grasp, grasp_inv={arm: invert_transform(grasp[arm]) for arm in ARMS},
                        limits=arm_limits(), home_conf12=np.zeros(12), joint_names_12=list(joint_names_12))


def solve_again(model: HoldingModel, seed: Sequence[np.ndarray], world_from_bar_goal: np.ndarray,
                settle: float = SETTLE_FRACTION) -> Tuple[List[Optional[np.ndarray]], List[np.ndarray]]:
    """The carry's rows solved for the live robot, the bar ending on the live goal pose.

    Args:
        model (HoldingModel): the holding model at the live base.
        seed (Sequence[np.ndarray]): the planned carry, twelve joints a row; the first is where the arms stand.
        world_from_bar_goal (np.ndarray): 4x4, the bar's live goal pose.
        settle (float): the fraction of the bar's travel after which it is on its planned path.

    Returns:
        Tuple[List[Optional[np.ndarray]], List[np.ndarray]]: per row, the joints (None where the pose is out of an
        arm's reach) and the bar pose it was solved for. The first row is the seed's own.
    """
    rows = [np.asarray(row, dtype=float) for row in seed]
    live_poses = [bar_from_arm(model, "left", row[ARM_SLICE["left"]]) for row in rows]
    travel = [0.0]
    for before, after in zip(live_poses[:-1], live_poses[1:]):
        distance, angle = pose_gap(before, after)
        travel.append(travel[-1] + distance + TRAVEL_M_PER_RAD * angle)
    whole = travel[-1] or 1.0
    # * How the robot stands off the place the carry's end would put the bar on its goal: the carry as planned is
    # * the live rows moved back by this.
    live_from_planned = live_poses[-1] @ invert_transform(np.asarray(world_from_bar_goal, dtype=float))
    planned_from_live = invert_transform(live_from_planned)
    identity = np.eye(4)
    solved: List[Optional[np.ndarray]] = [rows[0]]
    targets = [live_poses[0]]
    for index in range(1, len(rows)):
        fraction = min(1.0, travel[index] / whole / settle) if settle > 0.0 else 1.0
        world_from_bar = interpolate_pose(live_from_planned, identity, fraction) @ planned_from_live @ live_poses[index]
        targets.append(world_from_bar)
        row: Optional[np.ndarray] = np.empty(12)
        for arm in ARMS:
            part = ARM_SLICE[arm]
            branches = arm_branches_near(model, arm, tool_target_from_bar(model, arm, world_from_bar),
                                         rows[index][part], {})
            if not branches:
                row = None
                break
            row[part] = branches[0]
        solved.append(row)
    return solved, targets


def _between_free(before: np.ndarray, after: np.ndarray, collides: Callable[[Sequence[float]], bool]) -> bool:
    """Whether the straight joint move between two rows is free, at samples BETWEEN_STEP_RAD apart."""
    pieces = int(np.ceil(linf(before, after) / BETWEEN_STEP_RAD))
    return not any(collides(before + (after - before) * step / pieces) for step in range(1, pieces))


def _cuts(bad_move: Sequence[bool], count: int) -> List[Tuple[int, int]]:
    """The rows to cut out, as (first, last) kept rows around each stretch of bad moves, CUT_MARGIN_ROWS wider on both
    sides; cuts that touch or overlap are one. Move ``index`` runs from row ``index`` to row ``index + 1``."""
    cuts: List[Tuple[int, int]] = []
    for index, bad in enumerate(bad_move):
        if not bad:
            continue
        first, last = max(0, index - CUT_MARGIN_ROWS), min(count - 1, index + 1 + CUT_MARGIN_ROWS)
        if cuts and first <= cuts[-1][1]:
            cuts[-1] = (cuts[-1][0], last)
        else:
            cuts.append((first, last))
    return cuts


def reuse_seed(*, seed_path: Sequence[Sequence[float]], start_conf: Sequence[float], goal_conf: Sequence[float],
               world_from_bar_goal: Any, robot_puid: int, grasp_bar_from_left: Any, grasp_bar_from_right: Any,
               joint_names_12: Sequence[str], ik_context: Dict[str, Any],
               collision_fn: Callable[[Sequence[float]], bool], position_res: float, rotation_res: float,
               joint_continuity_threshold_rad: float, max_time: float, random_seed: Optional[int] = None,
               model: Optional[HoldingModel] = None,
               ) -> Tuple[Optional[List[Pose]], Optional[List[np.ndarray]], Dict[str, Any]]:
    """A path for the held bar from an earlier carry of it: solved again, checked, repaired where it fails.

    Args:
        seed_path (Sequence[Sequence[float]]): the earlier carry, twelve joints a row, on the whole turns the arms
            stand on.
        start_conf (Sequence[float]): where the arms stand.
        goal_conf (Sequence[float]): the goal joints.
        world_from_bar_goal (Any): the bar's goal pose, ``((x, y, z), (qx, qy, qz, qw))``.
        robot_puid (int): the robot's PyBullet body, at its live base.
        grasp_bar_from_left (Any): the left flange in the bar's frame, a pose.
        grasp_bar_from_right (Any): the right flange in the bar's frame.
        joint_names_12 (Sequence[str]): the twelve joint names, left arm first.
        ik_context (Dict[str, Any]): the search's solver context (``plan_seeded_birrt``).
        collision_fn (Callable): the search's collision check, True = colliding.
        position_res (float): the repair's position step, metres.
        rotation_res (float): the repair's rotation step, radians.
        joint_continuity_threshold_rad (float): the search's continuity gate.
        max_time (float): the plan's time limit; the repair takes at most REPAIR_TIME_SHARE of it.
        random_seed (Optional[int]): the repair's random seed.
        model (Optional[HoldingModel]): the holding model at the live base; None reads it from the live scene.

    Returns:
        Tuple: the bar poses and the joints of the path, start to goal (both None when the carry gives none), and
        the report: ``outcome`` ("reused", "repaired" or "none"), ``why`` for "none", the row counts, the ``cuts``
        (first and last kept row around each), per cut its bridge (``repair``) and the seconds of each step.
    """
    report: Dict[str, Any] = {"outcome": "none", "rows": len(seed_path)}
    start, goal = np.asarray(start_conf, dtype=float), np.asarray(goal_conf, dtype=float)
    seed = [np.asarray(row, dtype=float) for row in seed_path]
    if len(seed) < 2:
        return None, None, {**report, "why": "the carry has under two rows"}
    off = float(np.degrees(linf(seed[0], start)))
    if np.radians(off) > ENDS_NEAR_RAD:
        return None, None, {**report, "why": f"the arms stand {off:.1f} deg from the carry's first row"}
    began = perf_counter()
    if model is None:
        model = holding_model(robot_puid, grasp_bar_from_left, grasp_bar_from_right, joint_names_12)
    seed[0] = start
    goal_pose = matrix_from_pose([list(world_from_bar_goal[0]), list(world_from_bar_goal[1])])
    solved, targets = solve_again(model, seed, goal_pose)
    report["solve_s"] = round(perf_counter() - began, 3)
    if solved[-1] is None or linf(solved[-1], goal) > ENDS_NEAR_RAD:
        far = "out of reach" if solved[-1] is None else f"{np.degrees(linf(solved[-1], goal)):.1f} deg from the goal joints"
        return None, None, {**report, "why": f"the carry's end, solved here, is {far}: another posture"}
    solved[-1] = goal

    # * 2. Which rows and which moves between rows hold.
    began = perf_counter()
    count = len(solved)
    bad_row = [row is None for row in solved]
    for index in range(1, count):
        before, row = solved[index - 1], solved[index]
        if row is not None and before is not None and linf(row, before) > CONTINUITY_RAD:
            bad_row[index] = True
    unsolved = sum(bad_row)
    for index, row in enumerate(solved):
        if not bad_row[index] and collision_fn(row):
            bad_row[index] = True
    bad_move = [bad_row[index] or bad_row[index + 1] or not _between_free(solved[index], solved[index + 1], collision_fn)
                for index in range(count - 1)]
    report.update(check_s=round(perf_counter() - began, 3), rows_unsolved=unsolved,
                  rows_colliding=sum(bad_row) - unsolved, moves_colliding=sum(bad_move))
    if bad_row[0] or bad_row[-1]:
        return None, None, {**report, "why": "the carry's first or last row collides here"}
    poses = [_as_pose(target) for target in targets]
    if not any(bad_move):
        return poses, [np.asarray(row, dtype=float) for row in solved], {**report, "outcome": "reused"}

    # * 3. The cuts: each stretch of bad moves, a little wider on both sides; cuts that touch are one.
    cuts = _cuts(bad_move, count)
    report["cuts"] = [list(cut) for cut in cuts]
    # * The free rows between two cuts are shared at their middle: the goal tree of one, the start tree of the next.
    ends = [0] + [(cuts[index][1] + cuts[index + 1][0]) // 2 for index in range(len(cuts) - 1)] + [count - 1]
    budget = min(REPAIR_MAX_S, REPAIR_TIME_SHARE * float(max_time))
    began = perf_counter()
    path_poses: List[Pose] = [poses[0]]
    path_confs: List[np.ndarray] = [np.asarray(solved[0], dtype=float)]
    report["repair"] = []
    for index, (first, last) in enumerate(cuts):
        low, high = ends[index], ends[index + 1]
        start_rows, goal_rows = list(range(low, first + 1)), list(range(high, last - 1, -1))
        weights = [CUT_WEIGHT if first <= row <= last else 1.0 for row in range(low, high + 1)]
        # * What is left of the repair's time, shared evenly by the cuts still to bridge.
        left = max(0.0, budget - (perf_counter() - began)) / (len(cuts) - index)
        bridge_poses, bridge_confs, info = plan_seeded_birrt(
            ik_context, collision_fn,
            [poses[row] for row in start_rows], [solved[row] for row in start_rows],
            [poses[row] for row in goal_rows], [solved[row] for row in goal_rows],
            poses[low:high + 1], weights, position_res=position_res, rotation_res=rotation_res,
            joint_continuity_threshold_rad=joint_continuity_threshold_rad, max_time=left, random_seed=random_seed)
        report["repair"].append({"cut": [first, last], **{key: info.get(key) for key in (
            "success", "iterations", "n_ik_solves", "tree_sizes", "extend_stop_reasons")}})
        report["repair_s"] = round(perf_counter() - began, 3)
        if bridge_confs is None:
            return None, None, {**report, "why": f"the repair found no way across rows {first} to {last} of {count} "
                                                 f"in {left:.0f} s ({len(cuts)} cut(s))"}
        path_poses += list(bridge_poses)[1:]
        path_confs += [np.asarray(conf, dtype=float) for conf in list(bridge_confs)[1:]]
    return path_poses, path_confs, {**report, "outcome": "repaired"}
