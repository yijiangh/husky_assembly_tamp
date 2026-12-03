"""Shared ssik helpers for the MOTION planner (PyBullet world, meters).

The keyframe solver already has an ssik backend, but it works in compas /
RobotCellState / millimeter terms. The motion planner (task-space RRT + linear
cartesian loops) lives in raw PyBullet terms: body ids, link indices,
``(pos, quat)`` poses in meters, and a flat 12-vector of arm joints (left 6
then right 6). This module is the thin adapter between that world and the
in-process ssik solver (``keyframe.ssik_inprocess``):

  * convert a world tool0 pose into the arm base-link frame (what ssik expects),
  * re-branch returned solutions onto the seed's 2*pi branch (see below),
  * enumerate branches sorted nearest-to-seed,
  * one-time joint-order guard between the URDF-in-PyBullet and the artifacts.

! The 2*pi re-branch is load-bearing, not cosmetic: ssik ranks and dedups its
! branches with WRAP-to-pi metrics, while our continuity checks use RAW joint
! deltas (~10 deg threshold). UR limits are wider than +-pi (shoulder_pan
! +-2*pi, shoulder_lift +-4.71, wrists +-4.19), so ssik can legally return the
! 2*pi twin of the seed (wrap-distance 0, raw distance 6.28) -- which would
! look like a huge jump and kill the RRT / cartesian tracking. We shift every
! returned joint by k*2*pi toward the seed whenever the shifted value stays
! inside the limits.

Backend selection reuses ``keyframe.config.IK_BACKEND`` (env HUSKY_IK_BACKEND,
"ssik" default / "gradient" fallback) so ONE env var switches both the keyframe
and the motion IK.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pybullet_planning as pp

from husky_assembly_tamp.keyframe import config as keyframe_config
from husky_assembly_tamp.keyframe import ssik_inprocess


# * Which URDF link each arm's ssik solver is rooted at / solves for. Must match
# * the `ssik build` recipe in keyframe.config.SSIK_ARM_BUILD.
ARM_BASE_LINK: Dict[str, str] = {
    "left": "left_ur_arm_base_link",
    "right": "right_ur_arm_base_link",
    # The support robots' single arms: each solved in its own robot body.
    "alice": "ur_arm_base_link",
    "belle": "ur_arm_base_link",
}

# * Where each arm's 6 joints live inside the flat 12-vector (left 6 then right 6).
ARM_SLICE: Dict[str, slice] = {
    "left": slice(0, 6),
    "right": slice(6, 12),
}

# * A step of a path trusts Newton from the step before (:func:`ssik_arm_step`, the roadmap's
# * ``arm_branches_near``) only this far from a straight elbow or wrist, where two branches may lie close (smallest
# * singular value of the arm's Jacobian at both ends of the step; ties on real roadmaps sat under 0.02), and only for
# * joint moves up to WARM_STEP_RAD.
WARM_SIGMA_MIN = 0.03
WARM_STEP_RAD = 0.1

#: Where the elbow and the wrist_2 joint sit among an arm's six: the two whose half turn is part of an IK solution.
ELBOW, WRIST_2 = 2, 4

# (robot body id, arm) pairs whose joint order has already been checked against the artifacts.
_JOINT_ORDER_CHECKED: set = set()


def ik_backend() -> str:
    """The active IK backend name, shared with the keyframe solver.

    Returns:
        str: "ssik" (default) or "gradient" -- from ``HUSKY_IK_BACKEND``
        (validated at ``keyframe.config`` import; typos raise there).
    """
    return keyframe_config.IK_BACKEND


def verify_ssik_joint_order(robot: int, arms: Sequence[str] = ("left", "right"),
                            artifact_set: Optional[str] = None) -> None:
    """One-time guard: artifact joint order must match the PyBullet URDF chain.

    The 6 values ssik returns are in kinematic base->tool0 order; we splice them
    straight into the 12-vector, which is built from the URDF chain order. This
    asserts (once per robot body id, arm and artifact set) that every artifact joint
    name exists in the loaded robot and that their PyBullet joint indices are
    strictly increasing, i.e. the chain order agrees. The per-solve FK
    validation downstream would also catch a mismatch, but this fails FAST and
    with a readable message.

    Args:
        robot (int): PyBullet body id of the robot.
        arms (Sequence[str]): The arms to check: Cindy's two by default, or the
            one arm about to be solved (a single-arm robot has no left/right).
        artifact_set (Optional[str]): which solver set's joint names to check
            (``None`` = the calibrated production solver).

    Raises:
        AssertionError: when a joint name is missing or the order disagrees.
    """
    set_name = artifact_set or ssik_inprocess.DEFAULT_ARTIFACT_SET
    for arm in arms:
        key = (robot, arm, set_name)
        if key in _JOINT_ORDER_CHECKED:
            continue
        names = ssik_inprocess.joint_names(arm, artifact_set)
        # pp.joint_from_name raises if the name is absent from the body.
        indices = [pp.joint_from_name(robot, n) for n in names]
        assert indices == sorted(indices), (
            f"ssik/{arm} ({set_name}): artifact joint order {names} does not follow the "
            f"URDF chain order in PyBullet (indices {indices})"
        )
        _JOINT_ORDER_CHECKED.add(key)


def target_in_arm_base(robot: int, arm: str, world_tool_pose) -> np.ndarray:
    """Express a world tool0 pose in the arm's base-link frame (ssik's input).

    Reads the base link's CURRENT world pose from PyBullet each call -- the
    mobile base placement changes between plans/bars, and a getLinkState call
    costs microseconds, so caching would only add a staleness bug.

    Args:
        robot (int): PyBullet body id.
        arm (str): "left", "right" (Cindy), "alice" or "belle".
        world_tool_pose: PyBullet ``(pos, quat_xyzw)`` world pose of tool0.

    Returns:
        np.ndarray: 4x4 transform of tool0 in the arm base-link frame, meters.
    """
    base_link = pp.link_from_name(robot, ARM_BASE_LINK[arm])
    world_from_base = pp.tform_from_pose(pp.get_link_pose(robot, base_link))
    world_from_tool = pp.tform_from_pose(world_tool_pose)
    return np.linalg.inv(world_from_base) @ world_from_tool


def rebranch_toward_seed(
    q: np.ndarray,
    seed: Sequence[float],
    limits: Sequence,
) -> np.ndarray:
    """Shift each joint by a multiple of 2*pi onto the seed's branch (limit-checked).

    Args:
        q (np.ndarray): a 6-vector IK solution, radians.
        seed (Sequence[float]): the 6-vector we want to stay close to.
        limits (Sequence): per-joint ``(lower, upper)`` bounds; a shifted value
            is only kept when it stays inside them.

    Returns:
        np.ndarray: the re-branched copy of ``q``.
    """
    q = np.array(q, dtype=float)
    seed = np.asarray(seed, dtype=float)
    # How many full turns to add so each joint lands on the seed's branch.
    shift = 2.0 * np.pi * np.round((seed - q) / (2.0 * np.pi))
    for i, (lo, hi) in enumerate(limits):
        candidate = q[i] + shift[i]
        if lo <= candidate <= hi:
            q[i] = candidate
    return q


def roomiest_turns(q: Sequence[float], limits: Sequence) -> np.ndarray:
    """Each joint on its whole-turn copy with the most room to its limits: the same posture, least likely to run into
    a limit on the way.

    Args:
        q (Sequence[float]): joint values, radians.
        limits (Sequence): per-joint ``(lower, upper)`` bounds.

    Returns:
        np.ndarray: the copy; a joint with no roomier turn inside its limits is unchanged.
    """
    out = np.array(q, dtype=float)
    for i, (lo, hi) in enumerate(limits):
        copies = out[i] + 2.0 * np.pi * np.arange(-2, 3)
        room = np.minimum(copies - lo, hi - copies)
        # The joint's own turn wins a tie.
        if room.max() > room[2] + 1e-9:
            out[i] = copies[int(np.argmax(room))]
    return out


def joints_near_limits(q: Sequence[float], limits: Sequence, within: float) -> List[Dict[str, float]]:
    """The joints closer than ``within`` radians to a limit, each as ``{"index", "value", "room"}`` (radians)."""
    return [{"index": i, "value": float(value), "room": float(min(value - lo, hi - value))}
            for i, (value, (lo, hi)) in enumerate(zip(q, limits)) if min(value - lo, hi - value) < within]


def newton_step(arm: str, base_from_tool: np.ndarray, seed6: Sequence[float], limits: Sequence,
                artifact_set: Optional[str] = None) -> Optional[np.ndarray]:
    """The arm's solution a small step from ``seed6``, by Newton from it, or None when that is not safe.

    Safe means Newton closes, away from a straight elbow or wrist (``WARM_SIGMA_MIN``), a joint move up to
    ``WARM_STEP_RAD`` and inside ``limits``; then no other branch lies near.

    Args:
        arm (str): "left" or "right".
        base_from_tool (np.ndarray): the 4x4 tool0 target in the arm's base-link frame.
        seed6 (Sequence[float]): the arm's 6 joint values at the step before.
        limits (Sequence): per-joint ``(lower, upper)`` bounds.
        artifact_set (Optional[str]): which solver set answers (``None`` = the calibrated one).

    Returns:
        Optional[np.ndarray]: the 6 joints, or None.
    """
    seed, limits = np.asarray(seed6, dtype=float), np.asarray(limits, dtype=float)
    q, sigma = ssik_inprocess.track(arm, base_from_tool, seed, artifact_set=artifact_set)
    if q is None or sigma < WARM_SIGMA_MIN or np.max(np.abs(q - seed)) > WARM_STEP_RAD:
        return None
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        return None
    return q


def ssik_arm_step(robot: int, arm: str, world_tool_pose, seed6: Sequence[float],
                  artifact_set: Optional[str] = None) -> Optional[np.ndarray]:
    """:func:`newton_step` for a world target, on the seed's IK solution: the nearest branch
    :func:`ssik_arm_branches` would return first, ~4x faster.

    ! None when that is not safe, or the elbow or wrist_2 leaves its half turn: ask :func:`ssik_arm_branches` then.

    Args:
        robot (int): PyBullet body id.
        arm (str): "left" or "right".
        world_tool_pose: PyBullet ``(pos, quat_xyzw)`` world target for tool0, a small step from the seed's.
        seed6 (Sequence[float]): the arm's 6 joint values at the step before.
        artifact_set (Optional[str]): which solver set answers (``None`` = the calibrated one).

    Returns:
        Optional[np.ndarray]: the 6 joints, or None.
    """
    verify_ssik_joint_order(robot, (arm,), artifact_set=artifact_set)
    seed = np.asarray(seed6, dtype=float)
    q = newton_step(arm, target_in_arm_base(robot, arm, world_tool_pose), seed,
                    ssik_inprocess.joint_limits(arm, artifact_set), artifact_set)
    # The same IK solution as the seed: the elbow and wrist_2 keep the sign of their sine.
    if q is None or np.any(np.floor(q[[ELBOW, WRIST_2]] / np.pi) != np.floor(seed[[ELBOW, WRIST_2]] / np.pi)):
        return None
    return q


def ssik_arm_branches(
    robot: int,
    arm: str,
    world_tool_pose,
    seed6: Optional[Sequence[float]],
    max_solutions: Optional[int] = None,
    allow_rescue: bool = True,
    respect_limits: bool = True,
    artifact_set: Optional[str] = None,
) -> List[np.ndarray]:
    """All ssik branches for one arm at a world tool0 pose, nearest-seed first.

    Args:
        robot (int): PyBullet body id.
        arm (str): "left", "right" (Cindy), "alice" or "belle".
        world_tool_pose: PyBullet ``(pos, quat_xyzw)`` world target for tool0.
        seed6 (Optional[Sequence[float]]): the arm's current 6 joint values;
            when given, results are re-branched toward it and sorted by raw
            L-infinity distance to it.
        max_solutions (Optional[int]): cap on branches (None = all).
        allow_rescue (bool): forward ssik's numeric-rescue switch. Keep True
            for one-off endpoint solves; set False in tracking loops (an
            unreachable waypoint should fail fast, and rescued solutions can
            branch-flip).
        respect_limits (bool): keep only branches inside the joint limits
            (the default). False is for diagnosis only: it returns the
            branches the limits would have thrown away, so a caller can tell
            "unreachable" from "reachable but past a joint limit".
        artifact_set (Optional[str]): which solver set answers (``None`` =
            the calibrated production solver; see
            ``keyframe.config.SSIK_ARTIFACT_SETS``). The target is always
            expressed in the arm's base link as PyBullet has it, so a nominal
            solver here means "the nominal arm on the real base placement".

    Returns:
        List[np.ndarray]: 6-vectors in kinematic (== 12-vector slice) order;
        empty list = pose unreachable for this arm.
    """
    verify_ssik_joint_order(robot, (arm,), artifact_set=artifact_set)
    target = target_in_arm_base(robot, arm, world_tool_pose)
    seed_arr = None if seed6 is None else np.asarray(seed6, dtype=float)
    solutions = ssik_inprocess.solve(
        arm, target, max_solutions=max_solutions, q_seed=seed_arr,
        allow_rescue=allow_rescue, respect_limits=respect_limits,
        artifact_set=artifact_set,
    )
    branches = [q for q, _residual in solutions]
    if seed_arr is not None:
        limits = ssik_inprocess.joint_limits(arm, artifact_set)
        branches = [rebranch_toward_seed(q, seed_arr, limits) for q in branches]
        branches.sort(key=lambda q: float(np.max(np.abs(q - seed_arr))))
    return branches
