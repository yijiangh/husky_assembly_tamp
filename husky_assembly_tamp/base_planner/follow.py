# * From husky-assembly-teleop at monitor commit 50c04fc6:
# * - `husky_assembly_teleop/plugins/base_planner/follow.py`: XICR_SPREAD, `thinned`, `xicr_range`, verbatim.
# * - `husky_assembly_teleop/plugins/base_planner/path.py`: MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED.
# * - `husky_assembly_teleop/plugins/base_planner/path.py` at monitor commit d88e4fdc: `driven`, verbatim but for
# *   its crl_husky imports, made inside it.
# * - `husky_assembly_teleop/plugins/base_planner/algorithms/base.py`: XICR_STEP.
# * Not in the monitor: `robot_model`, `simulated`, `_crl_husky` (the monitor imports crl_husky at the top and reads
# * the robot's base model in its `config.py`).
"""
Where the base really goes when the onboard follower drives a path, simulated (crl_husky `follow_sim.followed`).

- ! The only place that imports crl_husky, and only when asked: without it `robot_model` returns no model and says
  why, and the caller plans geometry only and must say so.
"""

from __future__ import annotations

import math

import numpy as np

from .path import SETTLE_DISTANCE, densify

#: How far the true turning centre may be from the follower model's, either way, metres, as crl_husky's xICR.
XICR_SPREAD = 0.05
#: Largest gap between the xICR values a path is checked with, metres.
XICR_STEP = 0.025
#: The speed caps a planned path is sent with, as the monitor's base planner sends it.
MAX_LINEAR_SPEED = 0.2   # m/s
MAX_ANGULAR_SPEED = 0.3  # rad/s


def thinned(trace: np.ndarray, position_step: float, yaw_step: float) -> np.ndarray:
    """The poses of a trace at least `position_step` metres or `yaw_step` radians apart, with the last one."""
    kept, last = [trace[0]], trace[0]
    for pose in trace[1:]:
        if math.hypot(pose[0] - last[0], pose[1] - last[1]) >= position_step or abs(pose[2] - last[2]) >= yaw_step:
            kept.append(pose)
            last = pose
    if kept[-1] is not trace[-1]:
        kept.append(trace[-1])
    return np.array(kept)


def xicr_range(centre: float, spread: float) -> tuple[float, float]:
    """The lowest and highest xICR a path is checked for: `spread` metres either side of the true `centre`."""
    return centre - spread, centre + spread


def driven(poses, x_icr: float, x_model: float, position_step: float,
           yaw_step: float) -> list[tuple[float, float, float]]:
    """Where the base really goes when the follower, assuming xICR `x_model`, drives `poses` and the true one is `x_icr`.

    xICR as in crl_husky's base models: how far base_footprint lies ahead of the turning centre (negative: behind).

    - The follower steers the point it takes for the turning centre along the path, cut as crl_husky `make_path` does:
      a turn on the spot becomes a turn about that point, a short drive and a turn.
    - Where the true centre lies `d` ahead of that point, a turn on the spot swings the point around it, and the drive
      after it brings the point back onto the path over SETTLE_DISTANCE; on a curve the body points `atan(d / R)` off.

    Args:
        poses: (x, y, yaw) waypoints as sent to the follower, yaw unwrapped.
        x_icr: The robot's true xICR, metres.
        x_model: The xICR the follower assumes (its model), metres; 0 for "ideal".
        position_step: Largest step while driving, metres.
        yaw_step: Largest step while turning, radians.

    Returns:
        list[tuple[float, float, float]]: Where base_footprint really is, in small steps after the first pose.

    Raises:
        ImportError: If crl_husky is not on the Python path.
    """
    from crl_husky.follower_path import SAME_SPOT
    from crl_husky.pure_pursuit import PurePursuitParams, turning_centre_poses

    tracked_ahead, d = -x_model, x_model - x_icr
    tracked = list(zip(*turning_centre_poses(*np.array(poses, dtype=float).T, tracked_ahead,
                                             PurePursuitParams().settle_tolerance))) if tracked_ahead else poses
    out = []
    offset = np.zeros(2)  # how far the tracked point is off its path
    turn = None           # yaw and offset where the current turn on the spot began
    settle = None         # offset where the current drive began, and the distance driven since
    last = tracked[0]
    for pose in densify(tracked, position_step, yaw_step):
        dx, dy = pose[0] - last[0], pose[1] - last[1]
        ds = math.hypot(dx, dy)
        if ds < SAME_SPOT:
            if turn is None:
                turn, settle = (last[2], offset), None
            offset = turn[1] + d * (_heading(turn[0]) - _heading(pose[2]))
            yaw = pose[2]
        else:
            if settle is None:
                turn, settle = None, [offset, 0.0]
            settle[1] += ds
            offset = settle[0] * max(0.0, 1.0 - settle[1] / SETTLE_DISTANCE)
            # Signed: backwards the base drives against its heading.
            along = ds if math.cos(math.atan2(dy, dx) - pose[2]) >= 0.0 else -ds
            yaw = pose[2] + math.atan(d * (pose[2] - last[2]) / along)
        x, y = np.array(pose[:2]) + offset - tracked_ahead * _heading(yaw)
        out.append((float(x), float(y), yaw))
        last = pose
    return out


def _heading(yaw: float) -> np.ndarray:
    """The unit vector pointing along `yaw`."""
    return np.array([math.cos(yaw), math.sin(yaw)])


def _crl_husky() -> tuple:
    """crl_husky's `followed`, `load_model`, `get_robot_model` and `resolve_robot_serial`.

    Raises:
        ImportError: If crl_husky is not on the Python path.
    """
    from crl_husky.base_model import load_model
    from crl_husky.config_resolver import get_robot_model, resolve_robot_serial
    from crl_husky.follow_sim import followed
    return followed, load_model, get_robot_model, resolve_robot_serial


def robot_model(robot_id: str) -> tuple[dict | None, str]:
    """The model a robot's onboard follower runs with, as the monitor reads it: its `base_model` in crl-husky's
    config/robots/<serial>/model.yaml, loaded from config/base_models.

    Args:
        robot_id: The robot in the scene, e.g. "robots/cindy".

    Returns:
        tuple[dict | None, str]: The model (crl_husky `load_model`) and "", or None and why there is none.
    """
    try:
        _followed, load_model, get_robot_model, resolve_robot_serial = _crl_husky()
    except ImportError as error:
        return None, f"crl_husky cannot be imported ({error})"
    try:
        robot = get_robot_model(resolve_robot_serial(robot_id.split("/")[-1]))
        if robot is None:
            return None, f"crl_husky has no model.yaml for {robot_id}"
        return load_model(robot["base_model"]), ""
    except (FileNotFoundError, ValueError) as error:
        return None, f"no follower model for {robot_id}: {error}"


def simulated(poses, model: dict, spread: float, y_icr: float | None = None) -> list[tuple[float, np.ndarray, str]]:
    """Drive `poses` with the follower, the base's true xICR at the model's and `spread` either side of it.

    Args:
        poses: (x, y, yaw) base_footprint waypoints as sent to the follower.
        model: The follower's robot model (`robot_model`).
        spread: How far the true xICR may be from the model's, metres.
        y_icr: The base's true yICR, metres (a wiggle's left offset); None for the model's. The follower knows none.

    Returns:
        list[tuple[float, np.ndarray, str]]: Per xICR, lowest first: the xICR, the base's (x, y, yaw) every control
        cycle, and "" if the follower finished, else why not.
    """
    followed = _crl_husky()[0]
    low, high = xicr_range(model["xICR"], spread)
    return [(float(x_icr), *followed(poses, x_icr, model, MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED, y_icr))
            for x_icr in sorted({low, model["xICR"], high})]
