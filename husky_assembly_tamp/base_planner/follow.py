# * From husky-assembly-teleop at monitor commit 50c04fc6:
# * - `husky_assembly_teleop/plugins/base_planner/follow.py`: XICR_SPREAD, `thinned`, `xicr_range`, verbatim.
# * - `husky_assembly_teleop/plugins/base_planner/path.py`: MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED.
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

#: How far the true turning centre may be from the follower model's, either way, metres, as crl_husky's xICR.
XICR_SPREAD = 0.05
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


def simulated(poses, model: dict, spread: float) -> list[tuple[float, np.ndarray, str]]:
    """Drive `poses` with the follower, the base's true xICR at the model's and `spread` either side of it.

    Args:
        poses: (x, y, yaw) base_footprint waypoints as sent to the follower.
        model: The follower's robot model (`robot_model`).
        spread: How far the true xICR may be from the model's, metres.

    Returns:
        list[tuple[float, np.ndarray, str]]: Per xICR, lowest first: the xICR, the base's (x, y, yaw) every control
        cycle, and "" if the follower finished, else why not.
    """
    followed = _crl_husky()[0]
    low, high = xicr_range(model["xICR"], spread)
    return [(float(x_icr), *followed(poses, x_icr, model, MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED))
            for x_icr in sorted({low, model["xICR"], high})]
