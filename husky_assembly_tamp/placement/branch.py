"""One arm on one IK branch: Newton's method onto a target, and the test that it stayed on the branch.

Any 6R UR-type arm of a compas_fab PyBullet client, by joint and link name: Cindy's two, a support robot's one. The
robot's base must already stand where it should in PyBullet (`set_base`).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

#: Where |sin| of the elbow (q3) or of wrist 2 (q5) is below sin 2 degrees, the arm is near a singular pose.
SINGULAR_SIN = float(np.sin(np.radians(2.0)))
#: Where the arm Jacobian's determinant falls below this share of the seed's, it is near a singular pose.
SINGULAR_DET_SHARE = 0.1
#: Following a branch: Newton's method on PyBullet's forward kinematics and Jacobian, from the seed's joints. Its
#: tolerance (metres and radians), its iterations, and the largest joint step per iteration (radians). Measured
#: 2026-11-20: compas_fab's iterative IK needs ~1000 iterations (200-400 ms per pose) for 1e-5 m, and at 1e-4 m its
#: error would swamp a 2 mm finite difference; Newton gets from 15 mm to 1e-7 in 3 iterations, where PyBullet's own
#: link poses stop being more precise. 1e-6 keeps the finite differences' noise near 0.1 %.
NEWTON_TOL, NEWTON_ITERATIONS, NEWTON_MAX_STEP_RAD = 1.0e-6, 25, 0.3


def set_base(client, frame_mm) -> None:
    """Stand the planned robot at a base frame (4, 4), translation in mm: PyBullet's robot body alone.

    What the robot carries is not moved; whatever measures distances there poses that itself.
    """
    import pybullet  # noqa: PLC0415
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    matrix = np.array(frame_mm, dtype=float)
    pybullet.resetBasePositionAndOrientation(client.robot_puid, (matrix[:3, 3] / 1000.0).tolist(),
                                             Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
                                             physicsClientId=client.client_id)


def wrapped(angles):
    """Angles wrapped to [-pi, pi)."""
    return (np.asarray(angles, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def branch_change(values: Sequence[float], seed: Sequence[float], lower: Sequence[float], upper: Sequence[float],
                  max_rad: float, det: Optional[float] = None, det_seed: Optional[float] = None) -> str:
    """Why one arm's joints are no longer on the seed's IK branch, or "" if they are.

    A UR-type arm (not cuspidal) has 8 branches, told apart by three signs: of sin q3 (elbow), of sin q5 (wrist 2)
    and, with those two, of the arm Jacobian's determinant (shoulder). The branches meet continuously where a sign
    goes through 0 (q3 or q5 at 0 or pi, the wrist centre on the shoulder axis), so a warm IK can slide from one onto
    the other without a jump. So each sign is tested, with a band around 0 where the arm is near singular (which
    also keeps the finite differences away from where they blow up). On the calibrated arm the singular set is
    det J = 0, not exactly q3 = 0 or q5 = 0; the bands cover that small offset. A joint farther than `max_rad` from
    the seed is refused too.

    Args:
        values, seed: The arm's six joints in UR order (shoulder pan ... wrist 3), radians.
        lower, upper: The six joint limits.
        max_rad: The farthest any joint may be from the seed, radians, wrapped.
        det, det_seed: The arm Jacobian's determinant here and at the seed (`arm_jacobian_det`); None skips it.

    Returns:
        str: e.g. "elbow (it would flip)", "wrist (near a singular pose)", "shoulder (near a singular pose)",
        "configuration (it would switch)", "joints (one would leave its limits)"; "" when on the branch.
    """
    q, q0 = np.asarray(values, dtype=float), np.asarray(seed, dtype=float)
    for index, name in ((2, "elbow"), (4, "wrist")):
        here, there = float(np.sin(q[index])), float(np.sin(q0[index]))
        if np.sign(here) != np.sign(there):
            return f"{name} (it would flip)"
        if abs(here) < SINGULAR_SIN:
            return f"{name} (near a singular pose)"
    if det is not None and det_seed is not None and det_seed != 0.0:
        if np.sign(det) != np.sign(det_seed):
            return "shoulder (it would flip)"
        if abs(det) < SINGULAR_DET_SHARE * abs(det_seed):
            return "shoulder (near a singular pose)"
    if float(np.max(np.abs(wrapped(q - q0)))) > max_rad:
        return "configuration (it would switch)"
    if np.any(q < np.asarray(lower, dtype=float)) or np.any(q > np.asarray(upper, dtype=float)):
        return "joints (one would leave its limits)"
    return ""


def _arm_pose_and_jacobian(client, joint_names: Sequence[str], end_link: str, values: Sequence[float]):
    """Pose the arm in PyBullet; return the end link's world frame (position, 3x3 rotation) and its 6x6 Jacobian.

    The Jacobian's linear half is taken at the end link's own origin (PyBullet's `localPosition` is relative to the
    link's centre of mass), its angular half in world axes; columns in `joint_names` order.
    """
    import pybullet  # noqa: PLC0415

    body, cid = client.robot_puid, client.client_id
    for name, value in zip(joint_names, values):
        pybullet.resetJointState(body, client.robot_joint_puids[name], float(value), physicsClientId=cid)
    link = client.robot_link_puids[end_link]
    state = pybullet.getLinkState(body, link, computeForwardKinematics=True, physicsClientId=cid)
    inertial = np.array(pybullet.getMatrixFromQuaternion(state[3])).reshape(3, 3)
    origin_in_com = (-inertial.T @ np.asarray(state[2], dtype=float)).tolist()
    movable = [j for j in range(pybullet.getNumJoints(body, physicsClientId=cid))
               if pybullet.getJointInfo(body, j, physicsClientId=cid)[2] != pybullet.JOINT_FIXED]
    positions = [pybullet.getJointState(body, j, physicsClientId=cid)[0] for j in movable]
    zeros = [0.0] * len(movable)
    linear, angular = pybullet.calculateJacobian(body, link, origin_in_com, positions, zeros, zeros,
                                                 physicsClientId=cid)
    # ? compas_fab loads the robot with a free base; PyBullet fixes it only because the root link has no mass. Had
    #   it a mass, the Jacobian would start with 6 base columns: skip whatever comes before the joints.
    offset = len(linear[0]) - len(movable)
    columns = [offset + movable.index(client.robot_joint_puids[name]) for name in joint_names]
    # ! PyBullet gives a fixed-base robot's Jacobian in the axes of its base, not the world's: turn both halves.
    #   Without it Newton's error shrinks only by 2 sin(heading / 2) per step, and grows once the base is turned past
    #   60 degrees.
    base = np.array(pybullet.getMatrixFromQuaternion(
        pybullet.getBasePositionAndOrientation(body, physicsClientId=cid)[1])).reshape(3, 3)
    jacobian = np.vstack([base @ np.asarray(linear)[:, columns], base @ np.asarray(angular)[:, columns]])
    rotation = np.array(pybullet.getMatrixFromQuaternion(state[5])).reshape(3, 3)
    return np.asarray(state[4], dtype=float), rotation, jacobian


def arm_jacobian_det(client, joint_names: Sequence[str], end_link: str, values: Sequence[float]) -> float:
    """The determinant of one arm's 6x6 Jacobian (linear over angular) at these joints, from PyBullet.

    It does not depend on where the base stands (a rotation of both halves has determinant 1) nor on the point the
    linear half is taken at (that adds a multiple of the angular rows), so the world may be posed anywhere.

    Args:
        client: The planner's compas_fab PyBullet client.
        joint_names: The arm's six joints, in order.
        end_link: The link the Jacobian is taken at, e.g. "left_ur_arm_tool0".
        values: The six joint values.
    """
    return float(np.linalg.det(_arm_pose_and_jacobian(client, joint_names, end_link, values)[2]))


def follow_arm(client, joint_names: Sequence[str], end_link: str, seed: Sequence[float],
               target) -> Optional[Tuple[list, float]]:
    """One arm's joints that put `end_link` on `target`, by Newton's method from `seed`, with the arm Jacobian's
    determinant there (`arm_jacobian_det`); None if it does not converge.

    The robot's base must already stand where it should in PyBullet (`set_base`). Each iteration
    solves J dq = e, e the 6-D error (position, rotation vector), with the step capped at `NEWTON_MAX_STEP_RAD`. From a
    seed on the same branch this converges quadratically to the solution on that branch.

    Args:
        client: The planner's compas_fab PyBullet client.
        joint_names: The arm's six joints, in order.
        end_link: The link to place, e.g. "left_ur_arm_tool0".
        seed: The six joints to start from, radians.
        target: The link's world frame, a compas `Frame` in metres.
    """
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    point = np.asarray(target.point, dtype=float)
    x, y = np.asarray(target.xaxis, dtype=float), np.asarray(target.yaxis, dtype=float)
    wanted = np.column_stack([x, y, np.cross(x, y)])
    q = np.asarray(seed, dtype=float).copy()
    for _ in range(NEWTON_ITERATIONS):
        position, rotation, jacobian = _arm_pose_and_jacobian(client, joint_names, end_link, q)
        error = np.concatenate([point - position, Rotation.from_matrix(wanted @ rotation.T).as_rotvec()])
        if float(np.max(np.abs(error))) < NEWTON_TOL:
            return q.tolist(), float(np.linalg.det(jacobian))
        try:
            dq = np.linalg.solve(jacobian, error)
        except np.linalg.LinAlgError:
            return None
        largest = float(np.max(np.abs(dq)))
        q = q + (dq * (NEWTON_MAX_STEP_RAD / largest) if largest > NEWTON_MAX_STEP_RAD else dq)
    return None
