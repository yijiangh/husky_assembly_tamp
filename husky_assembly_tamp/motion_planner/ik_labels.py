"""Which of its IK solutions a UR arm posture is: three signs per arm.

An arm reaches a flange pose in up to eight ways. They differ in the signs of three measures, each zero at one of the
arm's singularities (the determinant of its Jacobian is a constant times their product):

    shoulder  how far the wrist centre is from the plane through the shoulder's two axes, metres
    elbow     sin(elbow joint)
    wrist     sin(wrist_2 joint)

A motion that keeps away from the singularities keeps all three signs, so two postures with different labels are only
joined through a singularity. The elbow and wrist_2 joints range past half a turn: the half turn each is in is part
of the label, as the same sign a whole turn away is as far.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from husky_assembly_tamp.keyframe import ssik_inprocess
from husky_assembly_tamp.motion_planner.ssik_ik import ARM_SLICE

ELBOW, WRIST_2 = 2, 4  # where the two joints sit among an arm's six


@dataclass(frozen=True)
class ArmLabel:
    """One arm's IK solution.

    Attributes:
        signs (str): the signs of the shoulder, elbow and wrist measures, e.g. ``"+-+"``.
        half_turns (Tuple[int, int]): the half turn the elbow and the wrist_2 joint are in (0 is 0 to 180 degrees).
        measures (Tuple[float, float, float]): the three measures; one near zero is near that singularity.
    """

    signs: str
    half_turns: Tuple[int, int]
    measures: Tuple[float, float, float]

    def same_solution(self, other: "ArmLabel") -> bool:
        """Whether both are the same IK solution: the same signs in the same half turns."""
        return self.signs == other.signs and self.half_turns == other.half_turns

    def to_dict(self) -> Dict[str, Any]:
        """The label as plain data, for a plan's info."""
        return {"signs": self.signs, "half_turns": list(self.half_turns), "measures": list(self.measures)}


def arm_label(arm: str, q6: Sequence[float], artifact_set: Optional[str] = None) -> ArmLabel:
    """The IK solution one arm's joints are.

    Args:
        arm (str): "left" or "right".
        q6 (Sequence[float]): the arm's six joints, kinematic order, radians.
        artifact_set (Optional[str]): which solver set's geometry (None = the calibrated one).

    Returns:
        ArmLabel: its signs, half turns and measures.
    """
    q = np.asarray(q6, dtype=float)
    # * Each column of the Jacobian is a joint's axis line: (a point on it x its direction, its direction).
    jacobian = ssik_inprocess.spatial_jacobian(ssik_inprocess._get_module(arm, artifact_set), q)
    moments, axes = jacobian[:3].T, jacobian[3:].T
    points = np.cross(axes, moments)
    (p1, z1), z2, (p5, z5), (p6, z6) = (points[0], axes[0]), axes[1], (points[4], axes[4]), (points[5], axes[5])
    # The wrist centre: where the wrist_2 and wrist_3 axes meet.
    gap, along = p5 - p6, float(z5 @ z6)
    centre = p5 + (along * float(z6 @ gap) - float(z5 @ gap)) / (1.0 - along * along) * z5
    normal = np.cross(z1, z2)
    measures = (float((centre - p1) @ normal / np.linalg.norm(normal)), float(np.sin(q[ELBOW])),
                float(np.sin(q[WRIST_2])))
    return ArmLabel("".join("+" if value > 0.0 else "-" for value in measures),
                    (int(np.floor(q[ELBOW] / np.pi)), int(np.floor(q[WRIST_2] / np.pi))), measures)


def conf_labels(conf12: Sequence[float], artifact_set: Optional[str] = None) -> Dict[str, ArmLabel]:
    """Each arm's label for twelve joints, left arm first."""
    conf = np.asarray(conf12, dtype=float)
    return {arm: arm_label(arm, conf[ARM_SLICE[arm]], artifact_set) for arm in ("left", "right")}


def same_solutions(conf_a: Sequence[float], conf_b: Sequence[float], artifact_set: Optional[str] = None) -> bool:
    """Whether two twelve-joint postures are the same IK solution on both arms."""
    a, b = conf_labels(conf_a, artifact_set), conf_labels(conf_b, artifact_set)
    return all(a[arm].same_solution(b[arm]) for arm in a)


def labels_info(conf12: Sequence[float], artifact_set: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Both arms' labels as plain data, for a plan's info."""
    return {arm: label.to_dict() for arm, label in conf_labels(conf12, artifact_set).items()}
