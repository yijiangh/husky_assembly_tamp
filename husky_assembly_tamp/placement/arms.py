"""A robot's arms as the placement code needs them, and what moves with the base."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass(frozen=True)
class Arm:
    """One arm.

    Attributes:
        name: Its key in a pose's flange targets, e.g. "left", "right"; a support robot's only arm: "arm".
        group: Its planning group, base to flange.
        ssik: Its analytical solver, a key of `keyframe.config.SSIK_ARM_BUILD` ("left", "right", "alice", "belle").
        joints: Its six joints, base to flange.
        end_link: The link its targets are for (tool0).
        lower, upper: The joint limits, radians.
    """

    name: str
    group: str
    ssik: str
    joints: Tuple[str, ...]
    end_link: str
    lower: Tuple[float, ...]
    upper: Tuple[float, ...]


def arm(robot_cell, name: str, group: str, ssik: Optional[str] = None) -> Arm:
    """An arm of a loaded compas_fab robot cell.

    Args:
        ssik: Its solver; None: `name`. ! Built from one robot's calibrated URDF: on another URDF its answers miss.
    """
    joints = tuple(robot_cell.get_configurable_joint_names(group))
    limits = [robot_cell.robot_model.get_joint_by_name(joint).limit for joint in joints]
    return Arm(name, group, ssik or name, joints, robot_cell.get_end_effector_link_name(group),
               tuple(limit.lower for limit in limits), tuple(limit.upper for limit in limits))


def dual_arms(robot_cell) -> Tuple[Arm, Arm]:
    """Cindy's left and right arm, their planning groups from the cell's semantics."""
    from husky_assembly_tamp.keyframe.dual_arm_ik import resolve_arm_groups  # noqa: PLC0415

    left, right = resolve_arm_groups(robot_cell)
    return arm(robot_cell, "left", left), arm(robot_cell, "right", right)


@dataclass(frozen=True)
class BaseGroups:
    """How each part moves when the base moves, the arms following their targets (`base_groups`).

    "arm": the moving arm links (shoulder to wrist 2) and what hangs on them. "body": the links no arm joint moves
    (base link, bulkhead, wheels, the arm mounts) and what hangs on them: they move rigidly with the base. "world":
    the rest -- the scene, other robots, and the links after each arm's last joint (wrist 3, flange, tool0) with the
    tools and the carried bar, which sit at their flange targets.

    Attributes:
        arm, body: The part names of those two groups, e.g. "robots/cindy/left_ur_arm_forearm_link".
    """

    arm: frozenset
    body: frozenset

    def group(self, part: str) -> str:
        """ "arm", "body" or "world"."""
        return "arm" if part in self.arm else "body" if part in self.body else "world"

    def depends(self, a: str, b: str) -> bool:
        """True when the pair's distance changes with the base: any pair with an arm part, and body against world.

        Two world parts stay where they are, up to the IK tolerance; two body parts move together.
        """
        ga, gb = self.group(a), self.group(b)
        return "arm" in (ga, gb) or ga != gb


def base_groups(robot_id: str, model, arms: Sequence[Sequence[str]], state) -> BaseGroups:
    """Each part's `BaseGroups` group: the test of whether a pair's distance changes when the base moves.

    Args:
        robot_id: E.g. "robots/cindy"; links are named "<robot_id>/<link>".
        model: The robot's compas_robots model.
        arms: Each arm's six joints, base to flange.
        state: A compas_fab state of the robot's cell: which bodies hang on which links.
    """
    def below(joint: str) -> set:
        """The link a joint moves and every link after it."""
        names, todo = set(), [model.get_joint_by_name(joint).child.link]
        while todo:
            name = todo.pop()
            names.add(f"{robot_id}/{name}")
            todo.extend(after.child.link for after in model.get_link_by_name(name).joints)
        return names

    arm = set().union(*(below(joints[0]) - below(joints[-1]) for joints in arms))
    at_target = set().union(*(below(joints[-1]) for joints in arms))
    body = {f"{robot_id}/{link.name}" for link in model.links} - arm - at_target
    # ? A body hanging on a link moves with that link: with the arm, or rigidly with the base.
    hung = {name: f"{robot_id}/{item.attached_to_link}" for name, item in state.rigid_body_states.items()
            if item.attached_to_link}
    arm |= {name for name, link in hung.items() if link in arm}
    body |= {name for name, link in hung.items() if link in body}
    return BaseGroups(frozenset(arm), frozenset(body))
