"""Every chain of IK branches at a base.

A chain is one IK branch per arm at each of the robot's poses there: for Cindy approach, assembled and retreat, for a
support robot's hold the grasp and its approach. Between the poses the flanges move straight and short, so an arm cannot
change branch: the branches at the first pose fix the rest. From ssik that is up to 8 chains for one arm, 64 for two.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from husky_assembly_tamp.placement.arms import Arm
from husky_assembly_tamp.placement.branch import set_base, wrapped

#: (role, part, part) -> signed metres.
Distances = Dict[Tuple[str, str, str], float]
#: role -> arm name -> the flange's world frame (compas `Frame`, metres).
Targets = Mapping[str, Mapping[str, object]]


def nearest_key(distances: Mapping) -> Optional[tuple]:
    """The key of the smallest distance in a distances dict (`Trial.distances`, `Chain.distances`), or None."""
    return min(distances, key=distances.get) if distances else None


@dataclass
class Chain:
    """One chain of IK branches at a base.

    Attributes:
        joints: Role -> {joint name: radians}, at least the arms' joints.
        distances: (role, part, part) -> signed metres, of the pairs the base can change, up to the band asked for.
    """

    joints: Dict[str, Dict[str, float]]
    distances: Distances

    def lowest(self, band: float) -> float:
        """The smallest distance, metres; `band` when no pair is near."""
        return min(self.distances.values(), default=band)

    def nearest(self) -> Optional[Tuple[str, str, str]]:
        """The (role, part, part) with the smallest distance, or None."""
        return nearest_key(self.distances)

    def per_pose(self, band: float) -> Dict[str, Tuple[float, Optional[Tuple[str, str]]]]:
        """Role -> (its smallest distance, its pair); (`band`, None) where no pair is near."""
        out = {}
        for role in self.joints:
            pair = nearest_key({key[1:]: value for key, value in self.distances.items() if key[0] == role})
            out[role] = (self.distances[(role, *pair)], pair) if pair else (band, None)
        return out


@dataclass
class ChainTable:
    """The chains at a base (`chain_table`).

    Attributes:
        chains: One per combination of the arms' branches at the first pose that carries through the others, in no
            particular order.
        fixed: (role, part, part) -> metres, the overlaps the base cannot change (below 0), e.g. a tool at its target in
            a bar.
    """

    chains: List[Chain]
    fixed: Distances


def ssik_branches(planner, arm: Arm, target) -> List[Dict[str, float]]:
    """Every IK branch of one arm for a flange target, where the robot's base stands in PyBullet now.

    Only the base matters (ssik wants the target in the arm's base link), so no state is pushed into the planner.

    Returns:
        list: Per branch {joint name: radians} of the arm's group; empty when the target is out of reach.
    """
    from husky_assembly_tamp.keyframe import config, ssik_client  # noqa: PLC0415
    from husky_assembly_tamp.keyframe.dual_arm_ik import frame_to_m_matrix, link_world_frame_m  # noqa: PLC0415

    arm_base = frame_to_m_matrix(link_world_frame_m(planner, config.SSIK_ARM_BUILD[arm.ssik][0]))
    names = list(planner.client.robot_cell.zero_configuration(arm.group).joint_names)
    return [dict(zip(names, (float(value) for value in values)))
            for values in ssik_client.solve(arm.ssik, np.linalg.inv(arm_base) @ frame_to_m_matrix(target),
                                            max_solutions=8)]


def _distinct(branches: Sequence[Mapping[str, float]], arm: Arm) -> List[Dict[str, float]]:
    """The branches without repeats."""
    found = {}
    for joints in branches:
        found.setdefault(tuple(round(joints[name], 9) for name in arm.joints), dict(joints))
    return list(found.values())


def _nearest(options: Sequence[Mapping[str, float]], seed: Mapping[str, float], arm: Arm) -> Optional[int]:
    """The branch nearest `seed` by joint distance, whole turns left out; None when there is none.

    ! ssik gives a joint on whatever turn its formulas do, not the same one at two poses (a support arm's shoulder lift:
      269 degrees at the grasp, -78 at the approach, same branch). By plain distance the next pose then goes on with
      another branch, and no straight move joins the two.
    """
    if not options:
        return None
    return int(np.argmin([np.linalg.norm(wrapped([option[name] - seed[name] for name in arm.joints]))
                          for option in options]))


def chain_table(planner, arms: Sequence[Arm], roles: Sequence[str], targets: Targets, worlds: Mapping[str, object],
                base_mm, *, depends: Callable[[str, str], bool], band: float,
                branches: Callable = ssik_branches) -> ChainTable:
    """Every chain at a base, each pose measured once per combination of branches a chain uses.

    Args:
        planner: A compas_fab PyBullet planner with the robot's cell.
        arms: The robot's arms, one or two.
        roles: The poses, in the order the robot goes through them.
        targets: The flanges at each pose.
        worlds: Role -> that pose's `World` (see the package).
        base_mm: The base frame (4, 4), mm.
        depends: (part, part) -> does the base change their distance? (`arms.BaseGroups.depends`)
        band: Distances are listed up to this, metres.
        branches: (planner, arm, target) -> the arm's branches at the base set in PyBullet.
    """
    set_base(planner.client, base_mm)
    found = {role: [_distinct(branches(planner, arm, targets[role][arm.name]), arm) for arm in arms] for role in roles}
    paths = []
    for start in itertools.product(*(range(len(options)) for options in found[roles[0]])):
        path = [start]
        for before, role in zip(roles, roles[1:]):
            path.append(tuple(_nearest(found[role][a], found[before][a][path[-1][a]], arm)
                              for a, arm in enumerate(arms)))
            if None in path[-1]:
                break
        else:
            paths.append(dict(zip(roles, path)))

    def joints(role: str, index: Tuple[int, ...]) -> Dict[str, float]:
        return {name: value for options, i in zip(found[role], index) for name, value in options[i].items()}

    # * One pose after the other: a pose's world is good only until the next one is set up.
    measured, fixed = {}, {}
    for role in roles:
        for index in sorted({path[role] for path in paths}):
            own = measured[(role, index)] = {}
            for (a, b), distance in worlds[role].distances(base_mm, joints(role, index), band).items():
                if depends(a, b):
                    own[(role, a, b)] = float(distance)
                elif distance < 0.0:
                    fixed[(role, a, b)] = float(distance)
    return ChainTable([Chain({role: joints(role, path[role]) for role in roles},
                             {key: value for role in roles for key, value in measured[(role, path[role])].items()})
                       for path in paths], fixed)
