"""The monitor's arm plan margins: how far a planned held path keeps from each pair of parts.

The numbers and the clamp rule are the monitor's (teleop ``shared/planner/plan_margins.ARM_PLAN_MARGINS`` and
``RESOLUTION``, ``shared/assembly_planning/tamp_route.HELD_PLAN_MARGINS``, ``OWN_ARM_MARGIN`` and
``Route.held_margins``), so a carry planned ahead keeps what the live held transfer keeps:

- every pair keeps ``PLAN_MARGIN``, the robot's own parts against each other too;
- a pair with the floor keeps ``FLOOR_MARGIN``;
- a tool against the links of its own arm keeps ``OWN_ARM_MARGIN`` only: the bar's pose sets the wrists, and a
  wrist link sits a millimetre or two from its tool in many held postures;
- a tool against the wrist_1 link of its own arm keeps ``WRIST_1_MARGIN`` (tamp's own rule, not yet teleop's): a
  carry then ends with wrist_3 on the side the arms' way home can leave;
- at a loading posture a tool keeps ``LOADING_WRIST_1_ROOM`` from that link (tamp's own rule too), so the monitor's
  travel to load can reach the posture;
- a pair that is closer at the path's start or goal keeps a little less than it has at the nearer one, rounded down
  to ``RESOLUTION`` (a clamp); 0 is contact only.

! Change a number or the rule here and in teleop together.

Parts are named as the core's ``SearchCheck`` names them in a planner's world (``sampling._PlacedWorld``): the
robot's links ``robot/<link>``, tools and bodies by their names in the cell.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from husky_assembly_tamp.motion_planner.floor import FLOOR

#: What a pair keeps unless a rule below or a clamp says otherwise, metres (teleop ``clearance.PLAN_DISTANCE``).
PLAN_MARGIN = 0.01
#: What a pair with the floor keeps, metres (teleop ``clearance.FLOOR_PLAN_DISTANCE``).
FLOOR_MARGIN = 0.05
#: What a tool keeps from the links of its own arm, metres (teleop ``tamp_route.OWN_ARM_MARGIN``).
OWN_ARM_MARGIN = 0.0005
#: What a tool keeps from the wrist_1 link of its own arm, metres. On each arm wrist_3 has a band about 70 deg wide
#: in which the tool passes wrist_1 at 0.9 mm (left) or 1.1 mm (right) at best, whatever wrist_2 is: a path keeping
#: 1.5 mm, the next step of ``RESOLUTION`` above that, cannot turn wrist_3 through the band. The monitor's way home
#: cannot either: it keeps teleop's ``ARM_PLAN_MARGINS`` (``clearance.PLAN_DISTANCE``, 1 cm), clamped to 1.5 mm for
#: this pair where a carry had ended 1.6 to 2 mm past the band, and then has no path.
WRIST_1_MARGIN = 0.0015
#: What a tool keeps from the wrist_1 link of its own arm at a loading posture, metres: the monitor's travel to load
#: keeps ``PLAN_MARGIN`` for this pair unless the posture clamps it, and closer than this wrist_3 can sit behind the
#: band, where no path of the travel reaches it (B168: 1.5 mm, no path; 30 mm on the near side, a path in 11 s).
LOADING_WRIST_1_ROOM = PLAN_MARGIN
#: The link's name ends with this.
WRIST_1_LINK = "wrist_1_link"
#: How finely a clamp rounds down the margin of a pair closer than usual at an end, metres (teleop
#: ``plan_margins.RESOLUTION``).
RESOLUTION = 0.0005
#: The classes of pairs a path's least distances are reported by (:func:`pair_class`).
PAIR_CLASSES = ("self", "tool_own_arm", "held_robot", "robot_built", "held_built", "floor", "other_robots", "held")

Pair = FrozenSet[str]


def is_floor(part: str) -> bool:
    """Whether a part is tamp's floor slab (``floor.FLOOR``)."""
    return part == FLOOR


def clamp_margin(distance: float) -> float:
    """What a pair keeps that is ``distance`` apart at an end: strictly below it, so the end itself stays clear (a
    point at its margin is a hit), rounded down to ``RESOLUTION``; at least 0."""
    return max(0.0, math.floor((distance - 1e-6) / RESOLUTION) * RESOLUTION)


class ArmPlanMargins:
    """The margins in one world: what each pair keeps usually, how close the pairs are at a posture, and what they
    keep on a path between two ends.

    Attributes:
        parts (List[str]): every part a check of the world can name: the robot's links, the shown tools and bodies.
        floor (List[str]): the parts that are floor.
        own_arm (Dict[Pair, float]): each tool against each link of its own arm -> ``OWN_ARM_MARGIN``, against
            its wrist_1 link ``WRIST_1_MARGIN``.
    """

    def __init__(self, world: Any, joint_names: Sequence[str], floor: Callable[[str], bool] = is_floor) -> None:
        """
        Args:
            world: the placed world (``sampling._PlacedWorld`` or the core's mirror: ``state``, ``cell``,
                ``robot_id``, ``search_check``).
            joint_names (Sequence[str]): the joints a path changes, in the order of the values measured.
            floor (Callable[[str], bool]): whether a part is floor; the monitor adds its lab floor.
        """
        self.world, self.names = world, list(joint_names)
        state, robot = world.state, world.robot_id
        self.parts = ([f"{robot}/{link.name}" for link in world.cell.robot_model.links]
                      + [name for name, tool in state.tool_states.items() if not tool.is_hidden]
                      + [name for name, body in state.rigid_body_states.items() if not body.is_hidden])
        self.floor = [part for part in self.parts if floor(part)]
        self._floor = {frozenset((part, other)): FLOOR_MARGIN for part in self.floor for other in self.parts
                       if other != part}
        # * A tool's own arm: the links named as its flange up to the last underscore ("left_ur_arm_").
        arms = {name: f"{robot}/{world.cell.get_end_effector_link_name(tool.attached_to_group).rsplit('_', 1)[0]}_"
                for name, tool in state.tool_states.items() if tool.attached_to_group is not None}
        self.own_arm = {frozenset((tool, part)): WRIST_1_MARGIN if part.endswith(WRIST_1_LINK) else OWN_ARM_MARGIN
                        for tool, arm in arms.items() for part in self.parts if part.startswith(arm)}
        self._measure = None

    def usual(self, first: str, second: str) -> float:
        """What a pair keeps unless clamped, metres."""
        pair = frozenset((first, second))
        return self.own_arm.get(pair, self._floor.get(pair, PLAN_MARGIN))

    def unclamped(self) -> Dict[str, Any]:
        """The ``SearchCheck`` keywords of the usual margins, no pair clamped."""
        return {"margin": PLAN_MARGIN, "pair_margins": {**self._floor, **self.own_arm}}

    def distances(self, conf: Sequence[float]) -> Dict[Pair, float]:
        """Every pair closer at these joint values than ``PLAN_MARGIN`` (the floor's: ``FLOOR_MARGIN``), with how
        close, metres, as PyBullet measures it; a tool and its own arm are measured up to ``PLAN_MARGIN`` too.

        ! Leaves the world at ``conf``; a ``fast_collision_fn`` check places it again by itself.
        """
        if self._measure is None:
            self._measure = self.world.search_check(self.names, PLAN_MARGIN, pair_margins=self._floor)
        return {frozenset(pair): float(distance) for pair, distance in self._measure.distances(conf).items()}

    def clamped(self, *ends: Mapping[Pair, float]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """The margins of a path between ends that are as close as ``ends`` say (:meth:`distances` of each).

        Returns:
            Tuple[Dict[str, Any], List[Dict[str, Any]]]: the ``SearchCheck`` keywords (``margin``,
            ``pair_margins``), and the clamps, closest first: per pair closer than usual at an end ``pair`` (its
            two names, sorted), ``kept_mm``, ``usual_mm`` and ``own_arm`` (a tool and a link of its own arm). A
            tool and its own arm are clamped only when closer than what they usually keep (``own_arm``).
        """
        kept: Dict[Pair, float] = {}
        for end in ends:
            for pair, distance in end.items():
                margin = clamp_margin(distance)
                kept[pair] = min(kept.get(pair, margin), margin)
        pair_margins, clamps = {**self._floor, **self.own_arm}, []
        for pair, margin in kept.items():
            usual = self.usual(*pair)
            if margin < usual:
                pair_margins[pair] = margin
                clamps.append({"pair": sorted(pair), "kept_mm": 1e3 * margin, "usual_mm": 1e3 * usual,
                               "own_arm": pair in self.own_arm})
        clamps.sort(key=lambda clamp: (clamp["kept_mm"], clamp["pair"]))
        return {"margin": PLAN_MARGIN, "pair_margins": pair_margins}, clamps

    def wrist_1_room(self, near: Mapping[Pair, float]) -> Tuple[float, str]:
        """How close a tool is to the wrist_1 link of its own arm among the pairs ``near`` (:meth:`distances` of a
        posture), metres, and that tool; ``(inf, "")`` when none is within the reach measured, ``PLAN_MARGIN``."""
        return min(((distance, next(part for part in pair if not part.endswith(WRIST_1_LINK)))
                    for pair, distance in near.items()
                    if pair in self.own_arm and any(part.endswith(WRIST_1_LINK) for part in pair)),
                   default=(math.inf, ""))

    def pair_class(self, first: str, second: str) -> str:
        """The class of a pair, one of ``PAIR_CLASSES``: ``self`` (the robot's links and tools against each other),
        ``tool_own_arm`` (a tool and a link of its own arm), ``held_robot`` (what the arms carry against the
        robot), ``robot_built`` and ``held_built`` (against standing bodies), ``floor`` (anything against the
        floor), ``other_robots`` (against a standing tool: another robot) and ``held`` (carried bodies against
        each other)."""
        if frozenset((first, second)) in self.own_arm:
            return "tool_own_arm"
        kinds = sorted(self._kind(part) for part in (first, second))
        if "floor" in kinds:
            return "floor"
        if "other" in kinds:
            return "other_robots"
        return {("robot", "robot"): "self", ("held", "robot"): "held_robot", ("held", "held"): "held",
                ("built", "robot"): "robot_built", ("built", "held"): "held_built"}.get(tuple(kinds), "robot_built")

    def _kind(self, part: str) -> str:
        state = self.world.state
        if part in self.floor:
            return "floor"
        if part in state.tool_states:
            return "robot" if state.tool_states[part].attached_to_group is not None else "other"
        if part in state.rigid_body_states:
            return "held" if state.rigid_body_states[part].attached_to_link else "built"
        return "robot"


def arm_plan_margins(*ends: Sequence[float], floor: Callable[[str], bool] = is_floor,
                     kept: Optional[List[Dict[str, Any]]] = None) -> Callable[[Any, Sequence[str]], Dict[str, Any]]:
    """``api.plan_constrained_dual_arm``'s ``search_margins`` for a path between ``ends``: the monitor's arm plan
    margins, clamped where an end is closer.

    Args:
        *ends (Sequence[float]): the path's start and goal, twelve joints each in the planner's order.
        floor (Callable[[str], bool]): whether a part is floor.
        kept (Optional[List[Dict[str, Any]]]): gets the clamps (:meth:`ArmPlanMargins.clamped`), replacing what
            it holds, each time the planner asks.

    Returns:
        Callable[[Any, Sequence[str]], Dict[str, Any]]: the planner's world and joint names -> the check's margins.
    """
    def margins(world: Any, joint_names: Sequence[str]) -> Dict[str, Any]:
        rules = ArmPlanMargins(world, joint_names, floor)
        keywords, clamps = rules.clamped(*(rules.distances(end) for end in ends))
        if kept is not None:
            kept[:] = clamps
        return keywords

    return margins


def least_distances(rules: ArmPlanMargins, path: Sequence[Sequence[float]], step_rad: float = 0.005,
                    reach: float = 0.06,
                    pair_class: Optional[Callable[[str, str], str]] = None) -> Dict[str, Dict[str, Any]]:
    """The least distance of each class of pairs along a path, measured at its rows and between them.

    Args:
        rules (ArmPlanMargins): the world's margins (its world is left at the path's last row).
        path (Sequence[Sequence[float]]): the rows, joints in the order of ``rules.names``.
        step_rad (float): the largest joint step between two measured postures, radians.
        reach (float): pairs are measured up to this, metres.
        pair_class (Optional[Callable[[str, str], str]]): names a pair's class in place of ``rules.pair_class``.

    Returns:
        Dict[str, Dict[str, Any]]: per class with a pair within ``reach`` (``PAIR_CLASSES``): ``mm``, ``pair``
        (its two names) and ``row`` (the row it follows or is at).
    """
    import numpy as np

    wide = rules.world.search_check(rules.names, reach, reach)
    least: Dict[str, Dict[str, Any]] = {}

    def see(conf: Sequence[float], row: int) -> None:
        for pair, distance in wide.distances(conf).items():
            name = (pair_class or rules.pair_class)(*pair)
            if name not in least or 1e3 * distance < least[name]["mm"]:
                least[name] = {"mm": 1e3 * float(distance), "pair": sorted(pair), "row": row}

    rows = np.asarray(path, dtype=float)
    see(rows[0], 0)
    for row, (here, there) in enumerate(zip(rows[:-1], rows[1:])):
        count = max(1, int(np.ceil(np.max(np.abs(there - here)) / step_rad)))
        for k in range(1, count + 1):
            see(here + (there - here) * k / count, row)
    return least
