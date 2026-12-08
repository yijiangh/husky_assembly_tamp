"""Whether the movements after a bar's carry can follow from the posture the carry ends in.

A carry planned to the goal flange poses may end in another arm posture than the authored one (another IK branch,
or a joint a whole turn away). The insert and the retreat after it then need joints of their own: `FollowOn` plans
both as straight moves from that posture, in their own scenes, and keeps the joints they end in. Both must also
keep the robot's own parts `OWN_PARTS_ROOM` apart, and its arm links `LINK_ROOM` from the floor and from what
stands: live the base stands a little off, and the arms bend to make up.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from husky_assembly_tamp.benchmark.process_export import (
    RELEASE_CODE,
    action_id,
    attach_to_left,
    carry_movement,
    goal_link_poses,
    jointing_action,
    refresh_world_poses,
    require_core,
)
from husky_assembly_tamp.motion_planner import api
from husky_assembly_tamp.motion_planner.floor import ARM_LINK_MARK, floor_added
from husky_assembly_tamp.motion_planner.holding_prm.sampling import _PlacedWorld
from husky_assembly_tamp.motion_planner.plan_margins import PLAN_MARGIN, ArmPlanMargins, least_distances

#: How far the robot's own links and tools keep from each other along the insert and the retreat, metres: the arm
#: plan margin; two links of one arm are left out. An insert that passes with less fails once the base stands off
#: its planned pose: B39's lost 3.3 mm between an upper arm and the bulkhead per 0.5 deg of base yaw, so this is
#: room for about 1.5 deg.
OWN_PARTS_ROOM = PLAN_MARGIN
#: How far the arms' links keep from the floor and from what stands (ground, built bars and their joints) along the
#: insert and the retreat, metres. B20's carry ended with a forearm 32.5 mm over the floor before a 30 mm insert
#: down, 3.6 mm left as planned, and failed with the base 12 mm low. A base 15 mm low takes up to 15 mm; the rest
#: is for its turn. Not more: Rhino's own postures keep as little as 21.9 mm (B43), and none of them is refused.
#: ! The tools are not asked about: at Rhino's postures they pass 2.4 mm from the mate's joint.
LINK_ROOM = 0.02
#: Up to where the arm links' room is measured, metres: an end's room is told up to this (`FollowOn.room_at`).
ROOM_REACH = 0.10


class FollowOn:
    """Plans a bar's insert, then its retreat, from a given end posture of the carry.

    ! It has its own PyBullet world, so it can be asked while a carry is being planned in another.

    Attributes:
        keyframes: per accepted posture, in the order asked: its twelve joints, and the joints the insert and the
            retreat end in, all in the planner's joint order; `room_m`: the least its arm links keep from the floor
            and from what stands along the two moves, metres, at most `ROOM_REACH`.
        seconds: time spent in the checks so far.
    """

    def __init__(self, process, bar_id: str, joint_names_12: Sequence[str], base=None,
                 log: Optional[Callable[[str], None]] = None) -> None:
        """Find the two movements and open the world.

        Args:
            process: The process.
            bar_id: The bar, e.g. "B21".
            joint_names_12: The twelve arm joints, left six then right six.
            base: The acting robot's base, if not the planned one.
            log: Gets a line per check.

        Raises:
            ValueError: The process has no straight, coupled insert after the carry, or no straight retreat in the
                bar's release action.
        """
        require_core()
        from scaffolding_assembly_core.mirrors.compas_fab import CompasFabMirror

        self.process, self.names, self.base, self.log = process, list(joint_names_12), base, log
        self.action = jointing_action(process, bar_id)
        self.robot = self.action.robot
        after = self.action.movements[self.action.movements.index(carry_movement(self.action)) + 1:]
        inserts = [m for m in after if m.arms and m.path == "linear" and m.coupled]
        release = process.actions.get(action_id(bar_id, RELEASE_CODE))
        retreats = [m for m in (release.movements if release is not None else ()) if m.arms and m.path == "linear"]
        if not inserts or not retreats:
            raise ValueError(f"{self.action.id}: no straight insert after the carry, or no straight retreat in "
                             f"{action_id(bar_id, RELEASE_CODE)}")
        self.insert, self.retreat = inserts[0], retreats[0]
        # The carried bar and its joint halves: after the release they stand, next to the tools and the arms.
        self.own = {self.action.bar, *process.halves_of(self.action.bar)}
        self.mirror = CompasFabMirror(self.robot)
        self.keyframes: List[Dict[str, List[float]]] = []
        self.seconds = 0.0

    def _state(self, movement, joints: Sequence[float], held: bool):
        """Sync the world to a movement's start with the robot at these joints, and give its state."""
        scene = self.process.scene_at(movement)
        robot = scene.robots[self.robot]
        robot.joints = {**robot.joints, **dict(zip(self.names, (float(v) for v in joints)))}
        robot.unmeasured = frozenset()
        robot.enabled = True
        if self.base is not None:
            robot.base, robot.base_tracked = self.base, True
        refresh_world_poses(scene)
        if held:
            attach_to_left(scene, self.process, self.action, movement)
        self.mirror.sync(scene)
        return self.mirror.state

    def _goal(self, movement) -> Dict[str, Any]:
        """A movement's two goal flange poses as compas frames."""
        from scaffolding_assembly_core.mirrors.compas import frame_from_pose

        return {side: frame_from_pose(pose) for side, pose in goal_link_poses(movement, self.robot).items()}

    @staticmethod
    def _why(report: Dict[str, Any]) -> str:
        """A failed straight move's cause, from the planner's report."""
        rejected = sorted(set(report.get("rejected_by") or ()))
        cause = report.get("reason", "no path") + (f" ({', '.join(rejected)})" if rejected else "")
        return f"{cause} at waypoint {report.get('waypoint')} of {report.get('n_waypoints')}"

    def _asked(self, rules: ArmPlanMargins, first: str, second: str) -> str:
        """What a pair is asked about for: "self" (the robot's own parts), "link" (an arm link against the floor or
        a standing body that is not the carried bar's own) or "" (not asked about).

        Two links of one arm are not asked about: how close they are hardly changes with where the base stands
        (Rhino's posture for B22 has a forearm 8.4 mm from its wrist_3)."""
        name = rules.pair_class(first, second)
        links = [part for part in (first, second) if part.startswith("robot/") and ARM_LINK_MARK in part]
        if name in ("floor", "robot_built"):
            return "link" if len(links) == 1 and not {first, second} & self.own else ""
        one_arm = len(links) == 2 and links[0].split(ARM_LINK_MARK)[0] == links[1].split(ARM_LINK_MARK)[0]
        return "self" if name == "self" and not one_arm else ""

    def _too_close(self, planner, state, trajectory) -> Tuple[str, float]:
        """Where a planned straight move leaves too little room, in words ("" when it leaves enough), and the least
        room of the arms' links to the floor and to what stands along it, metres, at most `ROOM_REACH`.

        Too little is the robot's own parts closer than `OWN_PARTS_ROOM`, or an arm link closer than `LINK_ROOM` to
        the floor or to a standing body that is not the carried bar's own (`_asked`). A tool against its own arm
        is not asked about (it sits closer in most postures), nor are the tools against what stands, nor other
        robots.

        Args:
            planner: The lent planner the move was planned with.
            state: The state the move starts in.
            trajectory: The planned move.
        """
        rows = [[float(v) for v in point.joint_values] for point in trajectory.points]
        with floor_added(planner, state) as on_floor:
            # The planner leaves its world anywhere: place it at the start again before measuring.
            planner.set_robot_cell_state(on_floor)
            rules = ArmPlanMargins(_PlacedWorld(planner, on_floor), self.names)
            least = least_distances(rules, rows, reach=ROOM_REACH,
                                    pair_class=lambda first, second: self._asked(rules, first, second))
        room = min(ROOM_REACH, 1e-3 * least["link"]["mm"]) if "link" in least else ROOM_REACH
        for name, wanted, what in (("self", OWN_PARTS_ROOM, "the robot's own parts keep"),
                                   ("link", LINK_ROOM, "an arm link keeps")):
            closest = least.get(name)
            if closest is not None and 1e-3 * closest["mm"] < wanted:
                return (f"{what} only {closest['mm']:.1f} mm of {1e3 * wanted:g} mm "
                        f"({' - '.join(closest['pair'])}, after waypoint {closest['row']} of {len(rows)})"), room
        return "", room

    def __call__(self, conf12: Sequence[float]) -> str:
        """Whether the insert and the retreat can be planned from these joints, the robot's own parts kept apart.

        Args:
            conf12: The carry's end posture, twelve joints.

        Returns:
            str: "" when both are planned (their end joints are then in `keyframes`), else which one failed and why.
        """
        started = perf_counter()
        try:
            verdict = self._check(np.asarray(conf12, dtype=float))
        finally:
            self.seconds += perf_counter() - started
        if self.log is not None:
            self.log(f"  [follow-on] {'insert and retreat follow' if not verdict else verdict}")
        return verdict

    def _check(self, conf12: np.ndarray) -> str:
        """The two plans; see `__call__`."""
        report: Dict[str, Any] = {}
        state = self._state(self.insert, conf12, held=True)
        with self.mirror.lend() as planner:
            inserted = api.plan_constrained_dual_arm_linear(
                planner, state, active_bar_id=self.action.bar, goal_ee_frames=self._goal(self.insert),
                skip_env_collisions=False, report=report)
            close, room = ("", 0.0) if inserted is None else self._too_close(planner, state, inserted)
        if inserted is None or close:
            return f"insert: {close or self._why(report)}"
        insert_end = [float(v) for v in inserted.points[-1].joint_values]
        report = {}
        state = self._state(self.retreat, insert_end, held=False)
        with self.mirror.lend() as planner:
            retreated = api.plan_dual_arm_linear_independent(
                planner, state, goal_ee_frames=self._goal(self.retreat), skip_env_collisions=False, report=report)
            close, more = ("", 0.0) if retreated is None else self._too_close(planner, state, retreated)
        if retreated is None or close:
            return f"retreat: {close or self._why(report)}"
        self.keyframes.append({"end": conf12.tolist(), "insert": insert_end,
                               "retreat": [float(v) for v in retreated.points[-1].joint_values],
                               "room_m": min(room, more)})
        return ""

    def keyframes_at(self, conf12: Sequence[float], within: float = 1e-4) -> Optional[Dict[str, List[float]]]:
        """The joints the insert and the retreat end in from an accepted posture.

        Args:
            conf12: The posture, twelve joints.
            within: How far (rad, largest joint) an accepted posture may be from it and still count as the same.

        Returns:
            Optional[Dict[str, List[float]]]: `end`, `insert`, `retreat` and `room_m`, or None when no such posture
            was accepted.
        """
        asked = np.asarray(conf12, dtype=float)
        for found in reversed(self.keyframes):
            if np.abs(np.asarray(found["end"]) - asked).max() <= within:
                return found
        return None

    def room_at(self, conf12: Sequence[float]) -> Optional[float]:
        """The least room of the arms' links along the insert and the retreat from an accepted posture, metres, at
        most `ROOM_REACH`; None when no such posture was accepted."""
        found = self.keyframes_at(conf12)
        return None if found is None else float(found["room_m"])

    def close(self) -> None:
        """Close the world."""
        self.mirror.close()
