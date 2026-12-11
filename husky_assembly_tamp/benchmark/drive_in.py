"""Whether the robot can drive to a bar's base pose with its arms frozen in a loading posture, the bar held.

The robot takes its loading posture at the operator's station, gets the bar there, and keeps the posture while it
drives to where the carry starts. `DriveIn` asks the monitor's base planner, copied
(`husky_assembly_tamp.base_planner`), for a path of that drive in the scene of the bar's carry, and accepts it only
if the onboard follower, simulated, drives it clear (`base_planner.follow`). Like the monitor, it moves a goal with
little room a little when no path reaches it as given (`lattice.roomier_goal`).

! Importing this module needs the shared core library (`scaffolding_assembly_core`).
! Without crl_husky the follower is not simulated: `DriveIn.followed` is False and its summary says so.
"""
from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
from scaffolding_assembly_core.geometry import shape_mesh
from scaffolding_assembly_core.process.types import GROUND_PREFIX

from husky_assembly_tamp.base_planner.collision import held_bodies
from husky_assembly_tamp.base_planner.follow import XICR_SPREAD, robot_model, thinned, xicr_range
from husky_assembly_tamp.base_planner.lattice import NARROW_MARGIN, Settings, drive_margins, plan_drive
from husky_assembly_tamp.base_planner.path import densify
from husky_assembly_tamp.base_planner.support import BASE_PLAN_DISTANCE, LEAD, POSITION_STEP, yaw_step
from husky_assembly_tamp.base_planner.world import CLEARANCE_LIMIT, PlanningWorld
from husky_assembly_tamp.benchmark.process_export import carry_scene, refresh_world_poses

#: Standing bodies whose lowest point is more than this above the robot's top are left out, metres. No check
#: measures that far up (the planning world's CLEARANCE_LIMIT), and the search's floor map keeps only the topmost
#: surface of each cell, so a beam overhead would hide what stands under it.
OVERHEAD = CLEARANCE_LIMIT
#: Joints closer than this, radians, count as the same posture.
SAME_POSTURE = 1e-4
#: How the search words a direction that ran out of time (`base_planner.lattice._search`).
TIMED_OUT = "no path found in"
#: Seconds the search's second direction gets: a drive the first direction did not find, it seldom finds; the first
#: gets the rest of the time limit (`lattice.Settings.second_limit`).
SECOND_DIRECTION_S = 2.0


class DriveIn:
    """Can the robot drive from the station to a bar's base pose with its arms frozen in a loading posture, bar held?

    ! It has its own PyBullet world, so it can be asked while a carry is being planned in another.
    ! "No path" from the search is a time-out, not a proof: see `timed_out` in `refused`.

    Attributes:
        station: (x, y, yaw) the drive starts at, metres and radians, in the process's world frame.
        goal: (x, y, yaw) of the bar's base pose, where the drive ends.
        asks: How often it was asked; `reused` of those were answered by a path found for an earlier posture.
        seconds: Time spent answering so far; the first answer builds the world.
        refused: Per refused posture, in the order asked: `reason`, `timed_out`, `seconds` and `as_followed`:
            per path its search found that the follower drove into something or did not finish, the `x_icr`,
            `what` and `at` (x, y).
        followed: Whether paths are checked as the follower, simulated, drives them; `not_followed` says why not.
        x_icr: The turning centre paths are checked about, metres, as crl_husky's xICR.
        follow: The checks as followed so far: `x_icrs` simulated, `simulate_s`, `trace_check_s`, `paths_refused`
            (paths found, then refused as followed) and `reuses_refused` (earlier paths not reused for it).
        left_out: Other robots left out of the scene because the process does not say where they are, and why.
    """

    def __init__(self, process, bar_id: str, joint_names_12: Sequence[str], station: Sequence[float], base=None,
                 margin: float = BASE_PLAN_DISTANCE, time_limit: float = 10.0,
                 log: Optional[Callable[[str], None]] = None, x_icr_spread: float = XICR_SPREAD,
                 follower: Optional[Dict[str, float]] = None, x_icr: Optional[float] = None, lead: float = LEAD,
                 narrow_margin: float = NARROW_MARGIN, y_icr: Optional[float] = None,
                 steering_efficiency: Optional[float] = None) -> None:
        """Build the scene of the bar's carry as the drive sees it; the world opens with the first question.

        Args:
            process: The process.
            bar_id: The bar, e.g. "B21".
            joint_names_12: The twelve arm joints, in the order the postures are given in.
            station: (x, y, yaw) of the robot's base at the station, metres and radians, world frame.
            base: The acting robot's base at the carry, if not the planned one.
            margin: Keep this far from everything where the drive can, metres (`base_planner.lattice.plan_drive`).
            time_limit: The search's time limit, seconds: its first direction gets this less the search's finish
                reserve (3 s), the second `SECOND_DIRECTION_S` more.
            log: Gets a line per answer.
            x_icr_spread: How far the robot's true xICR may be from its follower model's, either way, metres: a
                path is simulated as followed at both ends and the model's. 0: paths are checked as planned only.
            follower: The follower's robot model; None: the robot's own, from crl_husky (`robot_model`).
            x_icr: The xICR the follower drives with and the robot's true one lies around, metres, as a wiggle
                measured it (the monitor puts a wiggle's into the follower's model); None: the model's. Without a
                follower model, the turning centre planned about.
            lead: Straight drive onto the target, metres (the monitor's "Lead m").
            narrow_margin: Where nothing keeps `margin`, keep this far, metres (the monitor's "Narrow margin m").
            y_icr: The robot's true yICR, metres, as a wiggle measured it (its left offset): paths are simulated as
                followed with it; None: the model's.
            steering_efficiency: The follower's steering efficiency, as a wiggle measured it, put into its model
                next to `x_icr`; None: the model's.
        """
        self.names, self.log = list(joint_names_12), log
        self.station = tuple(float(value) for value in station)
        self.margin, self.time_limit = float(margin), float(time_limit)
        self.lead, self.narrow_margin = float(lead), float(narrow_margin)
        self.scene, action, _carry = carry_scene(process, bar_id, base=base)
        self.robot = action.robot
        self.x_icr_spread, self.follower, self.not_followed = float(x_icr_spread), follower, ""
        if self.x_icr_spread <= 0.0:
            self.follower, self.not_followed = None, "the xICR spread is 0"
        elif follower is None:
            self.follower, self.not_followed = robot_model(self.robot)
            if self.follower is None:
                # ! Loud, and on the terminal even without a log: the answers are weaker than the monitor's.
                (self.log or print)(f"[!] [drive-in] NOT CHECKED AS FOLLOWED, geometry only: {self.not_followed}")
        if self.follower is not None:
            # * As the monitor's `planned_model` puts a wiggle's values into the follower model.
            wiggle = {"xICR": x_icr, "steering_efficiency": steering_efficiency}
            self.follower = {**self.follower, **{key: float(value) for key, value in wiggle.items()
                                                 if value is not None}}
        self.followed = self.follower is not None
        self.x_icr = (float(self.follower["xICR"]) if self.follower is not None
                      else Settings().x_icr if x_icr is None else float(x_icr))
        self.y_icr = None if y_icr is None else float(y_icr)
        self.follow: Dict[str, Any] = {"x_icrs": [], "simulate_s": 0.0, "trace_check_s": 0.0, "paths_refused": 0,
                                       "reuses_refused": 0}
        scene = self.scene
        held = set(held_bodies(scene, self.robot))
        tools = {tool.id for tool in scene.robots[self.robot].model.tools.values()}
        for body_id, body in scene.bodies.items():
            # * The ground is a thin sheet only the wheels may touch: the chassis is always within the margin of it.
            if body_id.startswith(GROUND_PREFIX):
                body.enabled = False
            # * Strict, as the carry is planned: nothing the arms carry or wear may touch a standing body.
            if body_id in held:
                body.touches = tuple(other for other in body.touches if other not in scene.bodies or other in held)
            else:
                body.touches = tuple(other for other in body.touches if other not in held and other not in tools)
        # * As the arm planner does: another robot the process does not place stands nowhere, not at a guess.
        self.left_out: List[str] = []
        for robot_id, other in scene.robots.items():
            if robot_id != self.robot and other.enabled and other.acting_problems():
                other.enabled = False
                self.left_out.append(f"{robot_id}: {'; '.join(other.acting_problems())}")
        # The standing bodies that can be in the way, with the height of their lowest point.
        self._lowest = {body_id: _lowest_point(scene, body_id) for body_id, body in scene.bodies.items()
                        if body.enabled and body_id not in held and body_id in scene.world_poses
                        and body.geometry.collision}
        base_pose = scene.robots[self.robot].base
        qx, qy, qz, qw = base_pose.orientation
        self.goal = (float(base_pose.position[0]), float(base_pose.position[1]),
                     math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        self.world = _DriveWorld()
        self.asks, self.reused, self.seconds = 0, 0, 0.0
        self.refused: List[Dict[str, Any]] = []
        # Per posture asked (`_key`): the answer. Per accepted posture: its joints and which of `_paths` it drives.
        self._verdicts: Dict[Tuple[int, ...], str] = {}
        self._accepted: List[Tuple[np.ndarray, int]] = []
        # The drive paths found so far: (N, 3) waypoints of (x, y, yaw), whether the straight move was free, and
        # the path as followed, (xICR, trace) per simulated xICR (none when not simulated).
        self._paths: List[Tuple[np.ndarray, bool, list]] = []
        # Per path (its index in `_paths`) that ends at a target moved for room: how it moved.
        self.moved: Dict[int, str] = {}
        # Per posture whose search runs elsewhere (`expect`): what to call for its result.
        self._ahead: Dict[Tuple[int, ...], Callable[[], Any]] = {}
        if self.log is not None:
            for line in self.left_out:
                self.log(f"  [drive-in] left out {line}")

    def __call__(self, conf12: Sequence[float]) -> str:
        """Whether a drive path exists with the arms at these joints.

        Args:
            conf12: The loading posture, in the order of `joint_names_12`.

        Returns:
            str: "" when a path exists (`summary` gives it), else why not, in plain words.
        """
        started = perf_counter()
        self.asks += 1
        key = _key(conf12)
        if key not in self._verdicts:
            reason, timed_out, as_followed = self._check(conf12)
            self._verdicts[key] = reason
            if reason:
                self.refused.append({"reason": reason, "timed_out": timed_out,
                                     "seconds": round(perf_counter() - started, 3), "as_followed": as_followed})
        self.seconds += perf_counter() - started
        if self.log is not None:
            self.log(f"  [drive-in] {self._verdicts[key] or 'a drive path exists'}")
        return self._verdicts[key]

    def ask_again(self, conf12: Sequence[float], time_limit: float) -> str:
        """Ask about a posture once more with another time limit for the search: for one refused for lack of time.

        Args:
            conf12: The loading posture, in the order of `joint_names_12`.
            time_limit: The search's time limit for this question, seconds.

        Returns:
            str: As `__call__`.
        """
        usual, self.time_limit = self.time_limit, float(time_limit)
        self._verdicts.pop(_key(conf12), None)
        try:
            return self(conf12)
        finally:
            self.time_limit = usual

    def search(self, conf12: Sequence[float], time_limit: Optional[float] = None):
        """The drive search for a posture alone, the slow part of an answer, for a copy of this process to run
        ahead (`expect`).

        Args:
            conf12: The loading posture, in the order of `joint_names_12`.
            time_limit: The search's time limit, seconds; None: the usual one.

        Returns:
            The search's result (`base_planner.lattice.plan_drive`).
        """
        self._sync(conf12)
        return plan_drive(self.world, self.robot, self.station, self.goal, self.margin,
                          self.time_limit if time_limit is None else float(time_limit),
                          second_limit=SECOND_DIRECTION_S, follower=self.follower, x_icr_spread=self.x_icr_spread,
                          lead=self.lead, narrow_margin=self.narrow_margin, x_icr=self.x_icr, true_y_icr=self.y_icr)

    def expect(self, conf12: Sequence[float], result: Callable[[], Any]) -> None:
        """Say that a posture's search runs elsewhere: its answer calls `result` for what `search` returned there
        instead of searching, when it needs a search at all; None from it, and the search runs here."""
        self._ahead[_key(conf12)] = result

    def _check(self, conf12: Sequence[float]) -> Tuple[str, bool, List[Dict[str, Any]]]:
        """A new posture's answer, cheapest check first; see `__call__`.

        Returns:
            Tuple[str, bool, List[Dict[str, Any]]]: The reason ("" when a path exists), whether a refusal is for
            lack of time, and the paths its search refused as followed (`refused`).
        """
        self._sync(conf12)
        world, robot = self.world, self.robot
        narrow, close = drive_margins(world, robot, self.station, self.goal, self.margin, self.narrow_margin)
        with world.keeping(robot, narrow, close):
            for name, pose in (("station", self.station), ("goal", self.goal)):
                hit = world._hit(robot, pose, narrow)
                if hit is not None:
                    part, other = (self.scene.label(object_id) for object_id in hit)
                    return f"at the {name}, {part} is in collision with {other}", False, []
            # * A path found for another posture, walked with these arms as the search checks its own: its
            # * waypoints, then its traces as followed, which the posture does not change.
            turn_step = yaw_step(world, robot, (self.x_icr,))
            trace_step = yaw_step(world, robot, (*xicr_range(self.x_icr, self.x_icr_spread), self.x_icr))
            for index, (points, _direct, traces) in enumerate(self._paths):
                poses = [tuple(points[0])] + densify(points, POSITION_STEP, turn_step)
                if not all(world._hit(robot, pose, narrow) is None for pose in poses):
                    continue
                began = perf_counter()
                clear = all(world._hit(robot, tuple(pose), narrow) is None for _x_icr, trace in traces
                            for pose in thinned(trace, POSITION_STEP, trace_step))
                self.follow["trace_check_s"] += perf_counter() - began
                if not clear:
                    self.follow["reuses_refused"] += 1
                    continue
                self.reused += 1
                self._accepted.append((np.asarray(conf12, dtype=float), index))
                return "", False, []
        # ? No "boxed in at the goal" shortcut: the search may reach the goal by a turn-drive-turn from anywhere
        #   near it, so no fixed set of last moves has to be free.
        ahead = self._ahead.pop(_key(conf12), None)
        result = ahead() if ahead is not None else None
        if result is None:
            result = self.search(conf12)
        as_followed = list(result.follow.get("refused", []))
        self.follow["x_icrs"] = result.follow.get("x_icrs") or self.follow["x_icrs"]
        self.follow["simulate_s"] += result.follow.get("simulate_s", 0.0)
        self.follow["trace_check_s"] += result.follow.get("check_s", 0.0)
        self.follow["paths_refused"] += len(as_followed)
        if result.path is None:
            return f"no drive path from the station: {result.reason}", TIMED_OUT in result.reason, as_followed
        self._paths.append((result.path, result.direct, result.traces or []))
        self._accepted.append((np.asarray(conf12, dtype=float), len(self._paths) - 1))
        if result.moved:
            # * As the monitor drives it: the path ends at a target moved a little for room, not at the goal itself.
            self.moved[len(self._paths) - 1] = result.moved
            if self.log is not None:
                self.log(f"  [drive-in] {result.moved}")
        return "", False, []

    def _sync(self, conf12: Sequence[float]) -> None:
        """Put the arms at these joints in the world, and leave out what stands wholly above the robot (OVERHEAD)."""
        scene = self.scene
        robot = scene.robots[self.robot]
        robot.joints = {**robot.joints, **dict(zip(self.names, (float(value) for value in conf12)))}
        refresh_world_poses(scene)
        for body_id in self._lowest:
            scene.bodies[body_id].enabled = True
        self.world.sync(scene)
        # ! The robot's top depends on the posture, so this is decided per question.
        ceiling = self.world._park(self.robot) + OVERHEAD
        overhead = [body_id for body_id, lowest in self._lowest.items() if lowest > ceiling]
        if overhead:
            for body_id in overhead:
                scene.bodies[body_id].enabled = False
            self.world.sync(scene)

    def summary(self, conf12: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        """What was asked and answered so far, as plain data for the plan's record.

        Args:
            conf12: An accepted posture (the start of the returned plan), to add its drive path.

        Returns:
            Dict[str, Any]: `station`, `goal`, `margin`, `time_limit`, `asks`, `accepted` (postures that can drive
            in), `reused`, `seconds`, `refused`, `followed` (with `not_followed`, why not), `x_icr_spread` and
            `follow`, `x_icr`, `y_icr` (None: the model's), `steering_efficiency` (the follower's, None when not
            followed), `lead` and `narrow_margin`; and for an accepted `conf12` its path as `points`
            ([[x, y, yaw], ...]), `length_m`, `direct` and `moved` (how its target moved for room, "" if it ends at
            the goal).
        """
        out = {"station": list(self.station), "goal": list(self.goal), "margin": self.margin,
               "time_limit": self.time_limit, "asks": self.asks, "accepted": len(self._accepted), "reused": self.reused,
               "seconds": round(self.seconds, 3), "refused": [dict(entry) for entry in self.refused],
               "followed": self.followed, "not_followed": self.not_followed, "x_icr_spread": self.x_icr_spread,
               "x_icr": self.x_icr, "y_icr": self.y_icr,
               "steering_efficiency": None if self.follower is None else self.follower.get("steering_efficiency"),
               "lead": self.lead, "narrow_margin": self.narrow_margin,
               "follow": {key: round(value, 3) if isinstance(value, float) else value
                          for key, value in self.follow.items()}}
        # * By distance, not by `_key`: a planned path's first waypoint is the accepted posture up to rounding.
        index = None if conf12 is None else next(
            (index for posture, index in self._accepted
             if np.abs(posture - np.asarray(conf12, dtype=float)).max() <= SAME_POSTURE), None)
        if index is not None:
            points, direct, _traces = self._paths[index]
            out.update(points=points.tolist(), direct=direct, moved=self.moved.get(index, ""),
                       length_m=float(np.hypot(*np.diff(points[:, :2], axis=0).T).sum()))
        return out

    def close(self) -> None:
        """Close the world."""
        self.world.close()


class _DriveWorld(PlanningWorld):
    """The planning world asked many times about one scene: the same answers as `PlanningWorld`, sooner.

    ! Only for a scene whose standing bodies and other robots never move between syncs, as `DriveIn` keeps it.
    """

    def __init__(self) -> None:
        """Start empty, as `PlanningWorld`."""
        super().__init__()
        # Floor maps made so far, by the standing bodies in the world and the area asked about.
        self._floors: Dict[tuple, np.ndarray] = {}

    def floor_heights(self, own: str, low, cell: float, shape: Tuple[int, int], bottom: float) -> np.ndarray:
        """As `PlanningWorld.floor_heights`, a map made before returned again: the arms' posture changes none."""
        key = (own, tuple(self.mirror.obstacle_ids()), tuple(float(value) for value in low), float(cell),
               tuple(shape), float(bottom))
        if key not in self._floors:
            self._floors[key] = super().floor_heights(own, low, cell, shape, bottom)
        return self._floors[key]

    def _hit(self, own: str, pose, margin: float) -> Optional[Tuple[str, str]]:
        """As `PlanningWorld._hit`, a held body measured only against what its bounding box comes near."""
        self._place(own, pose)
        candidates = self._candidates(own, pose, margin)
        keeping = self._keeping
        close = keeping[2] if keeping is not None and keeping[0] == own else {}
        # * Each object in `keeping` at its own margin (plus the same extra), as `PlanningWorld._hit`.
        margins = [max(0.0, close[object_id] + margin - keeping[1]) if object_id in close else margin
                   for object_id in candidates]
        boxes = [self._footprints[object_id] for object_id in candidates]
        client = self.mirror.client_id
        for part in self._parts(own):
            # * The robot against every candidate. A held body's box, (min x, min y, max x, max y) like a footprint:
            # * each of its shapes is one PyBullet body without links.
            box = None
            if part != own:
                low, high = zip(*(p.getAABB(body, physicsClientId=client) for body in self.mirror.body_ids(part)))
                box = (min(v[0] for v in low), min(v[1] for v in low), max(v[0] for v in high), max(v[1] for v in high))
            for object_id, own_margin, other in zip(candidates, margins, boxes):
                # ! Boxes further apart than the margin along x or y: nothing of the two is within it.
                if box is not None and (box[0] - other[2] > own_margin or other[0] - box[2] > own_margin
                                        or box[1] - other[3] > own_margin or other[1] - box[3] > own_margin):
                    continue
                if self.mirror.collisions(part, own_margin, [object_id]):
                    return part, object_id
        return None


def _key(conf12: Sequence[float]) -> Tuple[int, ...]:
    """A posture as the key its answer is kept under: its joints in steps of SAME_POSTURE."""
    return tuple(int(round(float(value) / SAME_POSTURE)) for value in conf12)


def _lowest_point(scene, body_id: str) -> float:
    """The height of the lowest point of a body's collision shapes, metres, in the world."""
    matrix = scene.world_poses[body_id].matrix()
    return float(matrix[2, 3]) + min(float((shape_mesh(shape).vertices @ matrix[2, :3]).min())
                                     for shape in scene.bodies[body_id].geometry.collision)
