"""Whether the arms can travel from the home posture to a carry's loading posture.

Before a bar is handed over, the monitor's arm planner moves the empty arms from where they are (the process's home
posture, after the previous bar) to the carry's loading posture, at the operator's station. `TravelToLoad` plans
that move with tamp's free dual-arm planner under the margins the monitor's plan keeps (`plan_margins`, clamped at
the two ends), so a carry is kept only when its loading posture can be reached.

! Importing this module needs the shared core library (`scaffolding_assembly_core`).
! "No path" is the planner running out of its tries, not a proof.
"""
from __future__ import annotations

import math
import random
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet_planning as pp

from husky_assembly_tamp.benchmark.process_export import (
    carry_movement,
    home_joints,
    jointing_action,
    refresh_world_poses,
    require_core,
)
from husky_assembly_tamp.motion_planner import api
from husky_assembly_tamp.motion_planner.floor import floor_added
from husky_assembly_tamp.motion_planner.plan_margins import arm_plan_margins

#: Seconds one try of the travel's search gets, and how many tries a posture gets before it is refused.
TIME_LIMIT_S = 30.0
TRIES = 2
#: The search's joint step and the step a found path is checked at again, radians: the monitor's arm planner's
#: (teleop `plugins/arm_planner/planner.py` JOINT_STEP and VERIFY_STEP).
JOINT_STEP = 0.05
VERIFY_STEP = 0.005
#: Iterations of one run of the search: more than its time allows, so the time limit ends a try.
ITERATIONS = 100000
#: Samples are drawn this far around the two ends, radians, within the joint limits, as the monitor's are
#: (SAMPLE_SLACK): a travel never winds a joint through turns its ends do not ask for.
SAMPLE_SLACK = math.pi
#: Joints closer than this, radians, count as the same posture.
SAME_POSTURE = 1e-4


class TravelToLoad:
    """Plans the empty arms' move from the home posture to a loading posture, the robot at the station.

    ! It has its own PyBullet world, so it can be asked while a carry is being planned in another.

    Attributes:
        home: The twelve joints the travel starts from: the bar's authored home.
        asks: How often it was asked; `seconds`: the time that took.
        refused: Per refused posture, in the order asked: `reason` and `tries`.
        paths: Per accepted posture, in the order asked: its joints (`goal`) and the path found, twelve joints a row.
    """

    def __init__(self, process, bar_id: str, joint_names_12: Sequence[str],
                 station: Optional[Sequence[float]] = None, base=None, time_limit: float = TIME_LIMIT_S,
                 tries: int = TRIES, seed: int = 0, log: Optional[Callable[[str], None]] = None) -> None:
        """Build the scene the travel is planned in: the carry's start without the bar, the arms at home.

        Args:
            process: The process.
            bar_id: The bar, e.g. "B21".
            joint_names_12: The twelve arm joints, in the order the postures are given in.
            station: (x, y, yaw) of the robot's base at the station, metres and radians, world frame; None: the
                robot stands where the carry starts.
            base: The acting robot's base at the carry, if not the planned one (used without a station).
            time_limit: Seconds per try.
            tries: Tries per posture, each with another seed.
            seed: The first try's random seed.
            log: Gets a line per answer.
        """
        require_core()
        from scaffolding_assembly_core.geometry import Pose
        from scaffolding_assembly_core.mirrors.compas_fab import CompasFabMirror

        self.names, self.log = list(joint_names_12), log
        self.time_limit, self.tries, self.seed = float(time_limit), int(tries), int(seed)
        action = jointing_action(process, bar_id)
        self.robot = action.robot
        home = home_joints(process, bar_id, self.robot)
        self.home = [float(home[name]) for name in self.names]
        scene = process.scene_at(carry_movement(action))
        robot = scene.robots[self.robot]
        robot.joints = {**robot.joints, **{name: float(value) for name, value in home.items()}}
        robot.unmeasured, robot.enabled = frozenset(), True
        if station is not None:
            x, y, yaw = (float(value) for value in station)
            height = robot.base.position[2] if robot.base is not None else 0.0
            robot.base = Pose((x, y, height), (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)))
            robot.base_tracked = True
        elif base is not None:
            robot.base, robot.base_tracked = base, True
        # The bar is handed over after the travel: neither it nor its joint halves are in the arms yet.
        for body_id in (action.bar, *process.halves_of(action.bar)):
            scene.bodies.pop(body_id, None)
            scene.world_poses.pop(body_id, None)
        refresh_world_poses(scene)
        self.scene = scene
        self.mirror = CompasFabMirror(self.robot)
        self._synced = False
        self.asks, self.seconds = 0, 0.0
        self.refused: List[Dict[str, Any]] = []
        self.paths: List[Dict[str, Any]] = []
        self._verdicts: Dict[Tuple[int, ...], str] = {}

    @staticmethod
    def _key(conf12: Sequence[float]) -> Tuple[int, ...]:
        return tuple(int(round(float(value) / SAME_POSTURE)) for value in conf12)

    def __call__(self, conf12: Sequence[float]) -> str:
        """Whether the travel from home to these joints plans.

        Args:
            conf12: The loading posture, twelve joints.

        Returns:
            str: "" when a path was found, else why not.
        """
        key = self._key(conf12)
        if key not in self._verdicts:
            started = perf_counter()
            self.asks += 1
            try:
                self._verdicts[key] = self._check(np.asarray(conf12, dtype=float))
            finally:
                self.seconds += perf_counter() - started
            if self.log is not None:
                self.log(f"  [travel] {self._verdicts[key] or 'the arms reach the loading posture from home'} "
                         f"({perf_counter() - started:.0f} s)")
        return self._verdicts[key]

    def _check(self, goal: np.ndarray) -> str:
        """The tries; see `__call__`."""
        if not self._synced:
            self.mirror.sync(self.scene)
            self._synced = True
        reasons: List[str] = []
        with self.mirror.lend() as planner:
            with floor_added(planner, self.mirror.state) as state:
                start = api._state_with_conf12(state, self.home, self.names)
                joints = pp.joints_from_names(planner.client.robot_puid, self.names)
                limits = np.array([pp.get_joint_limits(planner.client.robot_puid, joint) for joint in joints])
                low = np.maximum(np.minimum(self.home, goal) - SAMPLE_SLACK, limits[:, 0])
                high = np.minimum(np.maximum(self.home, goal) + SAMPLE_SLACK, limits[:, 1])
                kept: List[Dict[str, Any]] = []
                for attempt in range(self.tries):
                    states = random.getstate(), np.random.get_state()
                    random.seed(self.seed + attempt)
                    draw = np.random.default_rng(self.seed + attempt)
                    try:
                        path, info = api.plan_free_dual_arm(
                            planner, start, goal, max_time=self.time_limit, max_iterations=ITERATIONS,
                            joint_resolution=JOINT_STEP,
                            smooth_iterations=0, verify_step=VERIFY_STEP,
                            search_margins=arm_plan_margins(self.home, goal, kept=kept),
                            sample_fn=lambda: tuple(draw.uniform(low, high)))
                    finally:
                        random.setstate(states[0])
                        np.random.set_state(states[1])
                    if path is not None:
                        self.paths.append({"goal": goal.tolist(), "path": [row.tolist() for row in path],
                                           "clamps": list(kept), "tries": attempt + 1})
                        return ""
                    reasons.append(str(info.get("failure_reason")))
                    if reasons[-1] == "start_or_goal_in_collision":
                        break
        why = ("home or the loading posture collides without the bar" if reasons[-1] == "start_or_goal_in_collision"
               else f"no path in {len(reasons)} tries of {self.time_limit:.0f} s ({', '.join(sorted(set(reasons)))})")
        reason = f"travel to load from home: {why}"
        self.refused.append({"reason": reason, "tries": len(reasons), "goal": goal.tolist()})
        return reason

    def summary(self) -> Dict[str, Any]:
        """The check so far, for a plan's record: `asks`, `seconds`, `time_limit`, `tries`, `accepted`, `refused`."""
        return {"asks": self.asks, "seconds": self.seconds, "time_limit": self.time_limit, "tries": self.tries,
                "accepted": len(self.paths), "refused": [dict(entry) for entry in self.refused]}

    def close(self) -> None:
        """Close the world."""
        self.mirror.close()
