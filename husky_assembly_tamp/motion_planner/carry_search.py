"""A bar's carry planned by the bar-space search (BiRRT), which picks its own loading posture and goal posture.

The search needs both ends given, on the same IK solutions. :func:`plan_carry` finds them, by four rules:

1. The classes of loading poses are tried in a wanted order (``CLASS_ORDER``).
2. The drive in comes first: no loading pose is searched from before ``start_accept`` took it (can the base drive
   in with the arms like this?), each arm posture of a pose asked on its own. The best few poses of every class are asked before any search; a class asks on,
   in rank order, while it has none that drives in (up to ``DRIVE_GIVE_UP`` poses) and before each further round
   of searches (``DRIVE_CHECKS``).
   A refusal for lack of time is kept apart from a proven one and asked again with more time before a class is
   given up for its drive in.
3. Within a class the loading pose is picked by the goal: its posture must be on the same IK solutions
   (``ik_labels``) as a collision-free posture at the goal pose, and leave ``ROOM_M`` at the goal base. Pairs are
   ranked: a straight drive in first, then both ends with room to the joint limits, more room at the goal, the
   shorter drive, the nearer in joint space; with ``margins``, ends that keep the margins themselves come before
   those with a pair closer than its margin, after the room to the joint limits. The roll about the bar's axis is
   free: the listed poses are offered with every roll, and so is the class's grid of midpoints. Pairs that turn a
   shoulder pan by more than ``PAN_SWING`` come after a class's other pairs, whatever else ranks them.
   Before all of that, the authored goal posture (``goal_reference``, Rhino's, chosen with care) comes first:
   class by class in the wanted order the pairs that end on it are searched, with ``AUTHORED_SHARE`` of each
   class's time, and only when none gives a carry the classes get their turns with their other pairs, those to
   the goal postures with more room for the insert and the retreat first (``goal_accept.room_at``). A class's
   poses with a pair to it are asked about first. Among pairs that rank the same up to their room at the goal,
   the bar's midpoint nearer the base comes first.
4. The next class gets its turn only when a class has no drive in or no carry: no posture on a goal posture's IK
   solutions, no path found in its share of the time, or the end refused (``goal_accept``: can the insert and
   the retreat follow?). An end refused on its own whole turns takes its goal posture out on any; from then on
   a goal posture is asked about before the first search to it (about a second each, so not before). A goal
   posture in a pocket has its goal tree grown out by local walks, search after search on the same tree; one
   whose tree got no farther in ``POCKET_WALKS`` of them gets no more searches either.
5. A found path whose two ends are taken is kept only when the empty arms can travel from home to its loading
   posture (``reach_accept``, ``benchmark.travel_to_load.TravelToLoad``: the monitor's free arm plan, with its
   margins); else that posture's pairs go and the search goes on.

A class's searches go in rounds (``PAIR_TIMES``, ``PAIRS_PER_ROUND``): many pairs briefly, then the best few for
longer, so the wanted class has its long searches too before the next class is tried. The steps after the search
run on the first path whose two ends are taken (``api.plan_constrained_dual_arm``).

! Imports the roadmap package for the postures (``sampling.expand_bar_pose``); it reads no roadmap.
"""
from __future__ import annotations

import os
import pickle
import select
import signal
import sys
import traceback
import zlib
from time import monotonic, perf_counter
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet_planning as pp
from scaffolding_assembly_core.process.types import GROUND_PREFIX

from husky_assembly_tamp.base_planner.lattice import NARROW_MARGIN
from husky_assembly_tamp.keyframe.ssik_inprocess import joint_limits
from husky_assembly_tamp.motion_planner import api, ik_labels
from husky_assembly_tamp.motion_planner.contacts import strict_carry_state
from husky_assembly_tamp.motion_planner.floor import FLOOR, floor_added
from husky_assembly_tamp.motion_planner.holding_prm.carry import (
    CARRY_CLASSES,
    ROLL_STEP_DEG,
    candidate_grid,
    carry_bar_pose,
)
from husky_assembly_tamp.motion_planner.holding_prm.holding import (
    HoldingModel,
    build_holding_model,
    l2,
    matrix_from_pose,
    rebranch12,
)
from husky_assembly_tamp.motion_planner.holding_prm.sampling import (
    WorkerTools,
    _PlacedWorld,
    expand_bar_pose,
    fast_collision_fn,
    new_counters,
    room_fn,
)
from husky_assembly_tamp.motion_planner.plan_margins import (
    FLOOR_MARGIN,
    OWN_ARM_MARGIN,
    PLAN_MARGIN,
    ArmPlanMargins,
    least_distances,
)
from husky_assembly_tamp.motion_planner.ssik_ik import ARM_SLICE, rebranch_toward_seed, roomiest_turns

#: The classes of loading poses, most wanted first. The base is the tight part of a carry: a bar upright in front is
#: narrowest to drive with, a bar along the robot over its back next, a bar across the front makes the robot as
#: wide as the bar.
CLASS_ORDER = ("vertical", "back", "horizontal")
#: Time limits of one search, seconds, round by round. A search that finds a path mostly does so within a few
#: seconds.
PAIR_TIMES = (3.0, 10.0, 30.0)
#: The best ranked pairs of a class searched in each round: with ``PAIR_TIMES`` a class's three rounds take up to
#: 30 s each, so an even share of 180 s (60 s) reaches the 10 s searches of its best pairs.
PAIRS_PER_ROUND = (10, 3, 1)
#: Room a loading posture must leave at the goal base, metres: its arms, tools and held bar at least this far from
#: anything not on the robot but the floor and the process's ground, which the drive keeps no margin from either. The
#: base planner's narrow margin.
ROOM_M = NARROW_MARGIN
#: Room is measured up to this, metres, and ranked in whole centimetres: postures with this much rank as equal on it.
ROOM_ENOUGH_M = 0.10
#: Loading poses of a class the drive in is asked about at a time (the best ranked first): before any search, and
#: again before each further round. A refusal costs base searches that run out of time.
DRIVE_CHECKS = 4
#: Loading poses of a class asked about with none taken, after which the class is given up for its drive in. In
#: process 261120_ every carry starts from one of its class's first three; a class whose first eight were refused
#: gave none.
DRIVE_GIVE_UP = 8
#: Loading poses refused for lack of time that are asked again, and with how many times the time limit, before a
#: class is given up for its drive in.
DRIVE_RETRIES, DRIVE_RETRY_FACTOR = 2, 3.0
#: Local walks (``core.grow_locally``) of the searches to a goal posture that got its goal tree no farther, by
#: ``POCKET_GAIN_M`` metres from one search to the next, after which the tree is given up as closed in: no more
#: searches go to that goal posture.
POCKET_WALKS, POCKET_GAIN_M = 1500, 0.01
#: A pair whose goal has a shoulder pan further than this from its loading posture, radians, comes after its class's
#: other pairs, not refused: it may be a bar's only carry. The arms swing past each other on such a carry. Of the
#: 29 carries of 261208_fixed_height the five whose pan swept over 150 deg had pairs over 147 deg; no other pair
#: was over 103 deg.
PAN_SWING = float(np.radians(135.0))
#: A goal posture within this of the authored target joints, radians on the largest joint, whole turns aside, is the
#: authored one.
AUTHORED_NEAR = 0.05
#: The share of a class's search time its pairs to the authored goal posture have, in the classes' first turns; the
#: rest is for its other pairs, in the second turns.
AUTHORED_SHARE = 0.5
#: The two shoulder pans among the twelve joints.
PAN_JOINTS = (0, 6)
#: Rolls about the bar's axis every listed loading pose is offered with, degrees (``carry.ROLL_STEP_DEG`` apart).
ROLLS_DEG = tuple(np.arange(-180.0, 180.0, ROLL_STEP_DEG))
#: Joints closer than this, radians, are the same posture to ``goal_accept`` and ``start_accept``.
SAME_POSTURE = 1e-4
#: Rows the smoothing of a found path solves again and checks before it ends: about what its 10 s limit allowed
#: while every row took compas_fab's check (~40 ms). With no limit the paths of process 261120_ get shorter, but
#: hug what they pass: the dense check then dropped the rounded corners of 6 of 28 carries and one whole path.
SMOOTH_ROWS = 250
#: Steps of one search: far more than its time limit allows, so the time limit is what ends it.
SEARCH_ITERATIONS = 1000000
#: Seconds a forked copy may take beyond its search's time limit (the steps after the search, the checks of the
#: ends) before it is taken to hang and is ended.
CHILD_ALLOWANCE_S = 300.0
#: With margins, a found path's least distances are measured at joint steps of this, radians (``record["keeps"]``).
KEEPS_STEP_RAD = 0.005
#: What became of a class, from least to most progress; the furthest any class got is the plan's failure.
OUTCOMES = {"no_loading_posture": "carry_no_loading_posture", "no_goal_match": "carry_no_start_on_goal_solutions",
            "no_room": "carry_no_room_at_goal", "goals_refused": "carry_goals_refused",
            "no_drive_in": "carry_starts_refused", "no_route": "carry_no_route", "refused": "carry_ends_refused"}


# -----------------------------------------------------------------------------
# * Candidates: loading poses, the postures at them and at the goal, and the pairs
# -----------------------------------------------------------------------------


def grid_poses(step_m: float) -> List[Dict[str, Any]]:
    """The grid of loading poses of the three classes (``carry.candidate_grid``), as :func:`plan_carry` takes them."""
    return [{**entry, "label": f"grid_{entry['carry']}", "source": "grid"} for entry in candidate_grid(step_m)
            if entry["carry"] in CARRY_CLASSES]


def with_rolls(poses: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Listed loading poses, each followed by itself at every other roll about the bar (``ROLLS_DEG``, source
    ``roll``, the roll added to the label)."""
    out = []
    for pose in poses:
        out.append(dict(pose))
        out.extend({**pose, "roll_deg": float(roll), "source": "roll", "label": f"{pose.get('label', '')}@{roll:.0f}"}
                   for roll in ROLLS_DEG if abs((roll - pose["roll_deg"] + 180.0) % 360.0 - 180.0) > 1e-6)
    return out


def holding_model(planner, state, active_bar_id: str, goal_ee_frames: Dict[str, Any],
                  joint_names_12: Sequence[str], home_conf: Sequence[float]) -> Tuple[HoldingModel, np.ndarray]:
    """The holding model of the live scene, and where the bar must end up.

    Args:
        planner: the compas_fab planner, with ``state`` set.
        state: the plan's state: the bar hangs on the left tool link with an attachment frame.
        active_bar_id (str): the carried bar's rigid-body name.
        goal_ee_frames (Dict[str, Any]): the goal flange frames, ``left`` and ``right``.
        joint_names_12 (Sequence[str]): the twelve arm joints.
        home_conf (Sequence[float]): the robot's home joints: postures are put on the whole turns nearest them.

    Returns:
        Tuple[HoldingModel, np.ndarray]: the model, and the goal bar pose (4x4, world).

    Raises:
        ValueError: when the bar is not attached to the left tool link.
    """
    bar_state = state.rigid_body_states[active_bar_id]
    if bar_state.attached_to_link != api.TOOL_LINK_LEFT or bar_state.attachment_frame is None:
        raise ValueError(f"{active_bar_id} must be attached to {api.TOOL_LINK_LEFT} with an attachment frame "
                         f"(it is attached to {bar_state.attached_to_link!r}).")
    bar_from_left = pp.invert(api._pp_pose_from_frame(bar_state.attachment_frame))
    world_from_bar_goal = pp.multiply(api._pp_pose_from_frame(goal_ee_frames["left"]), pp.invert(bar_from_left))
    bar_from_right = pp.multiply(pp.invert(world_from_bar_goal), api._pp_pose_from_frame(goal_ee_frames["right"]))
    problem = SimpleNamespace(grasp_bar_from_left=bar_from_left, grasp_bar_from_right=bar_from_right,
                              home_conf12=list(home_conf), joint_names_12=list(joint_names_12))
    return build_holding_model(planner.client.robot_puid, problem), matrix_from_pose(world_from_bar_goal)


def start_postures(tools: WorkerTools, world_from_robot: np.ndarray, poses: Sequence[Dict[str, Any]],
                   counters: Dict[str, float],
                   wanted: Optional[Callable[[np.ndarray], bool]] = None) -> List[Dict[str, Any]]:
    """Every collision-free posture at each loading pose, each joint on the whole turn with the most room to its
    limits.

    Args:
        tools (WorkerTools): the holding model and the collision check of the live scene.
        world_from_robot (np.ndarray): the robot's base pose, 4x4.
        poses (Sequence[Dict[str, Any]]): loading poses: ``carry`` (the class), ``midpoint`` and ``roll_deg``
            (``carry.carry_bar_pose``), and ``label`` and ``source`` for the record.
        counters (Dict[str, float]): tally of the IK and collision calls.
        wanted (Optional[Callable[[np.ndarray], bool]]): only the postures it takes are checked for collision and
            listed (:func:`on_a_goals_solutions`).

    Returns:
        List[Dict[str, Any]]: per posture ``conf`` (twelve joints), ``pose`` (the index of its loading pose in
        ``poses``), ``carry``, ``label``, ``source``, ``midpoint`` and ``roll_deg``.
    """
    home = [("home", tools.model.home_conf12.tolist())]
    found = []
    for index, pose in enumerate(poses):
        world_from_bar = world_from_robot @ carry_bar_pose(tools.model, pose["carry"], pose["midpoint"],
                                                           float(np.radians(pose["roll_deg"])))
        note = {"pose": index, "carry": pose["carry"], "label": pose.get("label", ""),
                "source": pose.get("source", ""), "midpoint": list(pose["midpoint"]),
                "roll_deg": float(pose["roll_deg"])}
        found.extend({"conf": api._on_roomiest_turns(posture["conf"]), **note}
                     for posture in expand_bar_pose(tools, world_from_bar, home, counters, allow_rescue=False,
                                                    wanted=wanted))
    return found


def _kept_labels() -> Callable[[str, np.ndarray], ik_labels.ArmLabel]:
    """``ik_labels.arm_label`` that works an arm's label out once per six joints: many postures share an arm's."""
    labels: Dict[Tuple[str, bytes], ik_labels.ArmLabel] = {}

    def label(arm: str, q6: np.ndarray) -> ik_labels.ArmLabel:
        key = (arm, q6.tobytes())
        if key not in labels:
            labels[key] = ik_labels.arm_label(arm, q6)
        return labels[key]

    return label


def on_a_goals_solutions(goals: Sequence[Sequence[float]], home_conf: Sequence[float],
                         limits: Dict[str, np.ndarray]) -> Callable[[np.ndarray], bool]:
    """Whether :func:`pair_up` would pair a loading posture with a goal posture, asked of the IK solver's twelve
    joints before the collision check (``expand_bar_pose``'s ``wanted``).

    Worked out arm by arm and kept: an arm's six joints come back in up to eight postures of a pose.

    Args:
        goals (Sequence[Sequence[float]]): the goal pose's postures, twelve joints each.
        home_conf (Sequence[float]): the home joints :func:`start_postures` puts a posture's whole turns near.
        limits (Dict[str, np.ndarray]): each arm's joint limits.

    Returns:
        Callable[[np.ndarray], bool]: ``raw12 -> True`` when some goal posture is on its IK solutions on both arms.
    """
    label, kept = _kept_labels(), {}
    goals = [np.asarray(goal, dtype=float) for goal in goals]
    home = np.asarray(home_conf, dtype=float)

    def matches(arm: str, raw6: np.ndarray) -> frozenset:
        """The goals on the IK solution of one arm's joints, once those are listed as a loading posture."""
        key = (arm, raw6.tobytes())
        if key not in kept:
            part = ARM_SLICE[arm]
            # The joints as ``start_postures`` lists them, and each goal as ``pair_up`` compares it.
            listed = roomiest_turns(rebranch_toward_seed(raw6, home[part], limits[arm]), joint_limits(arm))
            mine = label(arm, listed)
            kept[key] = frozenset(index for index, goal in enumerate(goals) if not mine.clear_differences(
                label(arm, rebranch_toward_seed(goal[part], listed, limits[arm]))))
        return kept[key]

    return lambda raw: bool(matches("left", raw[ARM_SLICE["left"]]) & matches("right", raw[ARM_SLICE["right"]]))


def pair_up(starts: Sequence[Dict[str, Any]], goals: Sequence[Sequence[float]],
            limits: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """The (start, goal) pairs the search can join: both on the same IK solutions; nearest in joint space first.

    Args:
        starts (Sequence[Dict[str, Any]]): loading postures (:func:`start_postures`).
        goals (Sequence[Sequence[float]]): the goal pose's postures, twelve joints each.
        limits (Dict[str, np.ndarray]): each arm's joint limits.

    Returns:
        List[Dict[str, Any]]: per pair ``start`` (the loading posture), ``goal`` (the goal posture on the whole
        turns nearest the start), ``goal_posture`` (its index in ``goals``), ``joint_distance`` (between the
        two, radians) and ``pan_travel`` (the further of the two shoulder pans between them, radians).
    """
    label = _kept_labels()
    pairs = []
    for start in starts:
        for index, goal in enumerate(goals):
            near = rebranch12(goal, start["conf"], limits)
            # As ``ik_labels.clear_differences`` of the two postures, on the kept labels.
            if not any(label(arm, np.asarray(start["conf"], dtype=float)[part]).clear_differences(
                    label(arm, near[part])) for arm, part in ARM_SLICE.items()):
                pairs.append({"start": start, "goal": near, "goal_posture": index,
                              "joint_distance": l2(start["conf"], near), "pan_travel": float(max(
                                  abs(near[joint] - start["conf"][joint]) for joint in PAN_JOINTS))})
    return sorted(pairs, key=lambda pair: pair["joint_distance"])


def pair_seed(base: int, pair: Dict[str, Any], round_index: int) -> int:
    """The seed of a pair's search in a round, from the base seed and the pair's two postures: the same whatever was
    searched before it."""
    ends = np.round(np.concatenate([pair["start"]["conf"], pair["goal"]]) / SAME_POSTURE).astype(np.int64)
    return int(np.random.SeedSequence([base, round_index, zlib.crc32(ends.tobytes())]).generate_state(1)[0] >> 1)


class _Child:
    """A call running in a forked copy of this process: its planner, worlds and caches as they are at the fork.

    ! The call's result must pickle; what the call changes stays in the child.

    Attributes:
        timed_out (bool): whether :meth:`result` gave up waiting and ended the child.
    """

    def __init__(self, call: Callable[[], Any], timeout: float, log: Callable[[str], None]) -> None:
        """Start ``call`` in a child that :meth:`result` waits for at most ``timeout`` seconds from now."""
        self.timeout, self.deadline, self.log, self.timed_out = timeout, monotonic() + timeout, log, False
        sys.stdout.flush()
        sys.stderr.flush()
        read, write = os.pipe()
        self.pid = os.fork()
        if self.pid == 0:
            code = 1
            try:
                os.close(read)
                try:
                    data = pickle.dumps((True, call()))
                except BaseException:  # its error text goes to the parent instead
                    data = pickle.dumps((False, traceback.format_exc()))
                with os.fdopen(write, "wb") as out:
                    out.write(data)
                code = 0
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(code)
        os.close(write)
        self._read = read

    def result(self) -> Any:
        """Wait for the call's result until the deadline; None, the reason logged in a line, when the call failed,
        the child died or ran past the deadline (it is then ended), or the child was stopped."""
        if not self.pid:
            return None
        data, error = b"", ""
        try:
            while True:
                # Once its answer has begun, the child is done: the rest comes at once.
                left = None if data else max(0.0, self.deadline - monotonic())
                if not select.select([self._read], [], [], left)[0]:
                    self.timed_out, error = True, f"no answer within {self.timeout:.0f} s, ended"
                    break
                chunk = os.read(self._read, 1 << 20)
                if not chunk:
                    break
                data += chunk
            if not error:
                done, value = pickle.loads(data) if data else (False, "it ended without an answer")
                if done:
                    return value
                lines = [line.strip() for line in str(value).strip().splitlines()]
                where = [line for line in lines if line.startswith("File ")]
                error = lines[-1] + (f" ({where[-1]})" if where else "")
        except Exception as exc:
            error = f"its answer could not be read: {exc!r}"
        finally:
            self.stop()
        self.log(f"[carry] a forked copy gave no answer: {error}")
        return None

    def stop(self) -> None:
        """End the child, finished or not."""
        if self.pid:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(self.pid, 0)
            os.close(self._read)
            self.pid = 0


class Verdicts:
    """A caller's say on postures (``goal_accept``, ``start_accept``), each posture asked once and timed.

    A refusal for lack of time is not a proof. The caller's say has one when its own ``refused`` list marks its
    latest refusal ``timed_out`` (``DriveIn``); :meth:`again` asks such a posture once more with more time, when
    the caller's say has ``ask_again(conf, time_limit)`` and ``time_limit``.

    Attributes:
        seconds (float): time spent asking.
        refused (List[Dict[str, Any]]): per refused posture, in the order asked: ``conf``, ``reason`` and
            ``timed_out``.
    """

    def __init__(self, accept: Optional[Callable[[np.ndarray], str]]) -> None:
        self.accept, self.seconds, self.refused = accept, 0.0, []
        self._known: Dict[Tuple[int, ...], str] = {}
        self._timed_out: set = set()
        self._theirs: set = set()  # refusals taken over from forked children, not asked here

    @staticmethod
    def _key(conf12: Sequence[float]) -> Tuple[int, ...]:
        return tuple(int(round(float(value) / SAME_POSTURE)) for value in conf12)

    def timed_out(self, conf12: Sequence[float]) -> bool:
        """Whether the posture was refused for lack of time only."""
        return self._key(conf12) in self._timed_out

    def _note(self, key: Tuple[int, ...], conf12: Sequence[float], reason: str) -> None:
        """Keep an answer; a refusal with whether it was for lack of time."""
        self._known[key] = reason
        self._timed_out.discard(key)
        self._theirs.discard(key)
        if reason:
            latest = (getattr(self.accept, "refused", None) or [{}])[-1]
            timed_out = bool(latest.get("timed_out")) and latest.get("reason") == reason
            if timed_out:
                self._timed_out.add(key)
            self.refused.append({"conf": [float(v) for v in conf12], "reason": reason, "timed_out": timed_out})

    def again(self, conf12: Sequence[float], factor: float) -> str:
        """Ask once more about a posture refused for lack of time, with ``factor`` times the time; else as before."""
        key = self._key(conf12)
        if key in self._timed_out and hasattr(self.accept, "ask_again"):
            started = perf_counter()
            reason = str(self.accept.ask_again(np.asarray(conf12, dtype=float),
                                               factor * float(self.accept.time_limit)) or "")
            self.seconds += perf_counter() - started
            self._note(key, conf12, reason)
        return self._known.get(key, "")

    def learned(self) -> Tuple[float, Dict, set, List]:
        """The answers so far, to hand to :meth:`take_over` in another process."""
        return self.seconds, dict(self._known), set(self._timed_out), list(self.refused)

    def take_over(self, before: Tuple[float, Dict, set, List], after: Tuple[float, Dict, set, List]) -> None:
        """Add what a forked child learned between two of its :meth:`learned`: the time it took and its refusals of
        postures not answered here. Its acceptances are left out, as what the caller's say worked out for them (a
        drive path) stayed in the child."""
        self.seconds += after[0] - before[0]
        for key, reason in after[1].items():
            if reason and key not in self._known:
                self._known[key] = reason
                self._theirs.add(key)
                if key in after[2]:
                    self._timed_out.add(key)
        self.refused.extend(after[3][len(before[3]):])

    def tell(self, conf12: Sequence[float]) -> str:
        """Ask the caller's say about an end of a carry a child found, unless it answered it here already, so it
        holds what it works out for it; "" when taken, else why not."""
        key = self._key(conf12)
        if key in self._theirs:
            del self._known[key]
        return self(conf12)

    def __call__(self, conf12: Sequence[float]) -> str:
        """"" when the posture is taken (or there is nobody to ask), else why not."""
        if self.accept is None:
            return ""
        key = self._key(conf12)
        if key not in self._known:
            started = perf_counter()
            reason = str(self.accept(np.asarray(conf12, dtype=float)) or "")
            self.seconds += perf_counter() - started
            self._note(key, conf12, reason)
        return self._known[key]


# -----------------------------------------------------------------------------
# * The plan
# -----------------------------------------------------------------------------


def plan_carry(planner, start_state, *, active_bar_id: str, goal_ee_frames: Dict[str, Any],
               loading_poses: Sequence[Dict[str, Any]], home_conf: Sequence[float],
               goal_accept: Optional[Callable[[np.ndarray], str]] = None,
               start_accept: Optional[Callable[[np.ndarray], str]] = None,
               reach_accept: Optional[Callable[[np.ndarray], str]] = None,
               max_time: float = 180.0, pair_times: Sequence[float] = PAIR_TIMES,
               class_order: Optional[Sequence[str]] = CLASS_ORDER, grid_step_m: float = 0.3,
               random_seed: Optional[int] = None, log: Callable[[str], None] = print, processes: int = 1,
               margins: bool = False, goal_reference: Optional[Sequence[float]] = None,
               **search_options: Any) -> Tuple[Optional[List[np.ndarray]], Dict[str, Any]]:
    """Plan a bar's carry with the BiRRT from a loading posture to the goal pose, both ends picked here.

    Planned strictly and over the floor, as ``api.plan_constrained_dual_arm`` does by default. A loading posture is
    taken only when, at the goal base, its arms, tools and held bar keep ``ROOM_M`` from everything not on the robot
    but the floor and the process's ground; the robot's own parts need only be free of each other.

    Args:
        planner: the compas_fab planner, the cell loaded.
        start_state: the carry's start state; the robot's joints in it do not matter.
        active_bar_id (str): the carried bar's rigid-body name.
        goal_ee_frames (Dict[str, Any]): the goal flange frames, ``left`` and ``right``.
        loading_poses (Sequence[Dict[str, Any]]): the listed loading poses (:func:`start_postures`), offered at
            every roll; the class grid is added when a class's turn needs more poses than the drive in took
            before it (or before, when its listed poses give no pair).
        home_conf (Sequence[float]): the robot's home joints (twelve).
        goal_reference (Optional[Sequence[float]]): the authored target joints (twelve): the goal posture on
            them, whole turns aside, is searched to first, in every class, before any class searches to another
            (``AUTHORED_SHARE``); None: no goal posture comes first.
        goal_accept (Optional[Callable[[np.ndarray], str]]): asked about the joints a found path ends on, and
            after its first refusal about a goal posture before a search to it: "" to take them, or why not.
        start_accept (Optional[Callable[[np.ndarray], str]]): asked the same about loading postures, before the
            searches. When it has a ``summary(conf)`` giving ``direct`` and ``length_m`` (``DriveIn``), the poses
            it takes are ranked by them: a straight drive first, then the shortest.
        reach_accept (Optional[Callable[[np.ndarray], str]]): asked about the loading posture of a found path
            whose two ends were taken, once per posture: "" when the arms' travel to it plans (``TravelToLoad``),
            or why not. A refusal takes the posture's pairs out and the search goes on.
        max_time (float): the time for the searches, seconds, shared evenly by the classes still to try. Listing
            postures, the drive-in checks (per class at most its share again once its turn has come), the travel
            to a found path's loading posture and the steps after an accepted path come on top.
        pair_times (Sequence[float]): the time limit of one search, round by round, seconds; round by round the
            best ``PAIRS_PER_ROUND`` pairs are searched. Pairs of loading poses asked about later get the first.
        class_order (Optional[Sequence[str]]): the classes of loading poses, most wanted first; a class left out
            is not used. None: no preference, all classes as one.
        grid_step_m (float): spacing of the class grid's midpoints, metres; 0 for no grid.
        random_seed (Optional[int]): with a pair's two postures and the round, makes its search's seed
            (:func:`pair_seed`); None draws a new one every run.
        log (Callable[[str], None]): gets a line per step.
        processes (int): a round's next pairs searched at a time, the best here and each other in a forked copy
            of this process; their results count in rank order, and a class's time is charged with every search's
            own. A later pair of a batch gets the time left after the full limits of those before it, so near the
            end of a class's time it can get less than in turn, and then its growth is not kept. The drive in's
            searches for the next poses run ahead the same way when ``start_accept`` has ``search`` and ``expect``
            (``DriveIn``). 1: one after the other. The searches get the same seeds as with 1, but their time limits
            are wall clock: processes side by side share the machine, so a search can still end otherwise. A search
            made side by side with one that grew the goal tree of its goal posture is made again, from that tree,
            and so are those after it; nothing of their first making counts. A forked search that fails is searched
            here; one still running ``CHILD_ALLOWANCE_S`` past its limit is ended and its pair dropped.
        margins (bool): plan with the monitor's arm plan margins (``plan_margins``): each search keeps them, with
            the pairs that are closer at its loading posture or its goal posture clamped to what they have there,
            and pairs whose two ends keep the margins themselves are asked about and searched before the others
            (after a straight drive in and room to the joint limits). A goal tree grown locally is grown on only
            by a search whose pairs keep no more. False: contact only.
        **search_options: handed to ``api.plan_constrained_dual_arm`` (``position_res``, ``round_corners``,
            ``dense_check_step_deg`` (0.1 here unless given), ``sample_fn``, ...).

    Returns:
        Tuple[Optional[List[np.ndarray]], Dict[str, Any]]: the path (None when no carry was found) and the info
        of the search that made it, with ``carry_search``: ``goal`` (branch pairs, free postures, and how many of
        those the follow-on check refused), ``classes``
        (per class, in the order tried: poses, ``start_postures`` (the free ones on a goal posture's IK solutions;
        all free ones of a tier that has none), ``room_refused`` (those of them with less than ``ROOM_M`` room at
        the goal), pairs, ``drive_in`` per pose asked about (``timed_out``
        when refused for lack of time, ``asked_again`` when asked twice), searches, paths found, refusals, ``hung``
        (searches whose forked copy gave no answer), ``growths_cut`` (local growths of a goal tree not kept, as
        their search's time limit cut them or was short), ``poses_not_asked`` (loading poses with pairs the drive in was
        not asked about, for a class that gave no carry), ``seams`` (joins that failed where the trees met, by how
        their joints differed there: ``same_joints``, ``whole_turns``, ``other_solution``),
        ``goal_postures_refused`` and ``pairs_left_out`` (the goal
        postures the follow-on check refused, and its pairs to them), ``stopped`` (why its searches ended before
        every pair had its rounds: "the goal tree did not leave its pocket"), seconds and ``outcome``: ``carry`` or
        a key of ``OUTCOMES``), ``picked_because``,
        ``timings`` (seconds: ``enumerate_s``, ``drive_in_s``, of which ``drive_first_s`` before the searches and,
        from a drive in that simulates the follower, ``drive_simulate_s`` and ``drive_trace_check_s``,
        ``search_s``, ``follow_on_s``, ``reach_s`` (the travel-to-load checks, with ``reach_accept``),
        ``post_process_s``, ``total_s``)
        and ``start`` (the picked loading
        posture; ``room_m``: its room at the goal, metres, at most ``ROOM_ENOUGH_M``; ``pan_travel_deg``: how far
        the further shoulder pan is from it to its goal on the whole turns nearest; ``forward_reach_m``: how far
        ahead of the base its bar's midpoint is), ``margins`` (None at
        contact only, else ``plan_mm``, ``floor_mm``, and ``own_arm_mm``) and, for a carry planned with
        margins, ``keeps``: these margins, ``clamps`` (the pairs closer at an end of the picked pair and what they keep,
        ``ArmPlanMargins.clamped``), ``start_clamps`` (how many of them the loading posture has) and ``least_mm``
        (per class of pairs the least distance along the path, measured every ``KEEPS_STEP_RAD``,
        ``plan_margins.least_distances``; ``timings["margins_s"]``), and with
        ``path_least_room``: where the path comes closest to a joint limit (``joint``, ``row``, ``value_deg``,
        ``room_deg``, and ``near`` when under ``api.NEAR_LIMIT_WARN_RAD``; reported only).
        Without a path, ``failure_reason`` is ``carry_goal_unholdable`` or says how far the best class
        got (``OUTCOMES``; ``carry_goals_refused``, ``carry_starts_refused``, ``carry_loading_not_reachable`` or
        ``carry_post_failed`` when all found paths failed the same way), and ``carry_search["why"]`` says it class
        by class.
    """
    wall = perf_counter()
    search_options.setdefault("dense_check_step_deg", 0.1)
    search_options.setdefault("smooth_max_rows", SMOOTH_ROWS)
    search_options.setdefault("smooth_max_time", None)  # the rows (and draws) end it, the same on any machine
    strict_state, removed = strict_carry_state(start_state)
    ahead: Dict[Any, _Child] = {}
    try:
        with floor_added(planner, strict_state) as state:
            confs, info = _plan_carry(planner, state, active_bar_id, goal_ee_frames, loading_poses, home_conf,
                                      Verdicts(goal_accept), Verdicts(start_accept), Verdicts(reach_accept),
                                      float(max_time), pair_times,
                                      class_order, grid_step_m,
                                      int(np.random.default_rng(random_seed).integers(2 ** 31)), log,
                                      search_options, max(1, int(processes)), ahead, bool(margins),
                                      goal_reference)
    finally:
        for child in ahead.values():
            child.stop()
    planner.set_robot_cell_state(start_state)
    info["strict_contacts"] = {"allowances_removed": len(removed)}
    record = info["carry_search"]
    for key in ("goals_rejected", "starts_rejected", "reach_rejected", "post_failed"):
        record[key] = [entry for tried in record["classes"].values() for entry in tried[key]]
    record["timings"]["total_s"] = perf_counter() - wall
    if confs is None:
        info["failure_reason"], record["why"] = failure(record)
        log(f"[carry] no carry: {record['why']}")
    return confs, info


def _plan_carry(planner, state, active_bar_id, goal_ee_frames, loading_poses, home_conf, goal_verdict: Verdicts,
                start_verdict: Verdicts, reach_verdict: Verdicts, max_time: float, pair_times, class_order,
                grid_step_m: float, seed: int, log,
                search_options: Dict[str, Any], processes: int,
                ahead: Dict[Any, _Child], margins: bool = False,
                goal_reference: Optional[Sequence[float]] = None) -> Tuple[Optional[List[np.ndarray]], Dict[str, Any]]:
    """:func:`plan_carry` in the strict state with the floor; the record's reasons and total time are added there.
    ``ahead`` holds the drive searches running in forked children, for the caller to end."""
    timings = {"enumerate_s": 0.0, "drive_in_s": 0.0, "drive_first_s": 0.0, "search_s": 0.0, "follow_on_s": 0.0,
               **({"reach_s": 0.0} if reach_verdict.accept is not None else {}), "post_process_s": 0.0,
               **({"margins_s": 0.0} if margins else {})}
    record: Dict[str, Any] = {"timings": timings, "classes": {}, "searches": 0, "routes_found": 0,
                              "max_time": max_time, "pair_times": [float(limit) for limit in pair_times],
                              "class_order": None if class_order is None else list(class_order)}
    info: Dict[str, Any] = {"planner": "birrt_carry", "carry_search": record}
    names = [name for side in api._arm_joint_names(planner.client.robot_cell) for name in side]

    # * The postures at the goal pose.
    phase = perf_counter()
    planner.set_robot_cell_state(state)
    model, world_from_bar_goal = holding_model(planner, state, active_bar_id, goal_ee_frames, names, home_conf)
    tools = WorkerTools(model, fast_collision_fn(planner, state, names))
    room = room_fn(planner, state, names, ROOM_ENOUGH_M, lambda body: body == FLOOR or body.startswith(GROUND_PREFIX))
    counters = new_counters()
    goals = [posture["conf"] for posture in expand_bar_pose(tools, world_from_bar_goal,
                                                            [("home", list(home_conf))], counters)]
    record["goal"] = {"branch_pairs": int(counters.get("endpoint_pairs", 0)), "free": len(goals)}
    # * With margins: how close each goal posture's pairs are, for the clamps of the searches to it.
    rules = ArmPlanMargins(_PlacedWorld(planner, state), names) if margins else None
    goals_near = [rules.distances(goal) for goal in goals] if margins else []
    goals_clamps = [rules.clamped(near)[1] for near in goals_near]
    record["margins"] = None if not margins else {
        "plan_mm": 1e3 * PLAN_MARGIN, "floor_mm": 1e3 * FLOOR_MARGIN, "own_arm_mm": 1e3 * OWN_ARM_MARGIN}
    timings["enumerate_s"] += perf_counter() - phase
    log(f"[carry] goal pose: {len(goals)} free posture(s) of {record['goal']['branch_pairs']} branch pair(s)")
    if margins:
        log(f"[carry] paths keep {_margins_text()}; a pair closer at a search's start or goal keeps what it has there")
        for index, clamps in enumerate(goals_clamps):
            log(f"[carry] goal posture {index}: " + (f"closer than the margins for {_clamps_text(clamps)}"
                                                     if clamps else "keeps the margins"))
    if not goals:
        return None, info
    # * The authored posture among the goal postures: pairs that end on it are searched first.
    authored = None
    if goal_reference is not None:
        off = [float(np.abs((np.asarray(goal, dtype=float) - np.asarray(goal_reference, dtype=float) + np.pi)
                            % (2.0 * np.pi) - np.pi).max()) for goal in goals]
        nearest = int(np.argmin(off))
        authored = nearest if off[nearest] <= AUTHORED_NEAR else None
        record["goal"].update(authored=authored, nearest_authored=nearest,
                              nearest_authored_off_deg=float(np.degrees(off[nearest])))
        log(f"[carry] goal posture {nearest} is the authored one: pairs that end on it are searched first"
            if authored is not None else
            f"[carry] ! no free goal posture is the authored one: the nearest, {nearest}, is "
            f"{np.degrees(off[nearest]):.1f} deg (largest joint, whole turns aside) from the authored joints")
    base_frame = getattr(state, "robot_base_frame", None)
    world_from_robot = np.eye(4) if base_frame is None else matrix_from_pose(api._pp_pose_from_frame(base_frame))
    how_easily = getattr(start_verdict.accept, "summary", None)
    # Only loading postures some goal posture pairs with are checked for collision: most are on other IK solutions.
    pairable = on_a_goals_solutions(goals, model.home_conf12, model.limits)
    # Per goal posture the follow-on check was asked about (its index in ``goals``): "" when taken, else why not.
    ends: Dict[int, str] = {}
    # Per goal posture whose goal tree was grown locally: ``tree`` (the next search to it grows on from it),
    # ``walks`` (local walks since it last got farther), ``reach_m`` and ``out`` (whether it left its pocket).
    grown: Dict[int, Dict[str, Any]] = {}

    def closed(pair: Dict[str, Any]) -> bool:
        """Whether no search goes to the pair's goal posture any more: it was refused, or its goal tree did not
        leave its pocket."""
        pocket = grown.get(pair["goal_posture"], {"out": True})
        return bool(ends.get(pair["goal_posture"])) or (not pocket["out"] and pocket["walks"] >= POCKET_WALKS)

    def follows(pair: Dict[str, Any]) -> bool:
        """Whether a search may go to the pair's goal posture: not to a closed one. Once the follow-on check has
        refused an end, a goal posture not asked about yet is asked first, on this pair's whole turns."""
        index = pair["goal_posture"]
        if index not in ends and any(ends.values()) and not closed(pair):
            ends[index] = goal_verdict(pair["goal"])
            if ends[index]:
                log(f"[carry] goal posture {index} refused by the follow-on check on the whole turns asked, no "
                    f"search goes to it on any: {ends[index]}")
        return not closed(pair)

    # Per goal posture the follow-on check took when asked for its room: the least its arm links keep along the
    # insert and the retreat, metres in whole centimetres (``goal_accept.room_at``). Filled for the fallback.
    goal_room: Dict[int, float] = {}

    def rank(pair: Dict[str, Any]) -> tuple:
        """A pair's rank, the best first: to the authored goal posture, to a goal posture with more room for the
        insert and the retreat, not swinging a shoulder pan, a straight drive in (once the drive in took its
        pose), room to the joint limits, ends that keep the margins, more room at the goal base, the bar nearer
        the base, the shorter drive, the nearer in joint space."""
        direct, length = pair.get("ease", (False, 0.0))
        return (not pair["authored"], -goal_room.get(pair["goal_posture"], 0.0), pair["swings"], direct,
                pair["cramped"], pair["short"], pair["room_rank"], pair["reach"], length, pair["joint_distance"])

    def waits(group: Sequence[Dict[str, Any]]) -> tuple:
        """A loading pose's rank among those waiting for the drive in: its best pair's."""
        return min(rank(pair) for pair in group)

    def rooms_first() -> None:
        """The fallback's order: ask the follow-on check about every goal posture not asked yet (about 2 s
        each), and rank the pairs to those with more room for the insert and the retreat first."""
        room_at = getattr(goal_verdict.accept, "room_at", None)
        if room_at is None:
            return
        for index, goal in enumerate(goals):
            if index == authored:
                continue
            if index not in ends:
                ends[index] = goal_verdict(goal)
            room = None if ends[index] else room_at(goal)
            if room is not None:
                goal_room[index] = round(float(room), 2)
        record["goal"]["room_m"] = {str(index): room for index, room in sorted(goal_room.items())}
        log("[carry] the other goal postures, most room for the insert and the retreat first: "
            + (", ".join(f"{index} ({100 * room:.0f} cm)" for index, room in sorted(
                goal_room.items(), key=lambda item: -item[1])) or "none")
            + "".join(f"; {index} refused ({why_not})" for index, why_not in sorted(ends.items())
                      if why_not and index != authored))
        for cls in classes.values():
            cls["pairs"].sort(key=rank)
            cls["waiting"].sort(key=waits)

    # * Rule 1: the classes in the wanted order; without one, all of them as one class.
    wanted = [(carry,) for carry in class_order] if class_order is not None else [tuple(CARRY_CLASSES)]
    width = 1 if class_order is not None else len(CARRY_CLASSES)
    classes = {}
    for carries in wanted:
        tiers = [("listed", with_rolls(loading_poses)), ("grid", grid_poses(grid_step_m) if grid_step_m > 0 else [])]
        tiers = [(tier, [pose for pose in poses if pose["carry"] in carries]) for tier, poses in tiers]
        tried = {"poses": 0, "start_postures": 0, "room_refused": 0, "pairs": 0, "drive_in": [], "drive_passed": 0,
                 "searches": 0, "routes_found": 0, "goals_rejected": [], "starts_rejected": [], "reach_rejected": [],
                 "post_failed": [], "seconds": 0.0, "timed_out": False, "hung": 0, "growths_cut": 0,
                 "goal_postures_refused": [],
                 "pairs_left_out": 0, "stopped": "", "seams": {}, "poses_not_asked": 0, "outcome": None}
        record["classes"]["/".join(carries)] = tried
        # waiting: per loading pose not asked about yet, its pairs, best pose first; late: those refused for lack
        # of time; pairs: the ranked pairs of the poses the drive in took; every: all its pairs.
        classes["/".join(carries)] = {"tiers": [tier for tier in tiers if tier[1]], "waiting": [], "late": [],
                                      "pairs": [], "every": [], "tried": tried}

    def add_tier(name: str) -> None:
        """Rule 3 for a class's next tier of loading poses: the pairs on a goal posture's IK solutions whose loading
        posture leaves ``ROOM_M`` at the goal base, pose by pose, waiting for the drive in: poses with a pair that
        does not swing a shoulder pan (``PAN_SWING``) first, then those with room to the
        joint limits, then more room at the goal, then the nearest the goal."""
        cls, phase = classes[name], perf_counter()
        tier, poses = cls["tiers"].pop(0)
        starts = start_postures(tools, world_from_robot, poses, counters, pairable)
        # With none, the tier is listed in full, to tell a class nothing holds free from one with no goal match.
        free = len(starts) or len(start_postures(tools, world_from_robot, poses, counters))
        near: Dict[str, int] = {}
        for start in starts:
            start["tier"] = tier
            start["room_m"], pair = room(start["conf"])
            if start["room_m"] < ROOM_M:
                near[" - ".join(pair)] = near.get(" - ".join(pair), 0) + 1
        close = sum(near.values())
        starts = [start for start in starts if start["room_m"] >= ROOM_M]
        pairs = pair_up(starts, goals, model.limits)
        by_pose: Dict[Tuple[int, Tuple[int, ...]], List[Dict[str, Any]]] = {}
        closer: Dict[str, int] = {}
        for start in starts if margins else ():
            start["near"] = rules.distances(start["conf"])
            start["clamps"] = rules.clamped(start["near"])[1]
            for clamp in start["clamps"]:
                closer[" - ".join(clamp["pair"])] = closer.get(" - ".join(clamp["pair"]), 0) + 1
        for pair in pairs:
            pair["cramped"] = bool(api._near_limits(pair["start"]["conf"], names)
                                   or api._near_limits(pair["goal"], names))
            # Ends that keep the margins themselves rank first; without margins all rank the same.
            pair["short"] = 0
            if margins:
                pair["margins"], pair["clamps"] = rules.clamped(pair["start"]["near"],
                                                                goals_near[pair["goal_posture"]])
                pair["short"] = bool(pair["start"]["clamps"]) + bool(goals_clamps[pair["goal_posture"]])
            # A pair that ends on the authored goal posture comes before all others.
            pair["authored"] = pair["goal_posture"] == authored
            # A pair that swings a shoulder pan most of a half turn comes after the class's others.
            pair["swings"] = pair["pan_travel"] > PAN_SWING
            # The bar nearer the base first, by its midpoint's forward reach in whole centimetres: far out in
            # front the robot is close to tipping, and the base turns faster than commanded.
            pair["reach"] = round(float(pair["start"]["midpoint"][0]), 2)
            # More room first, in whole centimetres, up to enough.
            pair["room_rank"] = -round(min(pair["start"]["room_m"], ROOM_ENOUGH_M), 2)
            # ! One group per arm posture, not per bar pose: the drive in answers for the posture it is asked
            # ! about, and a pose's other postures (the same bar pose on other IK solutions) sweep other room.
            by_pose.setdefault((pair["start"]["pose"], Verdicts._key(pair["start"]["conf"])), []).append(pair)
        cls["every"] += pairs
        cls["waiting"] = sorted(cls["waiting"] + list(by_pose.values()), key=waits)
        for key, more in (("poses", len(poses)), ("start_postures", free), ("room_refused", close),
                          ("pairs", len(pairs))):
            cls["tried"][key] += more
        timings["enumerate_s"] += perf_counter() - phase
        nearest = ", ".join(f"{count}x {what}" for what, count in sorted(near.items(), key=lambda item: -item[1])[:3])
        log(f"[carry] {name}, {tier}: {len(poses)} loading pose(s), {len(starts) + close} free posture(s) on a goal "
            f"posture's IK solutions{'' if starts or close else f' ({free} free on others)'}"
            + (f", {close} of them with less than {100 * ROOM_M:.0f} cm room at the goal (nearest: {nearest})"
               if close else "")
            + f", {len(pairs)} pair(s), from {len(by_pose)} posture(s)")
        swinging = sum(1 for pair in pairs if pair["swings"])
        if swinging:
            log(f"[carry] {name}, {tier}: {swinging} of {len(pairs)} pair(s) turn a shoulder pan by more than "
                f"{np.degrees(PAN_SWING):.0f} deg, they come last")
        if margins and starts:
            tight = sum(1 for start in starts if start["clamps"])
            most = ", ".join(f"{count}x {what}"
                             for what, count in sorted(closer.items(), key=lambda item: -item[1])[:3])
            log(f"[carry] {name}, {tier}: {len(starts) - tight} of {len(starts)} loading posture(s) keep the margins"
                + (f"; closer for: {most}" if tight else ""))

    def drive_ahead(confs: Sequence[Sequence[float]], again: bool = False) -> None:
        """Start the drive searches of the postures asked about after the first of ``confs``, the one asked now,
        each in a forked child (``processes`` at a time with it), and end those of others: an answer takes its
        posture's search from there when it comes to need one."""
        checker = start_verdict.accept
        if processes < 2 or not hasattr(checker, "expect"):
            return
        limit = DRIVE_RETRY_FACTOR * float(checker.time_limit) if again else None
        wanted = {(Verdicts._key(conf), again): conf for conf in confs[:processes]}
        for key in [key for key in ahead if key not in wanted]:
            ahead.pop(key).stop()
        for key, conf in list(wanted.items())[1:]:
            if key not in ahead:
                # A drive search takes up to about twice its time limit.
                ahead[key] = _Child(lambda conf=conf: checker.search(conf, limit),
                                    2.0 * (limit or float(checker.time_limit)) + CHILD_ALLOWANCE_S, log)
                checker.expect(conf, ahead[key].result)

    def ask(name: str, count: int, again: bool = False) -> None:
        """Rule 2: ask the drive in about a class's next best waiting poses (``again``: about those refused for
        lack of time, with more time). The pairs of the poses it takes join the class's pairs, ranked (``rank``)."""
        cls, tried = classes[name], classes[name]["tried"]
        source, passed = cls["late"] if again else cls["waiting"], 0
        # A pose all of whose pairs end on goal postures no search goes to any more is not asked about.
        source[:] = [group for group in source if not all(closed(pair) for pair in group)]
        asked = min(count, len(source))
        groups = [source.pop(0) for _ in range(asked)]
        for index, group in enumerate(groups):
            start = group[0]["start"]
            drive_ahead([other[0]["start"]["conf"] for other in groups[index:] + source], again)
            why_not = (start_verdict.again(start["conf"], DRIVE_RETRY_FACTOR) if again
                       else start_verdict(start["conf"]))
            late = bool(why_not) and start_verdict.timed_out(start["conf"])
            drive = how_easily(start["conf"]) if how_easily is not None and not why_not else {}
            tried["drive_in"].append({key: start[key] for key in ("carry", "label", "source", "midpoint", "roll_deg")}
                                     | {"tier": start["tier"], "passed": not why_not, "reason": why_not,
                                        "timed_out": late, "asked_again": again,
                                        "direct": drive.get("direct"), "length_m": drive.get("length_m")})
            if why_not:
                if late and not again:
                    cls["late"].append(group)
                continue
            passed += 1
            for pair in group:
                pair["ease"] = (not drive.get("direct", False), drive.get("length_m", 0.0))
            cls["pairs"] = sorted(cls["pairs"] + group, key=rank)
        tried["drive_passed"] += passed
        if asked:
            log(f"[carry] {name}: the drive in takes {passed} of {asked} loading pose(s) asked"
                + (" again with more time" if again else ""))

    def search(pair: Dict[str, Any], limit: float, seed: int):
        """One search for a pair, its ends asked about, and the steps after it when they are taken."""
        marks: Dict[str, Any] = {}

        def accept(path: List[np.ndarray]) -> str:
            marks["found"] = perf_counter()
            why_not = goal_verdict(path[-1])
            marks["refused"] = "goal" if why_not else ""
            if not why_not:
                why_not = start_verdict(path[0])
                marks["refused"] = "start" if why_not else ""
            if not why_not:
                # Only now, for a path both ends of which are taken: the arms' travel to its loading posture.
                reach_began = perf_counter()
                why_not = reach_verdict(path[0])
                marks["reach_s"] = perf_counter() - reach_began
                marks["refused"] = "reach" if why_not else ""
            marks["asked"] = perf_counter()
            return why_not

        def asking() -> float:
            return goal_verdict.seconds + start_verdict.seconds + reach_verdict.seconds

        called, asked_before = perf_counter(), asking()
        pocket = grown.get(pair["goal_posture"], {})
        # A goal tree's nodes are not checked again: with margins it is grown on only by a search whose pairs keep
        # no more than the pairs of the search that grew it.
        tree = pocket.get("tree") if _covers(pocket.get("margins"), pair.get("margins")) else None
        confs, found = api.plan_constrained_dual_arm(
            planner, api._state_with_conf12(state, pair["start"]["conf"], names), active_bar_id=active_bar_id,
            goal_conf=pair["goal"], goal_turns_free=True, accept_found=accept, floor=False, strict_contacts=False,
            goal_tree=tree, search_margins=pair.get("margins"),
            **{"max_time": limit, "max_attempts": 1, "max_iterations": SEARCH_ITERATIONS,
               "random_seed": seed, **search_options})
        done = perf_counter()
        # The two checks keep their own time; the steps after the search start once the ends were asked about.
        marks["post_s"] = done - marks.get("asked", done)
        timings["post_process_s"] += marks["post_s"]
        timings["search_s"] += (marks.get("asked", done) - called
                                - (asking() - asked_before))
        return confs, found, marks

    def search_together(batch: List[Dict[str, Any]], limits: List[float], seeds: List[int], regrown: set):
        """The searches of some pairs at the same time, the first here and each other in a forked child; yields per
        pair, in order, its :func:`search` result (None for a child that hung) and how long it took, a child's
        timings and answers taken over. A child that failed is searched here instead. It stops at the first pair
        whose goal posture is in ``regrown`` by its turn, nothing of that one taken over. Stopping early ends the
        children still running."""
        drive_ahead([])  # the processes are the searches' now

        def in_child(pair, limit, seed):
            began, times = perf_counter(), dict(timings)
            asked = goal_verdict.learned(), start_verdict.learned(), reach_verdict.learned()
            result = search(pair, limit, seed)
            return (result, perf_counter() - began, {key: timings[key] - times[key] for key in times},
                    asked, (goal_verdict.learned(), start_verdict.learned(), reach_verdict.learned()))

        children = [_Child(lambda pair=pair, limit=limit, seed=seed: in_child(pair, limit, seed),
                           limit + CHILD_ALLOWANCE_S, log) for pair, limit, seed in list(zip(batch, limits, seeds))[1:]]
        try:
            began = perf_counter()
            yield search(batch[0], limits[0], seeds[0]), perf_counter() - began
            for child, pair, limit, seed in zip(children, batch[1:], limits[1:], seeds[1:]):
                if pair["goal_posture"] in regrown:
                    # Its search is made again: checked before its time and answers are taken over, so it counts once.
                    return
                answer = child.result()
                if answer is None and child.timed_out:
                    yield None, 0.0
                    continue
                if answer is None:  # the child failed: searched here instead
                    began = perf_counter()
                    yield search(pair, limit, seed), perf_counter() - began
                    continue
                result, took, spent, before, after = answer
                for key, more in spent.items():
                    timings[key] += more
                goal_verdict.take_over(before[0], after[0])
                start_verdict.take_over(before[1], after[1])
                reach_verdict.take_over(before[2], after[2])
                if result[0] is not None:
                    # The carry's two ends, asked here too: the caller's checks keep what they found for them, and a
                    # refusal here refuses the path as it would have in the child.
                    confs, found, marks = result
                    for verdict, end, which in ((goal_verdict, confs[-1], "goal"), (start_verdict, confs[0], "start")):
                        why_not = verdict.tell(end)
                        if why_not:
                            result = (None, {**found, "failure_reason": "path_refused", "refused": why_not},
                                      {**marks, "refused": which})
                            break
                yield result, took
        finally:
            for child in children:
                child.stop()

    def search_class(name: str, share: float, only: Optional[bool] = None):
        """A class's turn: the rest of its drive-in questions, then rounds of searches over its pairs until a path's
        two ends are taken or its share of the search time is up (``only``: over its pairs that end on the authored
        goal posture, or over those that do not; None: over all). Returns the carry (or None) and the search time
        used, seconds."""
        cls = classes[name]
        # * Rule 2 before this class's searches: while none of its poses drives in, all of them are listed and the
        # * drive in is asked on, in rank order, about up to ``DRIVE_GIVE_UP`` poses, then again with more time about
        # * those refused for lack of it.
        drive_until = perf_counter() + share
        while cls["tiers"] and not cls["pairs"]:
            add_tier(name)
        while (not cls["pairs"] and cls["waiting"] and perf_counter() < drive_until
               and len(cls["tried"]["drive_in"]) < DRIVE_GIVE_UP * width):
            ask(name, 1)
        if not cls["pairs"]:
            ask(name, DRIVE_RETRIES, again=True)
        if not cls["pairs"]:
            return None, 0.0
        if only and not any(pair["authored"] for pair in cls["every"]):
            return None, 0.0
        clock = {"until": perf_counter() + share}
        result = rounds(name, clock, drive_until, only)
        return result, max(0.0, share - (clock["until"] - perf_counter()))

    def rounds(name: str, clock: Dict[str, float], drive_until: float, authored: Optional[bool] = None):
        """The rounds of searches of a class's turn (``authored``: only over its pairs that end on the authored
        goal posture, or only over those that do not; None: over all): round by round the best pairs, each round
        longer and on fewer; before each further round the rest of the class's poses are listed (the first round
        needs only those asked about so far) and the drive in is asked about more poses (neither on the search
        time), and once the rounds are through, pairs of newly taken poses are searched while there are any."""
        cls, tried = classes[name], classes[name]["tried"]

        def book(pair: Dict[str, Any], confs, found: Dict[str, Any], marks: Dict[str, Any], limit: float,
                 whole: bool):
            """Book one search's result (``whole``: it had its round's full time limit); returns the carry and its
            info when it gave one, else None."""
            start = pair["start"]
            pair["searched"] = True
            record["searches"] += 1
            tried["searches"] += 1
            what = {key: start[key] for key in ("carry", "label", "source", "tier")}
            reason = str(found.get("failure_reason") or "")
            for why, count in ((found.get("profile") or {}).get("extend_stop_reasons") or {}).items():
                if why.startswith("seam_"):
                    tried["seams"][why[5:]] = tried["seams"].get(why[5:], 0) + count
            local = (found.get("profile") or {}).get("local_growth")
            if local and not (local["complete"] and whole):
                # A growth the time limit cut, or of a search that got only the rest of its class's time, is not
                # kept, as it is not the same on another machine: it is counted as cut instead.
                tried["growths_cut"] += 1
                log(f"[carry] goal posture {pair['goal_posture']}: a local growth of its goal tree is not kept, "
                    + ("the search's time limit cut it" if not local["complete"]
                       else "its search got less than the round's time limit")
                    + f" ({local['walks']} walks)")
            elif local:
                # The goal tree was grown locally: the next search to this goal posture grows on from the farthest,
                # as the growth left it.
                index = pair["goal_posture"]
                pocket = grown.setdefault(index, {"walks": 0, "reach_m": 0.0, "out": False})
                farther = local["reach_m"] > pocket["reach_m"] + POCKET_GAIN_M
                pocket["walks"] = 0 if farther else pocket["walks"] + local["walks"]
                if local["reach_m"] > pocket["reach_m"]:
                    pocket.update(tree=found["profile"]["local_tree"], reach_m=local["reach_m"], out=local["out"],
                                  margins=pair.get("margins"))
                if closed(pair) and not ends.get(index):
                    log(f"[carry] goal posture {index}: the goal tree got no farther than {pocket['reach_m']:.2f} m "
                        f"in {pocket['walks']} local walks, no more searches go to it")
            if "found" in marks:
                record["routes_found"] += 1
                tried["routes_found"] += 1
            if confs is not None:
                record["start"] = {**what, "midpoint": start["midpoint"], "roll_deg": start["roll_deg"],
                                   "joint_distance": pair["joint_distance"], "near_a_joint_limit": pair["cramped"],
                                   "pan_travel_deg": float(np.degrees(pair["pan_travel"])),
                                   "forward_reach_m": float(start["midpoint"][0]),
                                   "goal_posture": pair["goal_posture"], "goal_authored": pair["authored"],
                                   "room_m": start["room_m"], "search_limit_s": float(limit),
                                   "searches_before": record["searches"] - 1}
                if margins:
                    measured = perf_counter()
                    record["keeps"] = {**record["margins"], "clamps": pair["clamps"],
                                       "start_clamps": len(start["clamps"]),
                                       "least_mm": least_distances(rules, confs, KEEPS_STEP_RAD)}
                    timings["margins_s"] += perf_counter() - measured
                    log(f"[carry] the path keeps {_margins_text()}"
                        + (f", but only {_clamps_text(pair['clamps'])}: an end is that close" if pair["clamps"]
                           else "") + "; least distances along it: "
                        + ", ".join(f"{name} {least['mm']:.1f} mm"
                                    for name, least in sorted(record["keeps"]["least_mm"].items())))
                return confs, found
            if marks.get("refused") == "goal":
                pair["dropped"] = True
                ends[pair["goal_posture"]] = str(found.get("refused"))
                tried["goals_rejected"].append({**what, "reason": found.get("refused")})
                log(f"[carry] end posture of a path from {start['label']} refused: {found.get('refused')}")
            elif marks.get("refused") == "start":
                # The path starts on a posture that cannot drive in: its pairs go, the pose's other postures stay.
                for other in cls["pairs"]:
                    other["dropped"] = other.get("dropped") or other["start"] is start
                tried["starts_rejected"].append({**what, "reason": found.get("refused")})
                log(f"[carry] loading posture {start['label']} refused: {str(found.get('refused'))[:160]}")
            elif marks.get("refused") == "reach":
                # The arms cannot travel to the path's loading posture: its pairs go, the search goes on.
                for other in cls["every"]:
                    other["dropped"] = other.get("dropped") or other["start"] is start
                tried["reach_rejected"].append({**what, "reason": found.get("refused")})
                log(f"[carry] loading posture {start['label']} refused: {str(found.get('refused'))[:160]}")
            elif "found" in marks:
                # Both ends were taken, and a step after the search failed the path.
                pair["dropped"] = True
                tried["post_failed"].append({**what, "reason": reason})
                # Where the dense check refused it: per step's path, the row its first hit follows and the parts.
                hits = "; ".join(f"{hit['path']} after row {hit['segment']}: {hit['pairs']}"
                                 for hit in (found.get("dense_check") or {}).get("failed", ()))
                log(f"[carry] a path from {start['label']} failed after the search: {reason}"
                    + (f" ({hits}; {found['final_check']['n_waypoints']} rows found)" if hits else ""))
            elif reason in ("start_in_collision", "goal_in_collision", "search_path_collision"):
                pair["dropped"] = True  # compas_fab's check disagrees with the fast one here: not searched again
            return None

        done = 0
        while True:
            if done:
                paused = perf_counter()
                while cls["tiers"]:
                    add_tier(name)
                if paused < drive_until:
                    ask(name, DRIVE_CHECKS * width)
                clock["until"] += perf_counter() - paused
            new_only = done >= len(pair_times)
            limit = pair_times[0 if new_only else done]
            count = PAIRS_PER_ROUND[0 if new_only else min(done, len(PAIRS_PER_ROUND) - 1)] * width
            chosen = [pair for pair in cls["pairs"] if not pair.get("dropped") and not closed(pair)
                      and not (new_only and pair.get("searched"))
                      and authored in (None, pair["authored"])][:count]
            if new_only and not chosen and not (cls["waiting"] and perf_counter() < drive_until):
                return None
            done += 1
            waiting = list(chosen)
            while waiting:
                left = clock["until"] - perf_counter()
                if left <= 0.0:
                    tried["timed_out"] = True
                    return None
                # * The next pairs, up to ``processes`` at a time: each later one gets the time that is left when
                # * those before it use all of theirs, so the batch stays within the class's time.
                batch, limits, asked = [], [], goal_verdict.seconds
                while waiting and len(batch) < processes and left - sum(limits) > 0.0:
                    pair = waiting.pop(0)
                    # Not one whose loading pose or goal posture was refused since the round's list was made.
                    if not pair.get("dropped") and follows(pair):
                        batch.append(pair)
                        limits.append(min(float(limit), left - sum(limits)))
                clock["until"] += goal_verdict.seconds - asked  # asking is not on the class's search time
                began, took_all = perf_counter(), 0.0
                regrown: set = set()  # the goal postures whose kept goal tree a search of this batch grew
                results = (search_together(batch, limits, [pair_seed(seed, pair, done) for pair in batch], regrown)
                           if batch else iter(()))
                taken = 0  # the results taken, in batch order
                for pair, own_limit, (result, took) in zip(batch, limits, results):
                    taken += 1
                    if result is None:  # its child hung: as if not searched, and not searched again
                        pair["dropped"] = True
                        tried["hung"] += 1
                        continue
                    confs, found, marks = result
                    # The travel to a found path's loading posture and the steps after it come on top of the class's
                    # search time, also when they fail it.
                    took_all += took - marks["post_s"] - marks.get("reach_s", 0.0)
                    if pair.get("dropped") or not follows(pair):  # by a result before it: as if not searched
                        continue
                    tree = grown.get(pair["goal_posture"], {}).get("tree")
                    carry = book(pair, confs, found, marks, own_limit, own_limit >= float(limit))
                    if carry is not None:
                        results.close()
                        return carry
                    if grown.get(pair["goal_posture"], {}).get("tree") is not tree:
                        regrown.add(pair["goal_posture"])
                # * A pair whose goal posture's tree a search before it grew would, searched in turn, have grown on
                # * from that tree: ``search_together`` stopped there, and it and those after it count as not searched
                # * yet and come first in the next batch.
                waiting[:0] = batch[taken:]
                # The class's time goes down by the searches' own time, not by how long they took side by side.
                clock["until"] += (perf_counter() - began) - took_all

    def finish_times() -> None:
        timings["follow_on_s"], timings["drive_in_s"] = goal_verdict.seconds, start_verdict.seconds
        if reach_verdict.accept is not None:
            timings["reach_s"] = reach_verdict.seconds
        # Of the drive in's time, the follower's simulation and the checks of its traces (``DriveIn.follow``).
        checks = getattr(start_verdict.accept, "follow", None) or {}
        timings.update({f"drive_{key}": float(checks[key]) for key in ("simulate_s", "trace_check_s")
                        if key in checks})
        record["goal"]["refused"] = sum(1 for why_not in ends.values() if why_not)

    # * Rule 2: the drive in first, for every class (its grid too when its listed poses give no pair).
    for name in classes:
        while classes[name]["tiers"] and not classes[name]["waiting"]:
            add_tier(name)
        ask(name, DRIVE_CHECKS * width)
    timings["drive_first_s"] = start_verdict.seconds

    def taken(name: str, result, why: str):
        """A class's carry, booked and returned as :func:`plan_carry` gives it."""
        classes[name]["tried"]["outcome"] = "carry"
        record["picked_because"] = why
        log(f"[carry] carry found from {record['start']['label']} ({record['start']['carry']}) after "
            f"{record['searches']} search(es): {why}")
        finish_times()
        room = api._least_room(result[0], names)
        if room["near"]:
            log(f"[carry] the path passes {room['room_deg']:.1f} deg from a limit of {room['joint']}, at row "
                f"{room['row']}")
        return result[0], {**result[1], **info, "derived_start_conf": [float(v) for v in result[0][0]],
                           "path_least_room": room}

    # * The authored goal posture first: class by class the pairs that end on it, with a share of each class's time.
    spent = 0.0
    for index, name in enumerate(classes if authored is not None else ()):
        tried, began = classes[name]["tried"], perf_counter()
        result, used = search_class(name, AUTHORED_SHARE * (max_time - spent) / (len(classes) - index), True)
        spent += used
        tried["seconds"] += perf_counter() - began
        if result is not None:
            return taken(name, result, f"{name} is the first class with a carry to the authored goal posture")
        count = sum(1 for pair in classes[name]["every"] if pair["authored"])
        log(f"[carry] {name}: no carry to the authored goal posture ({count} pair(s) end on it, {used:.0f} s of "
            f"searches)")
    # * Rules 3 and 4: class by class, each with an even share of the search time that is left.
    if goal_reference is not None:
        rooms_first()
    for index, name in enumerate(classes):
        tried, began = classes[name]["tried"], perf_counter()
        result, used = search_class(name, (max_time - spent) / (len(classes) - index),
                                    None if authored is None else False)
        spent += used
        tried["seconds"] += perf_counter() - began
        if result is not None:
            earlier = [f"{other}: {class_text(record['classes'][other])}" for other in list(classes)[:index]]
            return taken(name, result, f"{name} is the most wanted class" if not earlier else
                         f"{name} is the next class after " + "; ".join(earlier))
        refused = sorted({pair["goal_posture"] for pair in classes[name]["every"] if ends.get(pair["goal_posture"])})
        tried["goal_postures_refused"] = [{"goal_posture": posture, "reason": ends[posture]} for posture in refused]
        tried["pairs_left_out"] = sum(1 for pair in classes[name]["every"] if ends.get(pair["goal_posture"]))
        if tried["pairs"] and all(closed(pair) for pair in classes[name]["every"]) and (
                tried["pairs_left_out"] < tried["pairs"]):
            tried["stopped"] = "the goal tree did not leave its pocket"
        tried["poses_not_asked"] = len(classes[name]["waiting"])
        tried["outcome"] = ("no_loading_posture" if not tried["start_postures"] else
                            "no_room" if not tried["pairs"] and tried["room_refused"] else
                            "no_goal_match" if not tried["pairs"] else
                            "goals_refused" if tried["pairs_left_out"] == tried["pairs"] and not tried["searches"]
                            else
                            "no_drive_in" if not tried["drive_passed"] else
                            "no_route" if not tried["routes_found"] else "refused")
        log(f"[carry] {name}: {class_text(tried)}")
    finish_times()
    return None, info


def _margins_text() -> str:
    """The margins in words."""
    return (f"{1e3 * PLAN_MARGIN:g} mm from everything, {1e3 * FLOOR_MARGIN:g} mm from the floor, a tool "
            f"{1e3 * OWN_ARM_MARGIN:g} mm from its own arm")


def _clamps_text(clamps: Sequence[Dict[str, Any]], most: int = 4) -> str:
    """Clamped pairs in words, closest first: "a - b 1.5 mm (usual 10), ... and 2 more"."""
    shown = [f"{' - '.join(clamp['pair'])} {clamp['kept_mm']:g} mm (usual {clamp['usual_mm']:g})"
             for clamp in clamps[:most]]
    return ", ".join(shown) + (f" and {len(clamps) - most} more" if len(clamps) > most else "")


def _covers(grown_with: Optional[Dict[str, Any]], wanted: Optional[Dict[str, Any]]) -> bool:
    """Whether nodes checked with the margins ``grown_with`` keep the margins ``wanted`` too (both the
    ``SearchCheck`` keywords of ``ArmPlanMargins.clamped``; None: contact only)."""
    if wanted is None or grown_with is wanted:
        return True
    if grown_with is None:
        return False
    had, want = grown_with["pair_margins"], wanted["pair_margins"]
    return grown_with["margin"] >= wanted["margin"] and all(
        had.get(pair, grown_with["margin"]) >= want.get(pair, wanted["margin"]) for pair in set(had) | set(want))


def class_text(tried: Dict[str, Any]) -> str:
    """What became of a class that gave no carry, in a sentence, from its record (``plan_carry``'s ``classes``)."""
    close = tried.get("room_refused", 0)
    room = (f"; {close} loading posture(s) refused for less than {100 * ROOM_M:.0f} cm room at the goal"
            if close and tried["outcome"] not in ("no_loading_posture", "no_room") else "")
    return _class_text(tried) + room


def _class_text(tried: Dict[str, Any]) -> str:
    """:func:`class_text` without the postures refused for room."""
    def reasons(entries) -> str:
        return "; ".join(sorted({str(entry["reason"])[:120] for entry in entries}))

    outcome = tried["outcome"]
    if outcome == "no_loading_posture":
        return f"none of its {tried['poses']} loading pose(s) can be held free of collision"
    if outcome == "no_goal_match":
        return f"{tried['start_postures']} loading posture(s), none on the IK solutions of a goal posture"
    if outcome == "no_room":
        return (f"all {tried['room_refused']} loading posture(s) on a goal posture's IK solutions have less than "
                f"{100 * ROOM_M:.0f} cm room at the goal")
    if outcome == "goals_refused":
        return (f"its {tried['pairs']} pair(s) all end on goal postures the follow-on check refused, each on the "
                f"whole turns asked "
                f"({reasons(tried['goal_postures_refused'])})")
    if outcome == "no_drive_in":
        refused = [entry for entry in tried["drive_in"] if not entry["passed"]]
        def pose(entry) -> tuple:
            return (entry["tier"], entry["label"], tuple(entry["midpoint"]), entry["roll_deg"])

        late, poses = len({pose(entry) for entry in refused if entry["timed_out"]}), len(set(map(pose, refused)))
        more = f" ({tried['poses_not_asked']} more not asked)" if tried.get("poses_not_asked") else ""
        return (f"the drive in took none of the {poses} loading pose(s) asked about{more}, {late} of them refused for "
                f"lack of time only, not proven ({reasons(refused)})")
    spent = (f"{tried['searches']} search(es) in {tried['seconds']:.0f} s, "
             + (f"{tried['hung']} more gave no answer, " if tried["hung"] else "")
             + ("its time ran out" if tried["timed_out"] else f"searches stopped: {tried['stopped']}"
                if tried["stopped"] else "every other pair had all its rounds" if tried["hung"]
                else "every pair had all its rounds")
             + (f", {tried['pairs_left_out']} pair(s) left out for a goal posture the follow-on check refused on "
                  "the whole turns asked"
                if tried["pairs_left_out"] else ""))
    if outcome == "no_route":
        return f"no search connected: {spent}"
    texts = (("goals_rejected", "end posture(s) refused by the follow-on check"),
             ("starts_rejected", "loading posture(s) refused by the drive in"),
             ("reach_rejected", "loading posture(s) the arms' travel to load does not reach"),
             ("post_failed", "path(s) failed after the search"))
    parts = [f"{len(tried[key])} {text} ({reasons(tried[key])})" for key, text in texts if tried[key]]
    return f"{tried['routes_found']} path(s) found, none kept: {'; '.join(parts)}; {spent}"


def failure(record: Dict[str, Any]) -> Tuple[str, str]:
    """Why no carry was found: the ``failure_reason`` and a sentence, from :func:`plan_carry`'s record."""
    goal = record["goal"]
    if not goal["free"]:
        return "carry_goal_unholdable", (
            "the goal pose is out of an arm's reach" if not goal["branch_pairs"] else
            f"all {goal['branch_pairs']} posture(s) at the goal pose collide")
    if not record["classes"]:
        return "carry_no_class", "no class of loading poses was asked for"
    furthest = max((tried["outcome"] for tried in record["classes"].values()), key=list(OUTCOMES).index)
    reason = OUTCOMES[furthest]
    if furthest == "refused":
        # One name when every found path failed the same way.
        kinds = [key for key in ("goals_rejected", "starts_rejected", "reach_rejected", "post_failed")
                 if record[key]]
        if len(kinds) == 1:
            reason = {"goals_rejected": "carry_goals_refused", "starts_rejected": "carry_starts_refused",
                      "reach_rejected": "carry_loading_not_reachable", "post_failed": "carry_post_failed"}[kinds[0]]
    return reason, "; ".join(f"{name}: {class_text(tried)}" for name, tried in record["classes"].items())
