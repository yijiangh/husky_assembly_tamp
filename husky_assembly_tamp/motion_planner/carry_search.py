"""A bar's carry planned by the bar-space search (BiRRT), which picks its own loading posture and goal posture.

The search needs both ends given, on the same IK solutions. :func:`plan_carry` finds them, by four rules:

1. The classes of loading poses are tried in a wanted order (``CLASS_ORDER``).
2. The drive in comes first: before any search, the best few loading poses of every class are asked about
   (``start_accept``: can the base drive in with the arms like this?) and those that pass are ranked by how easily.
3. Within a class the loading pose is picked by the goal: its posture must be on the same IK solutions
   (``ik_labels``) as a collision-free posture at the goal pose, nearest in joint space first. The roll about the
   bar's axis is free: the listed poses are offered with every roll, then the class's grid of midpoints.
4. The next class gets its turn only when a class has no drive in or no carry: no posture on a goal posture's IK
   solutions, no path found in its share of the time, or the end refused (``goal_accept``: can the insert and
   the retreat follow?).

A pair is searched briefly first (``PAIR_TIMES``); the steps after the search run on the first path whose two ends
are taken (``api.plan_constrained_dual_arm``).

! Imports the roadmap package for the postures (``sampling.expand_bar_pose``); it reads no roadmap.
"""
from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet_planning as pp

from husky_assembly_tamp.motion_planner import api, ik_labels
from husky_assembly_tamp.motion_planner.contacts import strict_carry_state
from husky_assembly_tamp.motion_planner.floor import floor_added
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
    expand_bar_pose,
    fast_collision_fn,
    new_counters,
)

#: The classes of loading poses, most wanted first. The base is the tight part of a carry: a bar upright in front is
#: narrowest to drive with, a bar along the robot over its back next, a bar across the front makes the robot as
#: wide as the bar.
CLASS_ORDER = ("vertical", "back", "horizontal")
#: Time limits of one search, seconds, round by round: every pair of a class gets the first before any gets the
#: second. A search that finds a path mostly does so within a few seconds.
PAIR_TIMES = (3.0, 10.0, 30.0)
#: Pairs searched per round in one tier of a class (the best ranked ones).
PAIRS_PER_ROUND = 10
#: Loading poses of one tier of a class the drive in is asked about (the nearest to a goal posture): a refusal
#: costs base searches that run out of time.
DRIVE_CHECKS = 4
#: Rolls about the bar's axis every listed loading pose is offered with, degrees (``carry.ROLL_STEP_DEG`` apart).
ROLLS_DEG = tuple(np.arange(-180.0, 180.0, ROLL_STEP_DEG))
#: Joints closer than this, radians, are the same posture to ``goal_accept`` and ``start_accept``.
SAME_POSTURE = 1e-4
#: Steps of one search: far more than its time limit allows, so the time limit is what ends it.
SEARCH_ITERATIONS = 1000000
#: What became of a class, from least to most progress; the furthest any class got is the plan's failure.
OUTCOMES = {"no_loading_posture": "carry_no_loading_posture", "no_goal_match": "carry_no_start_on_goal_solutions",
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
    ``roll``)."""
    out = []
    for pose in poses:
        out.append(dict(pose))
        out.extend({**pose, "roll_deg": float(roll), "source": "roll"} for roll in ROLLS_DEG
                   if abs((roll - pose["roll_deg"] + 180.0) % 360.0 - 180.0) > 1e-6)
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
                   counters: Dict[str, float]) -> List[Dict[str, Any]]:
    """Every collision-free posture at each loading pose, each joint on the whole turn with the most room to its
    limits.

    Args:
        tools (WorkerTools): the holding model and the collision check of the live scene.
        world_from_robot (np.ndarray): the robot's base pose, 4x4.
        poses (Sequence[Dict[str, Any]]): loading poses: ``carry`` (the class), ``midpoint`` and ``roll_deg``
            (``carry.carry_bar_pose``), and ``label`` and ``source`` for the record.
        counters (Dict[str, float]): tally of the IK and collision calls.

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
                     for posture in expand_bar_pose(tools, world_from_bar, home, counters, allow_rescue=False))
    return found


def pair_up(starts: Sequence[Dict[str, Any]], goals: Sequence[Sequence[float]],
            limits: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """The (start, goal) pairs the search can join: both on the same IK solutions; nearest in joint space first.

    Args:
        starts (Sequence[Dict[str, Any]]): loading postures (:func:`start_postures`).
        goals (Sequence[Sequence[float]]): the goal pose's postures, twelve joints each.
        limits (Dict[str, np.ndarray]): each arm's joint limits.

    Returns:
        List[Dict[str, Any]]: per pair ``start`` (the loading posture), ``goal`` (the goal posture on the whole
        turns nearest the start) and ``joint_distance`` (between the two, radians).
    """
    pairs = []
    for start in starts:
        for goal in goals:
            near = rebranch12(goal, start["conf"], limits)
            if not ik_labels.clear_differences(start["conf"], near):
                pairs.append({"start": start, "goal": near, "joint_distance": l2(start["conf"], near)})
    return sorted(pairs, key=lambda pair: pair["joint_distance"])


class Verdicts:
    """A caller's say on postures (``goal_accept``, ``start_accept``), each posture asked once and timed.

    Attributes:
        seconds (float): time spent asking.
        refused (List[Dict[str, Any]]): per refused posture, in the order asked: ``conf`` and ``reason``.
    """

    def __init__(self, accept: Optional[Callable[[np.ndarray], str]]) -> None:
        self.accept, self.seconds, self.refused = accept, 0.0, []
        self._known: Dict[Tuple[int, ...], str] = {}

    def __call__(self, conf12: Sequence[float]) -> str:
        """"" when the posture is taken (or there is nobody to ask), else why not."""
        if self.accept is None:
            return ""
        key = tuple(int(round(float(value) / SAME_POSTURE)) for value in conf12)
        if key not in self._known:
            started = perf_counter()
            self._known[key] = str(self.accept(np.asarray(conf12, dtype=float)) or "")
            self.seconds += perf_counter() - started
            if self._known[key]:
                self.refused.append({"conf": [float(v) for v in conf12], "reason": self._known[key]})
        return self._known[key]


# -----------------------------------------------------------------------------
# * The plan
# -----------------------------------------------------------------------------


def plan_carry(planner, start_state, *, active_bar_id: str, goal_ee_frames: Dict[str, Any],
               loading_poses: Sequence[Dict[str, Any]], home_conf: Sequence[float],
               goal_accept: Optional[Callable[[np.ndarray], str]] = None,
               start_accept: Optional[Callable[[np.ndarray], str]] = None,
               max_time: float = 180.0, pair_times: Sequence[float] = PAIR_TIMES,
               class_order: Optional[Sequence[str]] = CLASS_ORDER, grid_step_m: float = 0.3,
               random_seed: Optional[int] = None, log: Callable[[str], None] = print,
               **search_options: Any) -> Tuple[Optional[List[np.ndarray]], Dict[str, Any]]:
    """Plan a bar's carry with the BiRRT from a loading posture to the goal pose, both ends picked here.

    Planned strictly and over the floor, as ``api.plan_constrained_dual_arm`` does by default.

    Args:
        planner: the compas_fab planner, the cell loaded.
        start_state: the carry's start state; the robot's joints in it do not matter.
        active_bar_id (str): the carried bar's rigid-body name.
        goal_ee_frames (Dict[str, Any]): the goal flange frames, ``left`` and ``right``.
        loading_poses (Sequence[Dict[str, Any]]): the listed loading poses (:func:`start_postures`); each class's
            first tier is its listed poses at every roll, its second the class grid.
        home_conf (Sequence[float]): the robot's home joints (twelve).
        goal_accept (Optional[Callable[[np.ndarray], str]]): asked about the joints a found path ends on: "" to
            take them, or why not.
        start_accept (Optional[Callable[[np.ndarray], str]]): asked the same about loading postures, before the
            searches. When it has a ``summary(conf)`` giving ``direct`` and ``length_m`` (``DriveIn``), the poses
            it takes are ranked by them: a straight drive first, then the shortest.
        max_time (float): the time for the searches, seconds, shared evenly by the classes still to try; the
            drive-in checks before them and the steps after an accepted path come on top.
        pair_times (Sequence[float]): the time limit of one search, round by round, seconds.
        class_order (Optional[Sequence[str]]): the classes of loading poses, most wanted first; a class left out
            is not used. None: no preference, all classes as one.
        grid_step_m (float): spacing of the class grid's midpoints, metres; 0 for no grid.
        random_seed (Optional[int]): makes the searches' seeds; None draws new ones every run.
        log (Callable[[str], None]): gets a line per step.
        **search_options: handed to ``api.plan_constrained_dual_arm`` (``position_res``, ``round_corners``,
            ``dense_check_step_deg``, ``sample_fn``, ...).

    Returns:
        Tuple[Optional[List[np.ndarray]], Dict[str, Any]]: the path (None when no carry was found) and the info
        of the search that made it, with ``carry_search``: ``goal`` (branch pairs and free postures), ``classes``
        (per class, in the order tried: poses, postures, pairs, ``drive_in`` per pose asked about, searches, paths
        found, refusals, seconds and ``outcome``: ``carry`` or a key of ``OUTCOMES``), ``picked_because``,
        ``timings`` (seconds: ``enumerate_s``, ``drive_in_s``, of which ``drive_first_s`` before the searches,
        ``search_s``, ``follow_on_s``, ``post_process_s``, ``total_s``) and ``start`` (the picked loading
        posture). Without a path, ``failure_reason`` is ``carry_goal_unholdable`` or says how far the best class
        got (``OUTCOMES``; ``carry_goals_refused``, ``carry_starts_refused`` or ``carry_post_failed`` when all
        found paths failed the same way), and ``carry_search["why"]`` says it class by class.
    """
    wall = perf_counter()
    strict_state, removed = strict_carry_state(start_state)
    with floor_added(planner, strict_state) as state:
        confs, info = _plan_carry(planner, state, active_bar_id, goal_ee_frames, loading_poses, home_conf,
                                  Verdicts(goal_accept), Verdicts(start_accept), float(max_time), pair_times,
                                  class_order, grid_step_m, np.random.default_rng(random_seed), log, search_options)
    planner.set_robot_cell_state(start_state)
    info["strict_contacts"] = {"allowances_removed": len(removed)}
    record = info["carry_search"]
    for key in ("goals_rejected", "starts_rejected", "post_failed"):
        record[key] = [entry for tried in record["classes"].values() for entry in tried[key]]
    record["timings"]["total_s"] = perf_counter() - wall
    if confs is None:
        info["failure_reason"], record["why"] = failure(record)
        log(f"[carry] no carry: {record['why']}")
    return confs, info


def _plan_carry(planner, state, active_bar_id, goal_ee_frames, loading_poses, home_conf, goal_verdict: Verdicts,
                start_verdict: Verdicts, max_time: float, pair_times, class_order, grid_step_m: float, rng, log,
                search_options: Dict[str, Any]) -> Tuple[Optional[List[np.ndarray]], Dict[str, Any]]:
    """:func:`plan_carry` in the strict state with the floor; the record's reasons and total time are added there."""
    timings = {"enumerate_s": 0.0, "drive_in_s": 0.0, "drive_first_s": 0.0, "search_s": 0.0, "follow_on_s": 0.0,
               "post_process_s": 0.0}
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
    counters = new_counters()
    goals = [posture["conf"] for posture in expand_bar_pose(tools, world_from_bar_goal,
                                                            [("home", list(home_conf))], counters)]
    record["goal"] = {"branch_pairs": int(counters.get("endpoint_pairs", 0)), "free": len(goals)}
    timings["enumerate_s"] += perf_counter() - phase
    log(f"[carry] goal pose: {len(goals)} free posture(s) of {record['goal']['branch_pairs']} branch pair(s)")
    if not goals:
        return None, info
    base_frame = getattr(state, "robot_base_frame", None)
    world_from_robot = np.eye(4) if base_frame is None else matrix_from_pose(api._pp_pose_from_frame(base_frame))
    how_easily = getattr(start_verdict.accept, "summary", None)

    # * Rule 1: the classes in the wanted order; without one, all of them as one class.
    wanted = [(carry,) for carry in class_order] if class_order is not None else [tuple(CARRY_CLASSES)]
    width = 1 if class_order is not None else len(CARRY_CLASSES)
    classes = {}
    for carries in wanted:
        tiers = [("listed", with_rolls(loading_poses)), ("grid", grid_poses(grid_step_m) if grid_step_m > 0 else [])]
        tiers = [(tier, [pose for pose in poses if pose["carry"] in carries]) for tier, poses in tiers]
        tried = {"poses": 0, "start_postures": 0, "pairs": 0, "drive_in": [], "drive_passed": 0, "searches": 0,
                 "routes_found": 0, "goals_rejected": [], "starts_rejected": [], "post_failed": [], "seconds": 0.0,
                 "timed_out": False, "outcome": None}
        record["classes"]["/".join(carries)] = tried
        classes["/".join(carries)] = {"tiers": [tier for tier in tiers if tier[1]], "pairs": [], "tried": tried}

    def add_tier(name: str) -> None:
        """Rules 2 and 3 for a class's next tier of loading poses: the pairs on a goal posture's IK solutions, the
        drive in asked about the nearest few poses, and the pairs of the poses it takes, easiest drive first."""
        tried, phase, drive_before = classes[name]["tried"], perf_counter(), start_verdict.seconds
        tier, poses = classes[name]["tiers"].pop(0)
        starts = start_postures(tools, world_from_robot, poses, counters)
        pairs = pair_up(starts, goals, model.limits)
        ease: Dict[int, Optional[Tuple[bool, float]]] = {}  # loading pose -> how easily it drives in; None: refused
        for start in starts:
            start["tier"] = tier
        for pair in pairs:
            start = pair["start"]
            if start["pose"] in ease:
                continue
            if len(ease) >= DRIVE_CHECKS * width:
                break
            why_not = start_verdict(start["conf"])
            drive = how_easily(start["conf"]) if how_easily is not None and not why_not else {}
            ease[start["pose"]] = None if why_not else (not drive.get("direct", False), drive.get("length_m", 0.0))
            tried["drive_in"].append({key: start[key] for key in ("carry", "label", "source", "midpoint", "roll_deg")}
                                     | {"tier": tier, "passed": not why_not, "reason": why_not,
                                        "direct": drive.get("direct"), "length_m": drive.get("length_m")})
        kept = [pair for pair in pairs if ease.get(pair["start"]["pose"]) is not None]
        classes[name]["pairs"].append(sorted(kept, key=lambda pair: (ease[pair["start"]["pose"]],
                                                                     pair["joint_distance"])))
        passed = sum(1 for verdict in ease.values() if verdict is not None)
        for key, more in (("poses", len(poses)), ("start_postures", len(starts)), ("pairs", len(pairs)),
                          ("drive_passed", passed)):
            tried[key] += more
        timings["enumerate_s"] += perf_counter() - phase - (start_verdict.seconds - drive_before)
        log(f"[carry] {name}, {tier}: {len(poses)} loading pose(s), {len(starts)} free posture(s), {len(pairs)} "
            f"pair(s) on a goal posture's IK solutions; the drive in takes {passed} of {len(ease)} pose(s) asked")

    def search(pair: Dict[str, Any], limit: float):
        """One search for a pair, its ends asked about, and the steps after it when they are taken."""
        marks: Dict[str, Any] = {}

        def accept(path: List[np.ndarray]) -> str:
            marks["found"] = perf_counter()
            why_not = goal_verdict(path[-1])
            marks["refused"] = "goal" if why_not else ""
            if not why_not:
                why_not = start_verdict(path[0])
                marks["refused"] = "start" if why_not else ""
            marks["asked"] = perf_counter()
            return why_not

        called, asked_before = perf_counter(), goal_verdict.seconds + start_verdict.seconds
        confs, found = api.plan_constrained_dual_arm(
            planner, api._state_with_conf12(state, pair["start"]["conf"], names), active_bar_id=active_bar_id,
            goal_conf=pair["goal"], goal_turns_free=True, accept_found=accept, floor=False, strict_contacts=False,
            **{"max_time": limit, "max_attempts": 1, "max_iterations": SEARCH_ITERATIONS,
               "random_seed": int(rng.integers(2 ** 31)), **search_options})
        done = perf_counter()
        # The two checks keep their own time; the steps after the search start once the ends were asked about.
        timings["post_process_s"] += done - marks.get("asked", done)
        timings["search_s"] += (marks.get("asked", done) - called
                                - (goal_verdict.seconds + start_verdict.seconds - asked_before))
        return confs, found, marks

    def search_class(name: str, until: float):
        """Rounds of searches over a class's pairs until a path's two ends are taken, or its time is up."""
        tried, tiers = classes[name]["tried"], classes[name]["pairs"]
        for limit in pair_times:
            for tier in range(2):
                if tier == len(tiers):
                    if not classes[name]["tiers"]:
                        break
                    add_tier(name)  # the grid, once the listed poses had their first round
                for pair in [pair for pair in tiers[tier] if not pair.get("dropped")][:PAIRS_PER_ROUND * width]:
                    start = pair["start"]
                    left = until - perf_counter()
                    if left <= 0.0:
                        tried["timed_out"] = True
                        return None
                    if pair.get("dropped"):  # its loading pose was refused since the round's list was made
                        continue
                    confs, found, marks = search(pair, min(float(limit), left))
                    record["searches"] += 1
                    tried["searches"] += 1
                    what = {key: start[key] for key in ("carry", "label", "source", "tier")}
                    reason = str(found.get("failure_reason") or "")
                    if "found" in marks:
                        record["routes_found"] += 1
                        tried["routes_found"] += 1
                    if confs is not None:
                        record["start"] = {**what, "midpoint": start["midpoint"], "roll_deg": start["roll_deg"],
                                           "joint_distance": pair["joint_distance"], "search_limit_s": float(limit),
                                           "searches_before": record["searches"] - 1}
                        return confs, found
                    if marks.get("refused") == "goal":
                        pair["dropped"] = True
                        tried["goals_rejected"].append({**what, "reason": found.get("refused")})
                        log(f"[carry] end posture of a path from {start['label']} refused: {found.get('refused')}")
                    elif marks.get("refused") == "start":
                        # This arm posture cannot drive in where the one asked about first could: the pose goes.
                        for other in tiers[tier]:
                            other["dropped"] = other.get("dropped") or other["start"]["pose"] == start["pose"]
                        tried["starts_rejected"].append({**what, "reason": found.get("refused")})
                        log(f"[carry] loading posture {start['label']} refused: {str(found.get('refused'))[:160]}")
                    elif "found" in marks:
                        # Both ends were taken, and a step after the search failed the path.
                        pair["dropped"] = True
                        tried["post_failed"].append({**what, "reason": reason})
                        log(f"[carry] a path from {start['label']} failed after the search: {reason}")
                    elif reason in ("start_in_collision", "goal_in_collision"):
                        pair["dropped"] = True  # compas_fab's check of the ends disagrees with the fast one
        return None

    def finish_times() -> None:
        timings["follow_on_s"], timings["drive_in_s"] = goal_verdict.seconds, start_verdict.seconds

    # * Rule 2: the drive in first, for every class (its grid too when its listed poses give nothing to search).
    for name in classes:
        while classes[name]["tiers"] and not any(classes[name]["pairs"]):
            add_tier(name)
    timings["drive_first_s"] = start_verdict.seconds

    # * Rules 3 and 4: class by class, each with an even share of the time that is left.
    started = perf_counter()
    for index, name in enumerate(classes):
        tried, began = classes[name]["tried"], perf_counter()
        share = (max_time - (began - started)) / (len(classes) - index)
        result = search_class(name, began + share)
        tried["seconds"] = perf_counter() - began
        if result is not None:
            tried["outcome"] = "carry"
            earlier = [f"{other}: {class_text(record['classes'][other])}" for other in list(classes)[:index]]
            record["picked_because"] = (f"{name} is the most wanted class" if not earlier else
                                        f"{name} is the next class after " + "; ".join(earlier))
            log(f"[carry] carry found from {record['start']['label']} ({record['start']['carry']}) after "
                f"{record['searches']} search(es): {record['picked_because']}")
            finish_times()
            return result[0], {**result[1], **info, "derived_start_conf": [float(v) for v in result[0][0]]}
        tried["outcome"] = ("no_loading_posture" if not tried["start_postures"] else
                            "no_goal_match" if not tried["pairs"] else
                            "no_drive_in" if not tried["drive_passed"] else
                            "no_route" if not tried["routes_found"] else "refused")
        log(f"[carry] {name}: {class_text(tried)}")
    finish_times()
    return None, info


def class_text(tried: Dict[str, Any]) -> str:
    """What became of a class that gave no carry, in a sentence, from its record (``plan_carry``'s ``classes``)."""
    def reasons(entries) -> str:
        return "; ".join(sorted({str(entry["reason"])[:120] for entry in entries}))

    outcome = tried["outcome"]
    if outcome == "no_loading_posture":
        return f"none of its {tried['poses']} loading pose(s) can be held free of collision"
    if outcome == "no_goal_match":
        return f"{tried['start_postures']} loading posture(s), none on the IK solutions of a goal posture"
    if outcome == "no_drive_in":
        refused = [entry for entry in tried["drive_in"] if not entry["passed"]]
        return f"the drive in refused all {len(refused)} loading pose(s) asked about ({reasons(refused)})"
    spent = (f"{tried['searches']} search(es) in {tried['seconds']:.0f} s, "
             + ("its time ran out" if tried["timed_out"] else "every pair had all its rounds"))
    if outcome == "no_route":
        return f"no search connected: {spent}"
    texts = (("goals_rejected", "end posture(s) refused by the follow-on check"),
             ("starts_rejected", "loading posture(s) refused by the drive in"),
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
    furthest = max((tried["outcome"] for tried in record["classes"].values()), key=list(OUTCOMES).index)
    reason = OUTCOMES[furthest]
    if furthest == "refused":
        # One name when every found path failed the same way.
        kinds = [key for key in ("goals_rejected", "starts_rejected", "post_failed") if record[key]]
        if len(kinds) == 1:
            reason = {"goals_rejected": "carry_goals_refused", "starts_rejected": "carry_starts_refused",
                      "post_failed": "carry_post_failed"}[kinds[0]]
    return reason, "; ".join(f"{name}: {class_text(tried)}" for name, tried in record["classes"].items())
