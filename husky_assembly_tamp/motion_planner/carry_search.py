"""A bar's carry planned by the bar-space search (BiRRT), which picks its own loading posture and goal posture.

The search needs both ends given, on the same IK solutions. As the roadmap backend does
(``holding_prm.online.plan_on_roadmap``), :func:`plan_carry` finds them itself:

1. every collision-free posture at the goal pose and at the loading poses (``sampling.expand_bar_pose``);
2. the (start, goal) pairs on the same IK solutions (``ik_labels``), nearest in joint space first;
3. one short search per pair, in rounds of rising time limits; the two ends of a found path are then asked about
   (``goal_accept``: can the insert and the retreat follow? ``start_accept``: can the base drive in?), each
   posture once;
4. the steps after the search on the first accepted path (``api.plan_constrained_dual_arm``).

! Imports the roadmap package for the postures; it reads no roadmap.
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
from husky_assembly_tamp.motion_planner.holding_prm.carry import CARRY_CLASSES, candidate_grid, carry_bar_pose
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

#: Time limits of one search, seconds, round by round: every pair gets the first before any gets the second. A search
#: that finds a path mostly does so within a few seconds, so many pairs tried briefly beat a few tried long.
PAIR_TIMES = (3.0, 10.0, 30.0)
#: A loading pose refused by ``start_accept`` in this many arm postures is dropped with all its other postures, as on
#: the roadmap (``online.START_POSE_REFUSALS``): the bar is what gets in the way of a drive.
START_POSE_REFUSALS = 1
#: Joints closer than this, radians, are the same posture to ``goal_accept`` and ``start_accept``.
SAME_POSTURE = 1e-4
#: Steps of one search: far more than its time limit allows, so the time limit is what ends it.
SEARCH_ITERATIONS = 1000000


# -----------------------------------------------------------------------------
# * Candidates: loading poses, the postures at them and at the goal, and the pairs
# -----------------------------------------------------------------------------


def grid_poses(step_m: float) -> List[Dict[str, Any]]:
    """The grid of loading poses of the three classes (``carry.candidate_grid``), as :func:`plan_carry` takes them."""
    return [{**entry, "label": f"grid_{entry['carry']}", "source": "grid"} for entry in candidate_grid(step_m)
            if entry["carry"] in CARRY_CLASSES]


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
    """Every collision-free posture at each loading pose, on the whole turns nearest home.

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
        found.extend({"conf": np.asarray(posture["conf"], dtype=float), **note}
                     for posture in expand_bar_pose(tools, world_from_bar, home, counters))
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
               loading_poses: Sequence[Tuple[str, Sequence[Dict[str, Any]]]], home_conf: Sequence[float],
               goal_accept: Optional[Callable[[np.ndarray], str]] = None,
               start_accept: Optional[Callable[[np.ndarray], str]] = None,
               max_time: float = 180.0, pair_times: Sequence[float] = PAIR_TIMES,
               random_seed: Optional[int] = None, log: Callable[[str], None] = print,
               **search_options: Any) -> Tuple[Optional[List[np.ndarray]], Dict[str, Any]]:
    """Plan a bar's carry with the BiRRT from a loading posture to the goal pose, both ends picked here.

    Planned strictly and over the floor, as ``api.plan_constrained_dual_arm`` does by default.

    Args:
        planner: the compas_fab planner, the cell loaded.
        start_state: the carry's start state; the robot's joints in it do not matter.
        active_bar_id (str): the carried bar's rigid-body name.
        goal_ee_frames (Dict[str, Any]): the goal flange frames, ``left`` and ``right``.
        loading_poses (Sequence[Tuple[str, Sequence[Dict[str, Any]]]]): named groups of loading poses
            (:func:`start_postures`), in the order to try them: in each round of searches a group's pairs come
            after those of the groups before it, and a group is only solved once it is reached.
        home_conf (Sequence[float]): the robot's home joints (twelve).
        goal_accept (Optional[Callable[[np.ndarray], str]]): asked about the joints a found path ends on: "" to
            take them, or why not.
        start_accept (Optional[Callable[[np.ndarray], str]]): asked the same about the loading posture of a found
            path whose end was taken.
        max_time (float): no search starts after this many seconds; the steps after an accepted path still run.
        pair_times (Sequence[float]): the time limit of one search, round by round, seconds.
        random_seed (Optional[int]): makes the searches' seeds; None draws new ones every run.
        log (Callable[[str], None]): gets a line per step.
        **search_options: handed to ``api.plan_constrained_dual_arm`` (``position_res``, ``round_corners``,
            ``dense_check_step_deg``, ``sample_fn``, ...).

    Returns:
        Tuple[Optional[List[np.ndarray]], Dict[str, Any]]: the path (None when no carry was found) and the info
        of the search that made it, with ``carry_search``: ``goal`` (branch pairs and free postures), ``stages``
        (per group: poses, postures, pairs), ``searches``, ``routes_found``, ``goals_rejected``,
        ``starts_rejected``, ``post_failed``, ``stopped`` (``found``, ``out_of_time`` or ``pairs_exhausted``),
        ``timings`` (seconds: ``enumerate_s``, ``search_s``, ``follow_on_s``, ``drive_in_s``, ``post_process_s``,
        ``total_s``) and ``start`` (the picked loading posture). Without a path, ``failure_reason`` is one of
        ``carry_goal_unholdable``, ``carry_no_loading_posture``, ``carry_no_start_on_goal_solutions``,
        ``carry_no_route``, ``carry_goals_refused``, ``carry_starts_refused``, ``carry_ends_refused`` or
        ``carry_post_failed``, and ``carry_search["why"]`` says it in a sentence.
    """
    wall = perf_counter()
    strict_state, removed = strict_carry_state(start_state)
    with floor_added(planner, strict_state) as state:
        confs, info = _plan_carry(planner, state, active_bar_id, goal_ee_frames, loading_poses, home_conf,
                                  Verdicts(goal_accept), Verdicts(start_accept), float(max_time), pair_times,
                                  np.random.default_rng(random_seed), log, wall, search_options)
    planner.set_robot_cell_state(start_state)
    info["strict_contacts"] = {"allowances_removed": len(removed)}
    record = info["carry_search"]
    record["timings"]["total_s"] = perf_counter() - wall
    if confs is None:
        info["failure_reason"], record["why"] = failure(record)
        log(f"[carry] no carry: {record['why']}")
    return confs, info


def _plan_carry(planner, state, active_bar_id, goal_ee_frames, loading_poses, home_conf, goal_verdict: Verdicts,
                start_verdict: Verdicts, max_time: float, pair_times, rng, log, wall: float,
                search_options: Dict[str, Any]) -> Tuple[Optional[List[np.ndarray]], Dict[str, Any]]:
    """:func:`plan_carry` in the strict state with the floor; the record's reasons and total time are added there."""
    timings = {"enumerate_s": 0.0, "search_s": 0.0, "follow_on_s": 0.0, "drive_in_s": 0.0, "post_process_s": 0.0}
    record: Dict[str, Any] = {"timings": timings, "stages": [], "searches": 0, "routes_found": 0,
                              "goals_rejected": [], "starts_rejected": [], "post_failed": [], "max_time": max_time,
                              "pair_times": [float(limit) for limit in pair_times], "stopped": "pairs_exhausted"}
    info: Dict[str, Any] = {"planner": "birrt_carry", "carry_search": record}
    names = [name for side in api._arm_joint_names(planner.client.robot_cell) for name in side]

    # * 1. The postures at the goal pose.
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

    pairs_of: Dict[str, List[Dict[str, Any]]] = {}

    def pairs_in(name: str, poses: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """A group's pairs, solved when first asked for."""
        if name not in pairs_of:
            phase = perf_counter()
            starts = start_postures(tools, world_from_robot, poses, counters)
            pairs_of[name] = pair_up(starts, goals, model.limits)
            timings["enumerate_s"] += perf_counter() - phase
            record["stages"].append({"stage": name, "poses": len(poses),
                                     "poses_held": len({start["pose"] for start in starts}),
                                     "start_postures": len(starts), "pairs": len(pairs_of[name]), "searches": 0})
            log(f"[carry] {name}: {len(poses)} loading pose(s), {len(starts)} free posture(s), "
                f"{len(pairs_of[name])} pair(s) on the same IK solutions as a goal posture")
        return pairs_of[name]

    refusals_of_pose: Dict[Tuple[str, int], int] = {}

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

        called = perf_counter()
        confs, found = api.plan_constrained_dual_arm(
            planner, api._state_with_conf12(state, pair["start"]["conf"], names), active_bar_id=active_bar_id,
            goal_conf=pair["goal"], goal_turns_free=True, accept_found=accept, floor=False, strict_contacts=False,
            **{"max_time": limit, "max_attempts": 1, "max_iterations": SEARCH_ITERATIONS,
               "random_seed": int(rng.integers(2 ** 31)), **search_options})
        done = perf_counter()
        # The two checks keep their own time; the steps after the search start once the ends were asked about.
        asked_s = goal_verdict.seconds + start_verdict.seconds - timings["follow_on_s"] - timings["drive_in_s"]
        timings["follow_on_s"], timings["drive_in_s"] = goal_verdict.seconds, start_verdict.seconds
        timings["post_process_s"] += done - marks.get("asked", done)
        timings["search_s"] += marks.get("asked", done) - called - asked_s
        return confs, found, marks

    # * 2-4. Rounds of searches over the pairs, group by group, until a path's two ends are taken.
    for limit in pair_times:
        for group, (name, poses) in enumerate(loading_poses):
            for pair in pairs_in(name, poses):
                start = pair["start"]
                pose = (name, start["pose"])
                if pair.get("dropped") or refusals_of_pose.get(pose, 0) >= START_POSE_REFUSALS:
                    continue
                left = max_time - (perf_counter() - wall)
                if left <= 0.0:
                    record["stopped"] = "out_of_time"
                    return None, info
                confs, found, marks = search(pair, min(float(limit), left))
                record["searches"] += 1
                record["stages"][group]["searches"] += 1
                what = {"carry": start["carry"], "label": start["label"], "source": start["source"]}
                reason = str(found.get("failure_reason") or "")
                if "found" in marks:
                    record["routes_found"] += 1
                if confs is not None:
                    record["stopped"] = "found"
                    record["start"] = {**what, "midpoint": start["midpoint"], "roll_deg": start["roll_deg"],
                                       "joint_distance": pair["joint_distance"], "search_limit_s": float(limit),
                                       "searches_before": record["searches"] - 1}
                    log(f"[carry] carry found from {start['label']} ({start['carry']}) after "
                        f"{record['searches']} search(es)")
                    return confs, {**found, **info, "derived_start_conf": [float(v) for v in confs[0]]}
                if marks.get("refused") == "goal":
                    pair["dropped"] = True
                    record["goals_rejected"].append({**what, "reason": found.get("refused")})
                    log(f"[carry] end posture of a path from {start['label']} refused: {found.get('refused')}")
                elif marks.get("refused") == "start":
                    refusals_of_pose[pose] = refusals_of_pose.get(pose, 0) + 1
                    record["starts_rejected"].append({**what, "reason": found.get("refused")})
                    log(f"[carry] loading posture {start['label']} refused: {str(found.get('refused'))[:160]}")
                elif "found" in marks:
                    # Both ends were taken, and a step after the search failed the path.
                    pair["dropped"] = True
                    record["post_failed"].append({**what, "reason": reason})
                    log(f"[carry] a path from {start['label']} failed after the search: {reason}")
                elif reason in ("start_in_collision", "goal_in_collision"):
                    pair["dropped"] = True  # compas_fab's check of the ends disagrees with the fast one
    return None, info


def failure(record: Dict[str, Any]) -> Tuple[str, str]:
    """Why no carry was found: the ``failure_reason`` and a sentence, from :func:`plan_carry`'s record."""
    goal, stages = record["goal"], record["stages"]
    if not goal["free"]:
        return "carry_goal_unholdable", (
            "the goal pose is out of an arm's reach" if not goal["branch_pairs"] else
            f"all {goal['branch_pairs']} posture(s) at the goal pose collide")
    poses, postures, pairs = (sum(stage[key] for stage in stages) for key in ("poses", "start_postures", "pairs"))
    if not postures:
        return "carry_no_loading_posture", f"none of the {poses} loading pose(s) can be held free of collision"
    if not pairs:
        return "carry_no_start_on_goal_solutions", (
            f"{postures} loading posture(s), none on the IK solutions of the {goal['free']} goal posture(s)")
    budget = "the time ran out" if record["stopped"] == "out_of_time" else "every pair had all its rounds"
    searched = f"{pairs} pair(s), {record['searches']} search(es) in {record['max_time']:.0f} s ({budget})"
    if not record["routes_found"]:
        return "carry_no_route", f"no search connected: {searched}"
    refused = {"goals": record["goals_rejected"], "starts": record["starts_rejected"], "post": record["post_failed"]}
    texts = {"goals": "end posture(s) refused by the follow-on check", "post": "path(s) failed after the search",
             "starts": "loading posture(s) refused by the drive in"}
    parts = [f"{len(refused[key])} {texts[key]} ({'; '.join(sorted({str(r['reason'])[:120] for r in refused[key]}))})"
             for key in ("goals", "starts", "post") if refused[key]]
    kinds = [key for key in ("goals", "starts", "post") if refused[key]]
    reason = {"goals": "carry_goals_refused", "starts": "carry_starts_refused",
              "post": "carry_post_failed"}[kinds[0]] if len(kinds) == 1 else "carry_ends_refused"
    return reason, f"{record['routes_found']} path(s) found, none kept: {'; '.join(parts)}; {searched}"
