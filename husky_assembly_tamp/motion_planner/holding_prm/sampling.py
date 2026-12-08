"""Roadmap nodes: configurations that hold the bar exactly.

A random 12-joint vector essentially never holds the bar, so nodes are made
the way the meeting suggested: draw six joint values for ONE arm (the
"driver"), use forward kinematics to find where that puts the bar, then solve
the OTHER arm's inverse kinematics at the flange pose the bar asks for. Every
analytical branch of that second arm gives one candidate node, and each
candidate is kept when the whole robot is collision-free.

Where the driver arm's joints are drawn from matters a lot. Drawing over the
full UR limits (shoulder pan is plus or minus two turns) mostly produces
wound-up arms nobody would use, so draws are centred on "anchors": the home
configuration, the goal's branch pairs and a spread of start configurations.
Four ways of drawing are mixed, and each node remembers which one made it:

    anchor_box    uniform in a box of +-margin around one anchor
    anchor_gauss  a Gaussian around one anchor
    anchor_line   a point on the straight line between two anchors (a start
                  and a goal when both exist), plus a little Gaussian noise
    global_box    uniform in the box spanned by all anchors (off by default:
                  for real problems that box is nearly the whole joint range)
    path_tube     a small Gaussian around a point of a given path (the
                  refinement step's draws; never part of a normal build)

This module also solves the endpoints of a query: every collision-free branch
pair at a given bar pose (:func:`expand_bar_pose`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pybullet as p
from compas_fab.backends import CollisionCheckError, PyBulletPlanner
from compas_fab.robots import RobotCellState
from scaffolding_assembly_core.mirrors.compas_fab import SearchCheck

from husky_assembly_tamp.keyframe.ssik_inprocess import solve
from husky_assembly_tamp.motion_planner.holding_prm.holding import (
    ARMS,
    OTHER_ARM,
    HoldingModel,
    bar_from_arm,
    geometry_to_lists,
    holding_violation,
    invert_transform,
    node_geometry,
    rebranch12,
    tool_target_from_bar,
)
from husky_assembly_tamp.motion_planner.ssik_ik import ARM_SLICE, newton_step, rebranch_toward_seed


# * A node that came out of inverse kinematics must hold the bar to this
# * accuracy, the same tolerance as the production FK gate
# * (core.validate_dual_arm_bar_pose uses 1e-4 m and 1e-4 rad).
HOLDING_CHECK_POS_M = 1e-4
HOLDING_CHECK_ROT_RAD = 1e-4

# The ways of drawing the driver arm's joints.
# ! New modes go at the END: sample_chunk lists the active modes in this order,
# ! and reordering would change which nodes an old seed produces.
SAMPLING_MODES = ("anchor_box", "anchor_gauss", "anchor_line", "global_box", "path_tube")


# -----------------------------------------------------------------------------
# * Collision checking and counting
# -----------------------------------------------------------------------------


def make_collision_fn(scene) -> Callable[[Sequence[float]], bool]:
    """The production full-cell collision check, as ``conf12 -> True if colliding`` (:func:`fast_collision_fn`).

    Args:
        scene: a ``SceneCtx`` from ``benchmark.scene.open_scene``.

    Returns:
        Callable[[Sequence[float]], bool]: the check.
    """
    return fast_collision_fn(scene.planner, scene.template_state, scene.problem.joint_names_12)


def tool_pairs(state: Any, tool_names: Sequence[str], standing_only: bool = False) -> List[Tuple[str, str]]:
    """Each shown gripper against every other shown tool, once: the pairs compas_fab leaves unchecked (the monitor's
    CC.6; another robot counts as a tool).

    Args:
        state (Any): the cell state (who is shown, who rides on an arm).
        tool_names (Sequence[str]): the tools in the world.
        standing_only (bool): only against the tools that do not ride on the robot.

    Returns:
        List[Tuple[str, str]]: tool names, the gripper first.
    """
    shown = [name for name in tool_names if not state.tool_states[name].is_hidden]
    grippers = [name for name in shown if state.tool_states[name].attached_to_group]
    others = [name for name in shown if not (standing_only and state.tool_states[name].attached_to_group)]
    return [(a, b) for i, a in enumerate(grippers) for b in others
            if b != a and (b not in grippers or b in grippers[i:])]


class _PlacedWorld:
    """What the core's ``SearchCheck`` reads from its mirror, taken from a compas_fab planner and a state."""

    def __init__(self, planner: PyBulletPlanner, state: RobotCellState):
        self.client = planner.client
        self.cell = planner.client.robot_cell
        self.state = state
        self.robot_id = "robot"

    def tool_pairs(self) -> List[Tuple[str, str]]:
        """The tool against tool pairs (newer cores' ``SearchCheck`` asks; older ones find the same themselves)."""
        return tool_pairs(self.state, list(self.client.tools_puids))

    def search_check(self, joint_names: Sequence[str], margin: float = 0.0, self_margin: Optional[float] = None,
                     pair_margins: Optional[Mapping[frozenset, float]] = None) -> SearchCheck:
        """A check of this world with margins, as the core mirror's ``search_check``: for a ``margins`` callable of
        :func:`fast_collision_fn` that measures the ends before it answers."""
        return SearchCheck(self, joint_names, margin, self_margin, pair_margins)


# * The margins of a fast check: the core ``SearchCheck``'s keywords (``margin``, ``self_margin``, ``pair_margins``),
# * or a function that gives them once the world is placed, from the world (links are named "robot/<link>", tools
# * and bodies by their names in the cell) and the twelve joint names. None checks contact only.
SearchMargins = Union[Mapping[str, Any], Callable[[Any, Sequence[str]], Mapping[str, Any]]]
MARGIN_KEYS = ("margin", "self_margin", "pair_margins")


def _watch_placement(planner: PyBulletPlanner) -> None:
    """Count the planner's cell loads (``cell_loads``) and make ``placed_for`` forget which fast check placed the
    world, each time compas_fab places it."""
    if hasattr(planner, "placed_for"):
        return
    place, load = planner.set_robot_cell_state, planner.set_robot_cell

    def set_robot_cell_state(state):
        planner.placed_for = None
        return place(state)

    def set_robot_cell(*args, **kwargs):
        planner.cell_loads += 1
        planner.placed_for = None
        return load(*args, **kwargs)

    planner.set_robot_cell_state, planner.set_robot_cell = set_robot_cell_state, set_robot_cell
    planner.placed_for, planner.cell_loads = None, 0


def fast_collision_fn(planner: PyBulletPlanner, state: RobotCellState, joint_names_12: Sequence[str],
                      margins: Optional[SearchMargins] = None) -> Callable[[Sequence[float]], bool]:
    """compas_fab's ``check_collision`` of ``state`` at any twelve arm joints, plus each gripper against every other
    shown tool (:func:`tool_pairs`), ~17x faster (the core's ``SearchCheck``).

    The pairs are found once; a call moves the arms and what they carry, placing the world again first when anything
    else placed it through the planner since.

    - ! Two things standing still that touch are not reported (compas_fab reports them on every call).
    - ! Make a new check after the planner loads a cell again: this one refuses to run.
    - With ``margins`` a pair closer than its margin collides too, though nothing touches (``SearchMargins``).

    Args:
        planner (PyBulletPlanner): the planner, with the cell loaded.
        state (RobotCellState): the state to check (base pose, attachments, hidden flags, allowances); not changed.
        joint_names_12 (Sequence[str]): the twelve arm joints, in the order of the values checked.
        margins (Optional[SearchMargins]): what the pairs keep, metres; None: contact only.

    Returns:
        Callable[[Sequence[float]], bool]: ``conf12 -> True if colliding``.

    Raises:
        ValueError: with ``margins``, when a body rides on a tool (compas_fab's check has no margins), or for a
            key that is not one of the ``SearchCheck``'s.
    """
    names = list(joint_names_12)
    if any(body.attached_to_tool and not body.is_hidden for body in state.rigid_body_states.values()):
        if margins is not None:
            raise ValueError("fast_collision_fn has no margins for a body carried on a tool.")
        # * SearchCheck moves only what hangs on a link: a body carried on a tool keeps compas_fab's check.
        return compas_fab_check(planner, state.copy(), names, {"verbose": False}, standing_only=False)
    _watch_placement(planner)
    planner.set_robot_cell_state(state)
    world, kept = _PlacedWorld(planner, state), {}
    if margins is not None:
        kept = dict(margins(world, names) if callable(margins) else margins)
        if unknown := sorted(set(kept) - set(MARGIN_KEYS)):
            raise ValueError(f"margins: unknown key(s) {unknown}; SearchCheck takes {list(MARGIN_KEYS)}.")
        # * A function may have measured the world at other joints: place it again before the pairs are resolved.
        planner.set_robot_cell_state(state)
    check = SearchCheck(world, names, **kept)
    planner.placed_for, loads = check, planner.cell_loads

    def collides(conf12: Sequence[float]) -> bool:
        if planner.cell_loads != loads:
            raise RuntimeError("The planner loaded a cell since this collision check was made; make a new one.")
        if planner.placed_for is not check:
            planner.set_robot_cell_state(state)
            planner.placed_for = check
        return check(conf12) is not None

    return collides


def room_fn(planner: PyBulletPlanner, state: RobotCellState, joint_names_12: Sequence[str], reach: float,
            left_out: Callable[[str], bool] = lambda name: False,
            ) -> Callable[[Sequence[float]], Tuple[float, Optional[Tuple[str, str]]]]:
    """How close the arms, their tools and what they carry come to anything not on the robot, at any twelve arm joints
    (the core's ``SearchCheck.distances``).

    - The robot's own parts against each other are not measured, nor the standing bodies ``left_out`` names.
    - ! For postures :func:`fast_collision_fn` found free; make a new one after the planner loads a cell again.

    Args:
        planner (PyBulletPlanner): the planner, with the cell loaded.
        state (RobotCellState): the state to measure in; not changed.
        joint_names_12 (Sequence[str]): the twelve arm joints, in the order of the values given.
        reach (float): measured up to this, metres.
        left_out (Callable[[str], bool]): whether a standing body is left out, by its name.

    Returns:
        Callable[[Sequence[float]], Tuple[float, Optional[Tuple[str, str]]]]: ``conf12 -> (room, pair)``: the least
        distance, at most ``reach``, and the pair's two names (None when nothing is within ``reach``).

    Raises:
        ValueError: when a body rides on a tool (``SearchCheck`` would not move it).
    """
    if any(body.attached_to_tool and not body.is_hidden for body in state.rigid_body_states.values()):
        raise ValueError("room_fn cannot measure a body carried on a tool.")
    standing = {name for name, body in state.rigid_body_states.items()
                if not body.attached_to_link and not body.is_hidden and not left_out(name)}
    standing |= {name for name, tool in (state.tool_states or {}).items() if not tool.attached_to_group}
    _watch_placement(planner)
    planner.set_robot_cell_state(state)
    check = SearchCheck(_PlacedWorld(planner, state), list(joint_names_12), margin=float(reach), self_margin=0.0)
    planner.placed_for, loads = check, planner.cell_loads

    def room(conf12: Sequence[float]) -> Tuple[float, Optional[Tuple[str, str]]]:
        if planner.cell_loads != loads:
            raise RuntimeError("The planner loaded a cell since this room check was made; make a new one.")
        if planner.placed_for is not check:
            planner.set_robot_cell_state(state)
            planner.placed_for = check
        near = {pair: distance for pair, distance in check.distances(conf12).items()
                if pair[0] in standing or pair[1] in standing}
        pair = min(near, key=near.get, default=None)
        return (float(reach), None) if pair is None else (min(float(reach), near[pair]), pair)

    return room


def compas_fab_check(planner: PyBulletPlanner, state: RobotCellState, names: List[str], options: Dict[str, Any],
                     standing_only: bool) -> Callable[[Sequence[float]], bool]:
    """compas_fab's ``check_collision`` at any joint values, then the :func:`tool_pairs` it leaves unchecked.

    Args:
        planner (PyBulletPlanner): the planner, with the cell loaded.
        state (RobotCellState): the state to check; its joints are written on every call (no copy per call).
        names (List[str]): the joints, in the order of the values checked.
        options (Dict[str, Any]): compas_fab's check options.
        standing_only (bool): the grippers only against the tools that do not ride on the robot.

    Returns:
        Callable[[Sequence[float]], bool]: ``conf -> True if colliding``.
    """
    client = planner.client
    pairs = tool_pairs(state, list(client.tools_puids), standing_only)

    def collides(conf: Sequence[float]) -> bool:
        for name, value in zip(names, conf):
            state.robot_configuration[name] = float(value)
        try:
            planner.check_collision(state, options=options)
        except CollisionCheckError:
            return True
        # compas_fab left the world at these joints; the body ids are looked up now, as a cell load renews them.
        bodies = client.tools_puids
        return any(p.getClosestPoints(bodies[a], bodies[b], 0.0, physicsClientId=client.client_id) for a, b in pairs)

    return collides


# -----------------------------------------------------------------------------
# * Splitting the collision check: what the robot carries, and the scene
# -----------------------------------------------------------------------------
# A roadmap is precomputed with only the robot, its two tools and the carried
# bar (with its joint halves). None of those checks depends on where the robot
# stands or on what has been built around it, so their verdicts stay valid in
# any scene. What a new scene adds is everything that does NOT ride on the
# robot: built bars and joints, a support robot. The functions below check
# one part or the other on a private copy of the cell state (who is hidden,
# who may touch whom), by compas_fab's rules plus the tool pairs it skips.


def is_carried(body_state) -> bool:
    """Whether a rigid body rides on the robot (attached to a link or a tool)."""
    return bool(body_state.attached_to_link or body_state.attached_to_tool)


def robot_side_state(template_state):
    """A copy of a state with everything that does not ride on the robot hidden.

    Args:
        template_state: the scene's cell state.

    Returns:
        The copy: stationary rigid bodies and stationary tools are hidden, so
        a collision check on it tests only the robot, its tools and what it
        carries.
    """
    state = template_state.copy()
    for body_state in state.rigid_body_states.values():
        if not is_carried(body_state):
            body_state.is_hidden = True
    for tool_state in state.tool_states.values():
        if not tool_state.attached_to_group:
            tool_state.is_hidden = True
    return state


def scene_only_state(template_state, robot_link_names: Sequence[str]):
    """A copy of a state in which the robot, its tools and its load may all touch each other.

    A collision check on it (with the robot's self-check switched off) then
    tests only pairs that involve something stationary: robot links, tools and
    carried bodies against built bars, joints and stationary tools. Allowances
    the export wrote that involve the scene (a carried bar may touch the joint
    half it is about to mate with) are kept as they are.

    Args:
        template_state: the scene's cell state.
        robot_link_names (Sequence[str]): every robot link name.

    Returns:
        The copy.
    """
    state = template_state.copy()
    links = list(robot_link_names)
    carried = [name for name, body in state.rigid_body_states.items() if is_carried(body)]
    arm_tools = [name for name, tool in state.tool_states.items() if tool.attached_to_group]
    for name in carried:
        body_state = state.rigid_body_states[name]
        body_state.touch_links = links
        allowed = set(body_state.touch_bodies or []) | set(carried) | set(arm_tools)
        allowed.discard(name)
        body_state.touch_bodies = sorted(allowed)
    for name in arm_tools:
        state.tool_states[name].touch_links = links
    return state


def make_collision_fns(planner, template_state,
                       joint_names_12: Sequence[str]) -> Dict[str, Callable[[Sequence[float]], bool]]:
    """Three collision checks on one scene: everything, the robot side only, the scene only.

    ``full`` and ``robot_side`` are :func:`fast_collision_fn`; ``scene_only``
    asks compas_fab, which can skip the robot's self-check, and checks the
    grippers against the standing tools. For any configuration, ``full`` is
    true exactly when ``robot_side`` or ``scene_only`` is (a test checks this
    on a real scene).

    Args:
        planner: a compas_fab ``PyBulletPlanner`` with the cell loaded.
        template_state: the scene's cell state (base pose, attachments,
            hidden flags, allowances).
        joint_names_12 (Sequence[str]): the twelve arm joints.

    Returns:
        Dict[str, Callable]: ``full``, ``robot_side`` and ``scene_only``, each
        ``conf12 -> True if colliding``.
    """
    names = list(joint_names_12)
    links = list(planner.client.robot_link_puids.keys())
    return {
        "full": fast_collision_fn(planner, template_state, names),
        "robot_side": fast_collision_fn(planner, robot_side_state(template_state), names),
        # The robot's self-check belongs to the robot side: skip it here.
        "scene_only": compas_fab_check(planner, scene_only_state(template_state, links), names,
                                        {"verbose": False, "_skip_cc1": True}, standing_only=True),
    }


def robot_side_signature(state, bar_rb_name: str) -> Dict[str, Any]:
    """What a roadmap's robot-side verdicts depend on, as plain data.

    Two scenes with the same signature carry the same bodies, attached the
    same way, with the same allowances among themselves, so a roadmap built
    in one is valid in the other. Allowances toward stationary bodies are left
    out (they belong to the scene).

    Args:
        state: a cell state (the roadmap's template, or a live start state).
        bar_rb_name (str): the carried bar's rigid-body name.

    Returns:
        Dict[str, Any]: the bar name, and per carried body its link, its
        attachment frame (rounded) and its allowances; per arm tool its
        allowed links.
    """
    carried = sorted(name for name, body in state.rigid_body_states.items()
                     if is_carried(body) and not body.is_hidden)
    arm_tools = sorted(name for name, tool in state.tool_states.items() if tool.attached_to_group)
    inside = set(carried) | set(arm_tools)
    bodies = {}
    for name in carried:
        body = state.rigid_body_states[name]
        frame = body.attachment_frame
        bodies[name] = {
            "link": body.attached_to_link or f"tool:{body.attached_to_tool}",
            "attachment": [round(float(v), 5) for v in (list(frame.point) + list(frame.quaternion))],
            "touch_links": sorted(body.touch_links or []),
            "touch_bodies": sorted(set(body.touch_bodies or []) & inside),
        }
    tools = {name: sorted(state.tool_states[name].touch_links or []) for name in arm_tools}
    return {"bar": bar_rb_name, "bodies": bodies, "tools": tools}


def without_prefix(signature: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    """The signature with ``prefix`` taken off every body and tool name that carries it.

    A monitor names a process's bodies under a prefix (``process/bars/B20``); the roadmap was built from the
    export, which names them without it.

    Args:
        signature (Dict[str, Any]): a signature from :func:`robot_side_signature`.
        prefix (str): what to take off the front of each name, e.g. ``"process/"``.

    Returns:
        Dict[str, Any]: a new signature with the names shortened.
    """
    def short(name: str) -> str:
        return name[len(prefix):] if name.startswith(prefix) else name
    bodies = {short(name): dict(body, touch_bodies=sorted(short(other) for other in body["touch_bodies"]))
              for name, body in signature["bodies"].items()}
    return {"bar": short(signature["bar"]), "bodies": bodies,
            "tools": {short(name): links for name, links in signature["tools"].items()}}


def with_tool_names_of(expected: Dict[str, Any], found: Dict[str, Any]) -> Dict[str, Any]:
    """``expected`` with its arm tools renamed to ``found``'s, matched by the links each may touch.

    The export names a tool by the robot's and the tool's names (``tools/cindy/AT3L``), the monitor by the robot's
    serial and arm (``tools/a200-0806/left_ur_arm``); the links a tool may touch say which arm it is on.

    Args:
        expected (Dict[str, Any]): the roadmap's signature.
        found (Dict[str, Any]): the live scene's signature.

    Returns:
        Dict[str, Any]: ``expected`` with the tools that match one of ``found``'s renamed to it, or ``expected``.
    """
    renames = {}
    for name, links in expected["tools"].items():
        same = [other for other, other_links in found["tools"].items() if other_links == links]
        if len(same) == 1 and same[0] != name:
            renames[name] = same[0]
    if not renames:
        return expected
    def new(name: str) -> str:
        return renames.get(name, name)
    bodies = {name: dict(body, touch_bodies=sorted(new(other) for other in body["touch_bodies"]))
              for name, body in expected["bodies"].items()}
    return {"bar": expected["bar"], "bodies": bodies,
            "tools": {new(name): links for name, links in expected["tools"].items()}}


def signature_differences(expected: Dict[str, Any], found: Dict[str, Any]) -> List[str]:
    """Plain-word differences between two robot-side signatures (empty when they match).

    Args:
        expected (Dict[str, Any]): the roadmap's signature.
        found (Dict[str, Any]): the live scene's signature.

    Returns:
        List[str]: one line per difference.
    """
    out = []
    if expected.get("bar") != found.get("bar"):
        out.append(f"bar: roadmap {expected.get('bar')}, scene {found.get('bar')}")
    for name in sorted(set(expected["bodies"]) | set(found["bodies"])):
        a, b = expected["bodies"].get(name), found["bodies"].get(name)
        if a is None or b is None:
            out.append(f"carried body {name}: {'missing in the scene' if b is None else 'not in the roadmap'}")
            continue
        if a["link"] != b["link"]:
            out.append(f"{name}: attached to {a['link']} in the roadmap, {b['link']} in the scene")
        if np.max(np.abs(np.asarray(a["attachment"]) - np.asarray(b["attachment"]))) > 1e-4:
            out.append(f"{name}: attachment frame differs")
        for key in ("touch_links", "touch_bodies"):
            if a[key] != b[key]:
                out.append(f"{name}: {key} differ (roadmap {a[key]}, scene {b[key]})")
    for name in sorted(set(expected["tools"]) | set(found["tools"])):
        if expected["tools"].get(name) != found["tools"].get(name):
            out.append(f"tool {name}: allowed links differ")
    return out


def new_counters() -> Dict[str, float]:
    """An empty tally of the work done: calls, outcomes and seconds spent."""
    return {}


def count(counters: Dict[str, float], key: str, amount: float = 1) -> None:
    """Add to one entry of a tally, creating it when missing."""
    counters[key] = counters.get(key, 0) + amount


def add_counters(total: Dict[str, float], part: Dict[str, float]) -> Dict[str, float]:
    """Add one tally into another, in place, and return the total."""
    for key, value in part.items():
        total[key] = total.get(key, 0) + value
    return total


@dataclass
class WorkerTools:
    """What a worker needs to make and check nodes and edges.

    Attributes:
        model (HoldingModel): the holding model.
        collides (Callable): the full-cell collision check.
        scene_collides (Optional[Callable]): the scene-only check (see
            :func:`make_collision_fns`); None in a precompute scene, which
            has nothing stationary in it.
    """

    model: HoldingModel
    collides: Callable[[Sequence[float]], bool]
    scene_collides: Optional[Callable[[Sequence[float]], bool]] = None

    def timed_collides(self, conf12: Sequence[float], counters: Dict[str, float]) -> bool:
        """Run the collision check, counting the call and its time."""
        start = perf_counter()
        hit = self.collides(conf12)
        count(counters, "collision_checks")
        count(counters, "seconds_collision", perf_counter() - start)
        if hit:
            count(counters, "collisions")
        return hit

    def timed_scene_collides(self, conf12: Sequence[float], counters: Dict[str, float]) -> bool:
        """Run the scene-only check, counting the call and its time."""
        if self.scene_collides is None:
            raise RuntimeError("This scene has no scene-only collision check (it is a precompute scene).")
        start = perf_counter()
        hit = self.scene_collides(conf12)
        count(counters, "scene_checks")
        count(counters, "seconds_scene", perf_counter() - start)
        if hit:
            count(counters, "scene_collisions")
        return hit


# -----------------------------------------------------------------------------
# * Inverse kinematics for one arm, on the cached arm base
# -----------------------------------------------------------------------------


def arm_branches(model: HoldingModel, arm: str, world_from_tool: np.ndarray,
                 seed6: Optional[Sequence[float]], allow_rescue: bool,
                 counters: Dict[str, float]) -> List[np.ndarray]:
    """Every analytical inverse-kinematics branch of one arm at a flange pose.

    The same answer as ``ssik_ik.ssik_arm_branches``, but the arm base pose
    comes from the holding model instead of being read from PyBullet on every
    call.

    Args:
        model (HoldingModel): the holding model (arm bases, limits).
        arm (str): "left" or "right".
        world_from_tool (np.ndarray): the 4x4 world pose ``tool0`` must reach.
        seed6 (Optional[Sequence[float]]): when given, every branch is moved by
            whole turns toward it and the list is sorted nearest-first (raw
            largest-joint distance), as the production adapter does.
        allow_rescue (bool): let ssik try its slow numeric rescue when the
            exact solver finds nothing. Off for sampling (fail fast), on for
            the one-off endpoint solves.
        counters (Dict[str, float]): tally to add the call and its time to.

    Returns:
        List[np.ndarray]: the branches (six joint values each); empty when the
        pose is out of reach or every branch breaks a joint limit.
    """
    start = perf_counter()
    target_in_base = invert_transform(model.world_from_base[arm]) @ world_from_tool
    branches = [q for q, _residual in solve(arm, target_in_base, allow_rescue=allow_rescue)]
    if seed6 is not None:
        seed = np.asarray(seed6, dtype=float)
        branches = [rebranch_toward_seed(q, seed, model.limits[arm]) for q in branches]
        branches.sort(key=lambda q: float(np.max(np.abs(q - seed))))
    count(counters, "ik_calls")
    count(counters, "seconds_ik", perf_counter() - start)
    if branches:
        count(counters, "ik_reachable")
        count(counters, "ik_branches", len(branches))
    return branches


def arm_branches_near(model: HoldingModel, arm: str, world_from_tool: np.ndarray, seed6: Sequence[float],
                      counters: Dict[str, float]) -> List[np.ndarray]:
    """:func:`arm_branches` for one step of a path, ~4x faster: Newton from the step before when that is safe.

    Safe as ``ssik_ik.newton_step`` judges it: the list is then that one solution. Else every branch, nearest first,
    without ssik's rescue.

    Args:
        model (HoldingModel): the holding model (arm bases, limits).
        arm (str): "left" or "right".
        world_from_tool (np.ndarray): the 4x4 world pose ``tool0`` must reach, a small step from the seed's.
        seed6 (Sequence[float]): the arm's joints at the step before.
        counters (Dict[str, float]): tally; ``ik_warm`` counts the steps Newton solved.

    Returns:
        List[np.ndarray]: the solutions, nearest the seed first; empty when the pose is out of reach.
    """
    start = perf_counter()
    seed = np.asarray(seed6, dtype=float)
    q = newton_step(arm, invert_transform(model.world_from_base[arm]) @ world_from_tool, seed, model.limits[arm])
    if q is not None:
        for key in ("ik_calls", "ik_warm", "ik_reachable", "ik_branches"):
            count(counters, key)
        count(counters, "seconds_ik", perf_counter() - start)
        return [q]
    count(counters, "seconds_ik", perf_counter() - start)
    return arm_branches(model, arm, world_from_tool, seed, allow_rescue=False, counters=counters)


def check_holding(model: HoldingModel, conf12: np.ndarray, where: str) -> None:
    """Stop loudly if a configuration that should hold the bar does not.

    Every node is built so it holds the bar exactly; a node that does not
    means the arm bases, the grasps or the solver disagree with each other,
    and every number the roadmap reports afterwards would be wrong.

    Args:
        model (HoldingModel): the holding model.
        conf12 (np.ndarray): the configuration.
        where (str): what produced it, for the error message.

    Raises:
        RuntimeError: when the violation is above the FK-gate tolerance.
    """
    viol_pos, viol_rot = holding_violation(model, conf12)
    if viol_pos > HOLDING_CHECK_POS_M or viol_rot > HOLDING_CHECK_ROT_RAD:
        raise RuntimeError(
            f"A configuration made by {where} does not hold the bar: position error "
            f"{viol_pos * 1000:.3f} mm, rotation error {np.degrees(viol_rot):.4f} deg "
            f"(allowed {HOLDING_CHECK_POS_M * 1000} mm / {HOLDING_CHECK_ROT_RAD} rad). "
            "The arm base poses, the grasps or the ssik artifacts disagree; check "
            "that the scene, the library and the solver come from the same export."
        )


# -----------------------------------------------------------------------------
# * The node sampler
# -----------------------------------------------------------------------------


@dataclass
class SamplerConfig:
    """How the driver arm's joints are drawn.

    Attributes:
        anchors (np.ndarray): (A, 12) configurations draws are centred on.
        anchor_roles (List[str]): "home", "goal" or "start" for each anchor.
        mode_mix (Dict[str, float]): weight of each sampling mode.
        box_margin_rad (float): half-width of the ``anchor_box`` box, per joint.
        gauss_sigma_rad (float): spread of the ``anchor_gauss`` draw, per joint.
        line_sigma_rad (float): noise added to an ``anchor_line`` point.
        max_branches (int): keep at most this many of the other arm's
            branches per draw, nearest the anchor first (0 = all of them).
        tube_points (Optional[np.ndarray]): (P, 12) points of the path the
            ``path_tube`` mode draws around; None when that mode is not used.
        tube_weights (Optional[np.ndarray]): how often each tube point is
            picked (any positive numbers; normalised when drawing).
        tube_sigma_rad (float): spread of the ``path_tube`` draw, per joint.
    """

    anchors: np.ndarray
    anchor_roles: List[str]
    mode_mix: Dict[str, float]
    box_margin_rad: float
    gauss_sigma_rad: float
    line_sigma_rad: float
    max_branches: int = 0
    tube_points: Optional[np.ndarray] = None
    tube_weights: Optional[np.ndarray] = None
    tube_sigma_rad: float = 0.0
    _global_box: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Return the settings as plain lists, for the worker processes and for disk."""
        data = {
            "anchors": np.asarray(self.anchors).tolist(),
            "anchor_roles": list(self.anchor_roles),
            "mode_mix": dict(self.mode_mix),
            "box_margin_rad": float(self.box_margin_rad),
            "gauss_sigma_rad": float(self.gauss_sigma_rad),
            "line_sigma_rad": float(self.line_sigma_rad),
            "max_branches": int(self.max_branches),
        }
        if self.tube_points is not None:
            data["tube_points"] = np.asarray(self.tube_points).tolist()
            data["tube_weights"] = np.asarray(self.tube_weights).tolist()
            data["tube_sigma_rad"] = float(self.tube_sigma_rad)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SamplerConfig":
        """Rebuild settings saved with :meth:`to_dict`."""
        has_tube = data.get("tube_points") is not None
        return cls(
            anchors=np.asarray(data["anchors"], dtype=float),
            anchor_roles=list(data["anchor_roles"]),
            mode_mix=dict(data["mode_mix"]),
            box_margin_rad=float(data["box_margin_rad"]),
            gauss_sigma_rad=float(data["gauss_sigma_rad"]),
            line_sigma_rad=float(data["line_sigma_rad"]),
            max_branches=int(data.get("max_branches", 0)),
            tube_points=np.asarray(data["tube_points"], dtype=float) if has_tube else None,
            tube_weights=np.asarray(data["tube_weights"], dtype=float) if has_tube else None,
            tube_sigma_rad=float(data.get("tube_sigma_rad", 0.0)),
        )

    def global_box(self, model: HoldingModel) -> Tuple[np.ndarray, np.ndarray]:
        """The box spanned by all anchors plus the margin, clipped to the limits."""
        if self._global_box is None:
            limits = np.vstack([model.limits["left"], model.limits["right"]])
            low = np.maximum(self.anchors.min(axis=0) - self.box_margin_rad, limits[:, 0])
            high = np.minimum(self.anchors.max(axis=0) + self.box_margin_rad, limits[:, 1])
            self._global_box = (low, high)
        return self._global_box


def draw_driver(rng: np.random.Generator, config: SamplerConfig, model: HoldingModel,
                mode: str, driver: str) -> Tuple[np.ndarray, np.ndarray, int]:
    """Draw the driver arm's six joints, and the configuration to seed the other arm from.

    Args:
        rng (np.random.Generator): the random source.
        config (SamplerConfig): the sampling settings.
        model (HoldingModel): supplies the joint limits.
        mode (str): one of ``SAMPLING_MODES``.
        driver (str): the arm whose joints are drawn.

    Returns:
        Tuple[np.ndarray, np.ndarray, int]: the six driver joints, a full
        12-joint "centre" whose other-arm half seeds the inverse kinematics
        (so the other arm's branches land on the same 2*pi turn as the
        anchors), and the index of the anchor the draw was centred on.
    """
    part = ARM_SLICE[driver]
    low, high = model.limits[driver][:, 0], model.limits[driver][:, 1]

    # * The tube draw is handled first and on its own, so the anchor modes below
    # * consume the random source exactly as before (old seeds give old nodes).
    if mode == "path_tube":
        if config.tube_points is None or len(config.tube_points) == 0:
            raise ValueError("The path_tube mode needs tube_points (the path to draw around).")
        weights = np.asarray(config.tube_weights, dtype=float)
        point = int(rng.choice(len(config.tube_points), p=weights / weights.sum()))
        centre = np.asarray(config.tube_points[point], dtype=float).copy()
        q = centre[part] + rng.normal(0.0, config.tube_sigma_rad, 6)
        # -1: this draw was centred on a path point, not on an anchor.
        return np.clip(q, low, high), centre, -1

    anchor_index = int(rng.integers(len(config.anchors)))
    centre = config.anchors[anchor_index].copy()

    if mode == "anchor_box":
        q = rng.uniform(centre[part] - config.box_margin_rad, centre[part] + config.box_margin_rad)
    elif mode == "anchor_gauss":
        q = centre[part] + rng.normal(0.0, config.gauss_sigma_rad, 6)
    elif mode == "anchor_line":
        # Pair the anchor with one of a different role when there is one, so
        # most lines run between a start and a goal: the straight joint-space
        # line between two endpoints is the most natural guess for a path.
        roles = config.anchor_roles
        others = [i for i, role in enumerate(roles) if role != roles[anchor_index]]
        partner = int(rng.choice(others)) if others else int(rng.integers(len(config.anchors)))
        fraction = rng.uniform(0.0, 1.0)
        centre = centre + fraction * (config.anchors[partner] - centre)
        q = centre[part] + rng.normal(0.0, config.line_sigma_rad, 6)
    elif mode == "global_box":
        box_low, box_high = config.global_box(model)
        q = rng.uniform(box_low[part], box_high[part])
        centre[part] = q
    else:
        raise ValueError(f"Unknown sampling mode {mode!r}; expected one of {SAMPLING_MODES}.")
    return np.clip(q, low, high), centre, anchor_index


def lift_draw(tools: WorkerTools, config: SamplerConfig, driver: str, q_driver: np.ndarray,
              centre: np.ndarray, counters: Dict[str, float]) -> List[np.ndarray]:
    """Turn one driver-arm draw into the collision-free nodes it yields.

    Args:
        tools (WorkerTools): model and collision check.
        config (SamplerConfig): the sampling settings.
        driver (str): the arm whose joints were drawn.
        q_driver (np.ndarray): its six joints.
        centre (np.ndarray): the 12-joint centre of the draw; its other-arm
            half is the seed the other arm's branches are turned toward.
        counters (Dict[str, float]): tally.

    Returns:
        List[np.ndarray]: 12-joint configurations, each holding the bar
        exactly and collision-free.
    """
    model = tools.model
    other = OTHER_ARM[driver]
    # * Where the driver arm puts the bar, and where that asks the other flange to be.
    world_from_bar = bar_from_arm(model, driver, q_driver)
    target = tool_target_from_bar(model, other, world_from_bar)
    branches = arm_branches(model, other, target, centre[ARM_SLICE[other]],
                            allow_rescue=False, counters=counters)
    if config.max_branches > 0:
        branches = branches[: config.max_branches]

    kept = []
    for q_other in branches:
        conf12 = np.empty(12)
        conf12[ARM_SLICE[driver]] = q_driver
        conf12[ARM_SLICE[other]] = q_other
        check_holding(model, conf12, "the node sampler")
        count(counters, "candidates")
        if not tools.timed_collides(conf12, counters):
            kept.append(conf12)
    return kept


def sample_chunk(tools: WorkerTools, config: SamplerConfig, seed: int, chunk_index: int,
                 n_draws: int) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Make the nodes of one chunk of draws.

    A chunk's random source is seeded from ``(seed, chunk_index)`` alone, so
    the same chunk gives the same nodes whichever worker runs it and in
    whatever order the chunks finish.

    Args:
        tools (WorkerTools): model and collision check.
        config (SamplerConfig): the sampling settings.
        seed (int): the build's random seed.
        chunk_index (int): which chunk this is.
        n_draws (int): how many driver draws to make.

    Returns:
        Tuple[List[Dict[str, Any]], Dict[str, float]]: the kept nodes (each
        with ``conf``, ``mode``, ``driver``, ``anchor``, ``draw`` and the
        geometry of :func:`holding.node_geometry`) and the tally.
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(chunk_index)]))
    modes = [m for m in SAMPLING_MODES if config.mode_mix.get(m, 0.0) > 0.0]
    weights = np.array([config.mode_mix[m] for m in modes], dtype=float)
    weights /= weights.sum()
    counters = new_counters()
    nodes = []
    for draw in range(n_draws):
        # The driver alternates, so both arms drive equally often.
        driver = ARMS[(chunk_index * n_draws + draw) % 2]
        mode = modes[int(rng.choice(len(modes), p=weights))]
        q_driver, centre, anchor_index = draw_driver(rng, config, tools.model, mode, driver)
        count(counters, "draws")
        count(counters, f"draws_{mode}")
        for conf12 in lift_draw(tools, config, driver, q_driver, centre, counters):
            count(counters, "kept")
            count(counters, f"kept_{mode}")
            count(counters, f"kept_driver_{driver}")
            nodes.append({
                "conf": conf12.tolist(), "mode": mode, "driver": driver,
                "anchor": anchor_index, "draw": chunk_index * n_draws + draw,
                **geometry_to_lists(node_geometry(tools.model, conf12)),
            })
    return nodes, counters



# -----------------------------------------------------------------------------
# * Endpoints: every collision-free branch pair at one bar pose
# -----------------------------------------------------------------------------


def expand_bar_pose(tools: WorkerTools, world_from_bar: np.ndarray,
                    turn_references: Sequence[Tuple[str, Sequence[float]]],
                    counters: Dict[str, float], allow_rescue: bool = True,
                    wanted: Optional[Callable[[np.ndarray], bool]] = None) -> List[Dict[str, Any]]:
    """All collision-free ways of holding the bar at one pose.

    Both arms are solved for every analytical branch at their grasp, and every
    left-right combination is tried (up to 8 x 8 = 64). This is the pilot's
    own version of ``core.solve_endpoint_dual_arm_ik(exhaustive=True)``.

    Each branch pair is one physical pose of the robot, but each joint with a
    range wider than a turn can reach that pose in two ways, a full turn apart.
    The roadmap measures raw joint differences, so which way matters. For
    every name and reference in ``turn_references`` the pair is moved onto
    the turn nearest that reference; different results become different
    nodes, and each node lists the references that produced it (for example
    ``["given", "home"]`` when both agree). The collision check is done once
    per pair, since the twins are the same physical pose.

    Args:
        tools (WorkerTools): model and collision check.
        world_from_bar (np.ndarray): the bar's 4x4 world pose.
        turn_references (Sequence[Tuple[str, Sequence[float]]]): named
            12-joint references, e.g. ``[("given", library_conf), ("home", home)]``.
        counters (Dict[str, float]): tally.
        allow_rescue (bool): let ssik try its slow numeric rescue for an arm the exact solver finds nothing for;
            off for a pose that is one of many tried, where out of reach is a fine answer.
        wanted (Optional[Callable[[np.ndarray], bool]]): asked about a branch pair's twelve joints before its
            collision check; False leaves the pair out unchecked.

    Returns:
        List[Dict[str, Any]]: one entry per distinct configuration, with
        ``conf``, ``pair`` (index of the branch pair), ``turns`` (reference
        names) and ``dist_given`` (largest joint difference to the first
        reference, 0 for the reference itself).
    """
    model = tools.model
    branches = {
        arm: arm_branches(model, arm, tool_target_from_bar(model, arm, world_from_bar),
                          seed6=None, allow_rescue=allow_rescue, counters=counters)
        for arm in ARMS
    }
    first_reference = np.asarray(turn_references[0][1], dtype=float)
    results = []
    for pair_index, (q_left, q_right) in enumerate(product(branches["left"], branches["right"])):
        raw = np.concatenate([q_left, q_right])
        count(counters, "endpoint_pairs")
        if wanted is not None and not wanted(raw):
            continue
        check_holding(model, raw, "the endpoint solver")
        if tools.timed_collides(raw, counters):
            continue
        count(counters, "endpoint_pairs_free")
        # * One node per distinct turn; remember every reference that led to it.
        versions: List[Tuple[np.ndarray, List[str]]] = []
        for name, reference in turn_references:
            shifted = rebranch12(raw, reference, model.limits)
            for conf, names in versions:
                if np.max(np.abs(conf - shifted)) < 1e-9:
                    names.append(name)
                    break
            else:
                versions.append((shifted, [name]))
        for conf, names in versions:
            results.append({
                "conf": conf.tolist(), "pair": pair_index, "turns": names,
                "dist_given": float(np.max(np.abs(conf - first_reference))),
            })
    return results
