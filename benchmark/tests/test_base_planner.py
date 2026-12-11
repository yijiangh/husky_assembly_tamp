"""The base planner copied from the monitor (``husky_assembly_tamp.base_planner``) and the drive-in check built on it.

The robot is a box with a bar on a turning link, from a URDF written to a temporary folder: no process folder, no
ROS. No case depends on how fast the machine is: it ends before any search, or accepts both ways a search can end.
The tests need the shared core library and are skipped without it. Run from the repository root::

    python -m pytest benchmark/tests/test_base_planner.py -q -p no:cacheprovider
"""
from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import pybullet_planning as pp
import pytest

# * Importing the benchmark package first puts the sibling checkout of the core on the path.
from husky_assembly_tamp.benchmark.process_export import refresh_world_poses

pytest.importorskip("scaffolding_assembly_core", reason="needs scaffolding_assembly_core")

from scaffolding_assembly_core.geometry import Pose, box_geometry  # noqa: E402
from scaffolding_assembly_core.robot import RobotObject, robot_model  # noqa: E402
from scaffolding_assembly_core.scene import Attachment, Body, Scene  # noqa: E402

import husky_assembly_tamp.base_planner as base_planner  # noqa: E402
from husky_assembly_tamp.base_planner import follow, lattice  # noqa: E402
from husky_assembly_tamp.base_planner.lattice import NARROW_MARGIN, plan_drive  # noqa: E402
from husky_assembly_tamp.base_planner.path import densify  # noqa: E402
from husky_assembly_tamp.base_planner.world import PlanningWorld  # noqa: E402
from husky_assembly_tamp.benchmark import drive_in  # noqa: E402
from husky_assembly_tamp.benchmark.drive_in import DriveIn  # noqa: E402

ROBOT = "robots/box"
#: A chassis 0.9 m long and 0.6 m wide, and a link 1 m up that turns about the vertical: the "arm" the bar rides on.
URDF = """<?xml version="1.0"?>
<robot name="box">
  <link name="base_link">
    <collision><origin xyz="0 0 0.3"/><geometry><box size="0.9 0.6 0.4"/></geometry></collision>
  </link>
  <link name="arm_link"/>
  <joint name="arm_joint" type="revolute">
    <parent link="base_link"/><child link="arm_link"/>
    <origin xyz="0 0 1.0"/><axis xyz="0 0 1"/>
    <limit lower="-3.2" upper="3.2" effort="1" velocity="1"/>
  </joint>
</robot>
"""
JOINTS = ["arm_joint"]
#: The bar across the robot (it reaches 1.2 m to either side), and turned along it.
ACROSS, ALONG = [0.0], [math.pi / 2.0]
#: The drive: 1.6 m west, facing west all the way.
START, GOAL = (0.0, 0.0, math.pi), (-1.6, 0.0, math.pi)
#: A post beside the drive: clear of the chassis, but in the way of the bar held across.
POST = Body("test/post", box_geometry((0.1, 0.1, 2.0)), Pose((-1.0, 1.1, 1.0)), label="post")
#: A post the bar held across is inside of at the start.
POST_IN_BAR = Body("test/post", box_geometry((0.1, 0.1, 2.0)), Pose((0.0, 1.0, 1.0)), label="post")
#: Time limit of a search that should find its way, seconds: far more than the second or two it takes.
LIMIT = 20.0
#: A follower model for the faked simulation (`_follower_off_by`): only its xICR is read.
FOLLOWER = {"xICR": -0.0171}
#: The bar turned 36 degrees off the line of the drive: its ends reach 0.7 m to either side, 0.35 m short of POST.
SLANTED = [math.pi / 2.0 - 0.623]


@pytest.fixture(scope="module", autouse=True)
def other_world():
    """Another PyBullet world with one box, opened before the planner's: what a carry planner would live in."""
    client = p.connect(p.DIRECT)
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1], physicsClientId=client)
    box = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, basePosition=(1.0, 2.0, 3.0),
                            physicsClientId=client)
    yield SimpleNamespace(client=client, box=box, pp_client=pp.get_client())
    p.disconnect(physicsClientId=client)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """The box robot's model, its URDF written once."""
    urdf = tmp_path_factory.mktemp("box_robot") / "box.urdf"
    urdf.write_text(URDF)
    return robot_model("box", urdf, None)


@pytest.fixture(scope="module")
def world():
    """One planning world for the module; each test syncs the scene it needs."""
    world = PlanningWorld()
    yield world
    world.close()


def _scene(model, bodies=(), arm=ACROSS, bar: bool = False, base: Pose = Pose()) -> Scene:
    """The box robot at `base` with its arm at `arm`, the standing `bodies`, and with `bar` a 2.4 m bar on the arm."""
    scene = Scene(bodies={body.id: body.copy() for body in bodies},
                  robots={ROBOT: RobotObject(ROBOT, model, base, dict(zip(JOINTS, arm)))})
    if bar:
        scene.bodies["test/bar"] = Body("test/bar", box_geometry((0.1, 2.4, 0.1)),
                                        Attachment(ROBOT, "arm_link", Pose()), label="bar")
    refresh_world_poses(scene)
    return scene


def _drive_in(monkeypatch, model, bodies, **options) -> DriveIn:
    """A `DriveIn` from START to GOAL whose carry scene is the box robot at GOAL holding the bar, among `bodies`."""
    at_goal = Pose((GOAL[0], GOAL[1], 0.0), (0.0, 0.0, 1.0, 0.0))
    scene = _scene(model, bodies, bar=True, base=at_goal)
    monkeypatch.setattr(drive_in, "carry_scene",
                        lambda process, bar_id, base=None: (scene, SimpleNamespace(robot=ROBOT), None))
    return DriveIn(None, "B1", JOINTS, START, **options)


def _follower_off_by(monkeypatch, sideways: float, models: list | None = None) -> list:
    """Fake the follower's simulation: with an xICR below the model's the base drives the waypoints `sideways` metres
    to the north, with the others the waypoints themselves. Returns the list that gets the waypoints of each
    simulation; `models` gets the follower model and yICR of each."""
    calls = []

    def simulated(poses, model, spread, y_icr=None):
        calls.append(poses)
        if models is not None:
            models.append((model, y_icr))
        low, high = follow.xicr_range(model["xICR"], spread)
        return [(x_icr, np.array(poses) + (0.0, sideways if x_icr < model["xICR"] else 0.0, 0.0), "")
                for x_icr in sorted({low, model["xICR"], high})]

    monkeypatch.setattr(lattice, "simulated", simulated)
    return calls


def _assert_drives_clear(world: PlanningWorld, path: np.ndarray) -> None:
    """The path runs from START to GOAL in small steps, keeps the narrow margin, and touches nothing in between."""
    assert path.ndim == 2 and path.shape[1] == 3
    np.testing.assert_allclose(path[0], START, atol=1e-9)
    np.testing.assert_allclose(path[-1][:2], GOAL[:2], atol=1e-9)
    assert math.cos(path[-1][2] - GOAL[2]) == pytest.approx(1.0)
    # * 5 cm steps of the turning centre: base_footprint, a little off it, moves slightly more on a curve.
    assert np.hypot(*np.diff(path[:, :2], axis=0).T).max() < 0.06
    for pose in path:
        assert world.hit_by(ROBOT, tuple(pose), NARROW_MARGIN - 0.005) is None, pose
    for pose in densify(path, 0.01, 0.01):
        assert world.hit_by(ROBOT, pose, 0.0) is None, pose


# -----------------------------------------------------------------------------
# * The search (plan_drive)
# -----------------------------------------------------------------------------


def test_free_line_is_direct(world, model):
    """Nothing in the way: the straight move, no search, as waypoints from the start to the goal."""
    world.sync(_scene(model))
    result = plan_drive(world, ROBOT, START, GOAL)
    assert result.path is not None and result.direct, result.reason
    _assert_drives_clear(world, result.path)


def test_post_beside_the_line_is_in_the_way_only_of_a_bar_held_across(world, model):
    """The chassis passes the post, and so does a bar held along it; a bar held across needs a detour, or is refused."""
    for scene in (_scene(model, [POST]), _scene(model, [POST], arm=ALONG, bar=True)):
        world.sync(scene)
        assert plan_drive(world, ROBOT, START, GOAL).direct
    world.sync(_scene(model, [POST], bar=True))
    result = plan_drive(world, ROBOT, START, GOAL, time_limit=LIMIT)
    assert not result.direct
    if result.path is None:  # * only on a machine too busy to search: no proof, and it says so
        assert "no path found in" in result.reason
    else:
        _assert_drives_clear(world, result.path)
        assert np.hypot(*np.diff(result.path[:, :2], axis=0).T).sum() > 1.6 + 0.1, "longer than the straight line"


def test_start_inside_a_post_is_refused_at_once(world, model):
    """The bar is inside a post where the drive starts: refused before any search, and the reason names the post."""
    world.sync(_scene(model, [POST_IN_BAR], bar=True))
    result = plan_drive(world, ROBOT, START, GOAL)
    assert result.path is None and result.reason == "start is in collision with post"


# -----------------------------------------------------------------------------
# * The path as followed
# -----------------------------------------------------------------------------


def test_a_path_the_follower_drives_into_a_post_with_the_low_xicr_is_refused_in_the_monitors_words(
        monkeypatch, world, model):
    """The planned line passes the post; the follower, 0.8 m off it with the low xICR, does not. Spread 0 checks the
    model's xICR alone, and no follower model keeps the answer as planned."""
    _follower_off_by(monkeypatch, 0.8)
    world.sync(_scene(model, [POST]))
    result = plan_drive(world, ROBOT, START, GOAL, time_limit=LIMIT, follower=FOLLOWER)
    assert result.path is None and result.traces is None
    assert "the path as followed hits post with xICR -0.067 m at (" in result.reason
    refused = result.follow["refused"][0]
    assert (refused["x_icr"], refused["what"]) == (pytest.approx(-0.0671), "hits post")
    assert refused["at"][1] == pytest.approx(0.8)
    assert result.follow["x_icrs"] == pytest.approx([-0.0671, -0.0171, 0.0329])
    alone = plan_drive(world, ROBOT, START, GOAL, follower=FOLLOWER, x_icr_spread=0.0)
    assert alone.direct and [x_icr for x_icr, _trace in alone.traces] == pytest.approx([-0.0171])
    planned = plan_drive(world, ROBOT, START, GOAL)
    assert planned.direct and planned.traces is None and planned.follow["x_icrs"] == []


def test_the_follower_simulated_drives_a_free_turn_at_three_xicrs_and_gives_up_far_off_its_model(world, model):
    """crl_husky's follower ends at the goal with the true xICR at its model's and 5 cm either side; 30 cm off, it
    circles, and the path is refused in the monitor's words."""
    pytest.importorskip("crl_husky.follow_sim", reason="needs crl_husky")
    cindy, why = follow.robot_model("robots/cindy")
    assert cindy is not None, why
    goal = (-1.2, -1.6, -math.pi / 2.0)
    world.sync(_scene(model))
    result = plan_drive(world, ROBOT, START, goal, follower=cindy)
    assert result.path is not None, result.reason
    assert [x_icr for x_icr, _trace in result.traces] == pytest.approx([cindy["xICR"] - 0.05, cindy["xICR"],
                                                                        cindy["xICR"] + 0.05])
    for _x_icr, trace in result.traces:
        np.testing.assert_allclose(trace[-1][:2], goal[:2], atol=0.02)
    assert result.follow["simulate_s"] > 0.0 and result.follow["refused"] == []
    refused = plan_drive(world, ROBOT, START, goal, time_limit=LIMIT, follower=cindy, x_icr_spread=0.3)
    assert refused.path is None and "the path as followed does not finish (" in refused.reason
    assert f"with xICR {cindy['xICR'] - 0.3:+.3f} m at (" in refused.reason


def test_the_follower_is_simulated_with_the_bases_yicr_when_one_is_given():
    """crl_husky's base, turning on the spot with a yICR, moves off where it turns without one."""
    pytest.importorskip("crl_husky.follow_sim", reason="needs crl_husky")
    cindy, why = follow.robot_model("robots/cindy")
    assert cindy is not None, why
    turn = [START, (START[0], START[1], START[2] + math.pi / 2.0)]
    (_x_icr, plain, _why), = follow.simulated(turn, cindy, 0.0)
    (_x_icr, offset, _why), = follow.simulated(turn, cindy, 0.0, 0.05)
    rows = min(len(plain), len(offset))
    assert np.abs(plain[:rows, :2] - offset[:rows, :2]).max() > 0.005


def test_with_a_follower_model_the_search_checks_its_moves_as_driven_at_both_ends_of_the_xicr_range(
        monkeypatch, world, model):
    """As the monitor: a move that turns is checked where the follower drives it with the true xICR at either end
    of the range; without a follower model no move is."""
    pytest.importorskip("crl_husky.pure_pursuit", reason="needs crl_husky")
    asked = set()
    driven = lattice.driven
    monkeypatch.setattr(lattice, "driven", lambda poses, x_icr, *rest: asked.add(round(x_icr, 4)) or driven(
        poses, x_icr, *rest))
    _follower_off_by(monkeypatch, 0.0)
    world.sync(_scene(model, [POST], bar=True))
    found = plan_drive(world, ROBOT, START, GOAL, time_limit=LIMIT, follower=FOLLOWER, x_icr_spread=0.03)
    assert found.path is not None, found.reason
    assert asked == {-0.0471, 0.0129}
    asked.clear()
    assert plan_drive(world, ROBOT, START, GOAL, time_limit=LIMIT).path is not None and asked == set()


def test_a_path_refused_as_followed_is_searched_again_with_a_longer_drive_in_then_without_that_drive_in(monkeypatch):
    """As the monitor: a direction whose path the follower drives into something is searched again with a 1 m drive
    in, then without the drive in that path took."""
    from husky_assembly_tamp.base_planner.support import PlanResult

    calls = []

    def plan_one(world, own, start, goal, abort, settings, debug, deadline, backwards, follow, skip=(),
                 followed_in=None):
        calls.append((backwards, settings.lead, tuple(skip)))
        if followed_in is not None:
            followed_in.append("forwards")
        return PlanResult(np.zeros((2, 3)) if skip else None, "the path as followed hits post", 0.0)

    monkeypatch.setattr(lattice, "_plan_one", plan_one)
    world = SimpleNamespace(hit_by=lambda own, pose, margin: None, clearance=lambda own, poses: [1.0])
    result = lattice.plan(world, ROBOT, START, GOAL, lattice.threading.Event(), lattice.Settings(lead=0.5))
    assert result.path is not None
    assert calls == [(False, 0.5, ()), (False, lattice.LONG_LEAD, ()), (False, 0.5, ("forwards",))]


def test_plan_drive_tries_a_target_with_little_room_again_moved_to_where_there_is_more(monkeypatch, world, model):
    """As the monitor: with no path to the target as given, 3 cm from a post, the search runs again to a target up
    to 4 cm away with more room, and the result says how it moved."""
    from husky_assembly_tamp.base_planner.support import PlanResult

    # The chassis reaches 0.45 m ahead of the target: the post's near face is 3 cm beyond it.
    post = Body("test/post", box_geometry((0.1, 0.1, 2.0)), Pose((GOAL[0] - 0.53, 0.0, 1.0)), label="post")
    world.sync(_scene(model, [post]))
    goals = []

    def plan(world, own, start, goal, abort, settings):
        goals.append(tuple(goal))
        return PlanResult(None if len(goals) == 1 else np.array([start, goal]), "no way", 0.0,
                          follow={"x_icrs": [], "simulate_s": 0.0, "check_s": 0.0, "refused": []})

    monkeypatch.setattr(lattice, "plan", plan)
    result = plan_drive(world, ROBOT, START, GOAL)
    assert goals[0] == GOAL and goals[1][0] == pytest.approx(GOAL[0] + 0.04)
    assert result.path is not None and result.moved.startswith("target moved 4 cm, +0° for room (")
    # * A target with the margin's room is planned to as given only.
    world.sync(_scene(model))
    goals.clear()
    assert plan_drive(world, ROBOT, START, GOAL).moved == "" and goals == [GOAL]


# -----------------------------------------------------------------------------
# * The drive-in check (DriveIn)
# -----------------------------------------------------------------------------


def test_drive_in_checks_a_reused_path_as_followed_without_simulating_it_again(monkeypatch, model):
    """A path's traces are kept: another posture is checked along them, and one that hits only there is refused."""
    calls = _follower_off_by(monkeypatch, 0.3)
    drive = _drive_in(monkeypatch, model, [POST], follower=FOLLOWER, time_limit=LIMIT)
    try:
        assert drive.followed and drive(ALONG) == "" and len(calls) == 1
        assert drive([ALONG[0] + 0.01]) == "" and (drive.reused, len(calls)) == (1, 1)
        # * The slanted bar passes the post on the planned line, 0.35 m clear, but not 0.3 m off it.
        answer = drive(SLANTED)
        assert "the path as followed hits post with xICR -0.067 m at (" in answer
        summary = drive.summary(ALONG)
        assert (summary["followed"], summary["not_followed"], summary["x_icr_spread"]) == (True, "", 0.05)
        assert summary["follow"]["x_icrs"] == pytest.approx([-0.0671, -0.0171, 0.0329])
        assert summary["follow"]["reuses_refused"] == 1 and summary["follow"]["paths_refused"] >= 1
        assert summary["follow"]["trace_check_s"] > 0.0
        (refused,) = summary["refused"]
        assert refused["as_followed"][0]["what"] == "hits post" and refused["as_followed"][0]["x_icr"] < -0.06
    finally:
        drive.close()


def test_drive_in_with_an_xicr_spread_of_0_checks_the_xicr_given_alone_as_followed(monkeypatch, model):
    """As the monitor: the follower is still simulated, with the true xICR at the one given; the slanted bar, which
    the follower drives clear of the post there, drives in."""
    simulated = []
    _follower_off_by(monkeypatch, 0.3, simulated)
    drive = _drive_in(monkeypatch, model, [POST], follower=FOLLOWER, x_icr=-0.03, x_icr_spread=0.0)
    try:
        assert drive(SLANTED) == "" and drive.followed and drive.not_followed == ""
        assert [follower["xICR"] for follower, _y_icr in simulated] == [-0.03]
        assert drive.summary()["follow"]["x_icrs"] == pytest.approx([-0.03])
    finally:
        drive.close()


def test_drive_in_plans_with_the_monitors_settings_given_and_a_wiggles_values_in_the_follower_model(monkeypatch, model):
    """As the monitor: a wiggle's xICR and steering efficiency replace the follower model's, its yICR is the base's in
    the simulation, and the lead, margins and spread reach the search."""
    asked, simulated = {}, []
    plan_drive = drive_in.plan_drive
    monkeypatch.setattr(drive_in, "plan_drive", lambda *args, **more: asked.update(more) or plan_drive(*args, **more))
    _follower_off_by(monkeypatch, 0.0, simulated)
    drive = _drive_in(monkeypatch, model, [], follower=FOLLOWER, x_icr=-0.03, x_icr_spread=0.02, lead=0.3,
                      margin=0.08, narrow_margin=0.04, y_icr=0.015, steering_efficiency=1.65)
    try:
        assert drive(ALONG) == ""
        wiggled = {"xICR": -0.03, "steering_efficiency": 1.65}
        assert asked["follower"] == wiggled and FOLLOWER == {"xICR": -0.0171}
        assert simulated and all(entry == (wiggled, 0.015) for entry in simulated)
        assert (asked["x_icr_spread"], asked["lead"], asked["narrow_margin"]) == (0.02, 0.3, 0.04)
        summary = drive.summary(ALONG)
        assert (summary["x_icr"], summary["y_icr"], summary["steering_efficiency"]) == (-0.03, 0.015, 1.65)
        assert summary["lead"] == 0.3
        assert (summary["margin"], summary["narrow_margin"]) == (0.08, 0.04)
        assert summary["follow"]["x_icrs"] == pytest.approx([-0.05, -0.03, -0.01]) and summary["moved"] == ""
    finally:
        drive.close()


def test_drive_in_without_crl_husky_plans_as_before_and_says_it_is_not_checked_as_followed(monkeypatch, model):
    """crl_husky cannot be imported: a loud line, `followed` False in the summary, and the answers as planned, about
    the xICR given."""
    for name in ("crl_husky", "crl_husky.base_model", "crl_husky.config_resolver", "crl_husky.follow_sim"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(lattice, "simulated", lambda *args: pytest.fail("simulated without crl_husky"))
    searched = []
    plan = lattice.plan
    monkeypatch.setattr(lattice, "plan", lambda *args: searched.append(args[5]) or plan(*args))
    lines = []
    drive = _drive_in(monkeypatch, model, [POST], log=lines.append, x_icr=-0.12, steering_efficiency=1.65)
    try:
        assert not drive.followed and "crl_husky cannot be imported" in drive.not_followed
        assert any("NOT CHECKED AS FOLLOWED" in line and "crl_husky" in line for line in lines)
        assert drive(ALONG) == ""
        assert [(settings.follower, settings.x_icr) for settings in searched] == [(None, -0.12)]
        summary = drive.summary(ALONG)
        assert summary["followed"] is False and "crl_husky cannot be imported" in summary["not_followed"]
        assert (summary["x_icr"], summary["steering_efficiency"]) == (-0.12, None)
        assert summary["direct"] and summary["follow"]["x_icrs"] == []
    finally:
        drive.close()


def test_drive_in_keeps_its_answers_and_reuses_a_path_for_another_posture(monkeypatch, model):
    """Asked again, a posture costs nothing; a posture a little off drives the path already found."""
    drive = _drive_in(monkeypatch, model, [POST])
    try:
        assert drive.goal == pytest.approx(GOAL)
        assert drive(ALONG) == "" and drive(ALONG) == ""
        assert (drive.asks, drive.reused, len(drive._paths)) == (2, 0, 1)
        nearly = [ALONG[0] + 0.01]
        assert drive(nearly) == ""
        assert (drive.asks, drive.reused, len(drive._paths)) == (3, 1, 1)
        summary = drive.summary(nearly)
        assert summary["direct"] and summary["length_m"] == pytest.approx(1.6)
        assert summary["points"] == drive.summary(ALONG)["points"] and summary["points"][0] == pytest.approx(START)
        assert (summary["station"], summary["goal"]) == (list(START), pytest.approx(GOAL))
        assert (summary["asks"], summary["reused"], summary["refused"]) == (3, 1, [])
        assert "points" not in drive.summary() and "points" not in drive.summary(ACROSS)
    finally:
        drive.close()


def test_drive_in_takes_a_search_run_elsewhere_only_when_its_answer_needs_a_search(monkeypatch, model):
    """A posture's search handed over (`expect`) stands in for the search here; a posture that drives a path
    already found never asks for it."""
    drive = _drive_in(monkeypatch, model, [POST])
    try:
        searched = drive.search(ALONG)
        np.testing.assert_allclose(searched.path[0], START, atol=1e-9)
        monkeypatch.setattr(drive_in, "plan_drive", lambda *args, **more: pytest.fail("searched here"))
        drive.expect(ALONG, lambda: searched)
        assert drive(ALONG) == "" and drive.summary(ALONG)["points"] == [list(map(float, p)) for p in searched.path]
        nearly = [ALONG[0] + 0.01]
        drive.expect(nearly, lambda: pytest.fail("asked for a search it does not need"))
        assert drive(nearly) == "" and drive.reused == 1
    finally:
        drive.close()


def test_drive_in_with_the_bar_across_finds_a_detour_or_says_it_ran_out_of_time(monkeypatch, model):
    """The posture decides: the bar held across cannot drive the straight line past the post."""
    drive = _drive_in(monkeypatch, model, [POST], time_limit=LIMIT)
    try:
        verdict = drive(ACROSS)
        summary = drive.summary(ACROSS)
        if verdict:  # * only on a machine too busy to search
            assert summary["refused"][0]["timed_out"] and "points" not in summary
        else:
            assert not summary["direct"] and summary["length_m"] > 1.6 + 0.1 and summary["refused"] == []
            _assert_drives_clear(drive.world, np.array(summary["points"]))
    finally:
        drive.close()


def test_drive_in_refuses_a_bar_inside_a_post_at_the_station_at_once(monkeypatch, model):
    """No search for a station in collision: the reason names the station and the post, and is no time-out."""
    drive = _drive_in(monkeypatch, model, [POST_IN_BAR])
    try:
        assert drive(ACROSS) == "at the station, bar is in collision with post"
        (refused,) = drive.summary()["refused"]
        assert refused["reason"] == drive(ACROSS) and refused["timed_out"] is False
        assert drive._paths == [] and len(drive.summary()["refused"]) == 1, "asked twice, refused once"
    finally:
        drive.close()


@pytest.mark.parametrize("second_limit, second", [(None, 10.0), (2.0, 2.0)])
def test_the_second_direction_gets_its_own_time_after_the_first(monkeypatch, second_limit, second):
    """The first direction ends ``time_limit`` less the finish reserve after the start, the second ``second_limit``
    later (``time_limit`` when None)."""
    from husky_assembly_tamp.base_planner import lattice
    from husky_assembly_tamp.base_planner.support import PlanResult

    deadlines = []
    monkeypatch.setattr(lattice, "_plan_one",
                        lambda *args, **more: deadlines.append(args[7]) or PlanResult(None, "no", 0.0))
    world = SimpleNamespace(hit_by=lambda own, pose, margin: None, clearance=lambda own, poses: [1.0])
    began = lattice.time.time()
    lattice.plan(world, ROBOT, START, GOAL, lattice.threading.Event(),
                 lattice.Settings(time_limit=10.0, second_limit=second_limit))
    assert deadlines[0] - began == pytest.approx(10.0 - lattice.FINISH_RESERVE, abs=0.5)
    assert deadlines[1] - deadlines[0] == pytest.approx(second)


def test_drive_in_records_a_search_out_of_time_as_such(monkeypatch, model):
    """With no time to search, the bar held across is refused as a time-out, not as proven impossible."""
    drive = _drive_in(monkeypatch, model, [POST], time_limit=0.0)
    try:
        assert drive(ACROSS).startswith("no drive path from the station")
        (refused,) = drive.summary()["refused"]
        assert refused["timed_out"] is True and refused["seconds"] > 0.0
    finally:
        drive.close()


def test_drive_in_scene_leaves_out_the_ground_and_what_is_overhead_and_allows_no_contact(monkeypatch, model):
    """The ground sheet and a beam far overhead are left out; a contact the process allows the bar still blocks."""
    ground = Body("ground/floor", box_geometry((12.0, 12.0, 0.002)), Pose((0.0, 0.0, -0.001)))
    beam = Body("test/beam", box_geometry((12.0, 12.0, 0.3)), Pose((0.0, 0.0, 6.15)))
    lintel = Body("test/lintel", box_geometry((0.2, 0.2, 0.1)), Pose((5.0, 5.0, 1.3)))  # 0.2 m above the bar's top
    receiver = Body("test/receiver", box_geometry((0.1, 0.1, 0.1)), Pose((0.0, 1.0, 1.0)), touches=("test/bar",),
                    label="receiver")
    drive = _drive_in(monkeypatch, model, [ground, beam, lintel, receiver])
    try:
        bodies = drive.scene.bodies
        assert bodies["test/receiver"].touches == ()
        assert drive(ACROSS) == "at the station, bar is in collision with receiver"
        assert drive(ALONG) == "" and drive.summary(ALONG)["direct"]
        assert not bodies["ground/floor"].enabled and not bodies["test/beam"].enabled
        assert bodies["test/lintel"].enabled and bodies["test/receiver"].enabled
    finally:
        drive.close()


def test_drive_in_world_answers_as_the_planning_world_does(monkeypatch, model):
    """The drive in's quicker world: every hit test as the plain one answers it, and a floor map made once."""
    wall = Body("test/wall", box_geometry((0.1, 1.0, 0.5)), Pose((-0.8, -1.0, 0.25)), label="wall")
    drive = _drive_in(monkeypatch, model, [POST, wall])
    try:
        drive._sync(ACROSS)
        world, hits = drive.world, set()
        for kept in ({}, {"test/post": 0.01}):
            with world.keeping(ROBOT, NARROW_MARGIN, kept):
                for x in np.linspace(-1.6, 0.0, 9):
                    for y in (-0.6, -0.3, 0.0, 0.2):
                        for yaw in (0.0, 0.4, math.pi / 2.0, 2.0):
                            for margin in (0.0, NARROW_MARGIN, 0.2):
                                hit = PlanningWorld._hit(world, ROBOT, (x, y, yaw), margin)
                                assert world._hit(ROBOT, (x, y, yaw), margin) == hit, (kept, x, y, yaw, margin)
                                hits.add(hit)
        # * The checks met each case: clear, the bar alone in the post, and the chassis in the wall.
        assert {None, ("test/bar", "test/post"), (ROBOT, "test/wall")} <= hits
        area = ((-3.0, -3.0), 0.05, (80, 80), 0.05)
        heights = world.floor_heights(ROBOT, *area)
        assert np.array_equal(heights, PlanningWorld.floor_heights(world, ROBOT, *area)) and np.isfinite(heights).any()
        assert world.floor_heights(ROBOT, *area) is heights
        # * Another set of standing bodies has its own map.
        drive.scene.bodies["test/wall"].enabled = False
        world.sync(drive.scene)
        assert not np.array_equal(world.floor_heights(ROBOT, *area), heights)
    finally:
        drive.close()


# -----------------------------------------------------------------------------
# * What the copy must not do
# -----------------------------------------------------------------------------


def test_no_ros_viser_or_monitor_imports():
    """The copied package and the drive-in check import nothing of ROS, viser, crl_husky or the monitor; only
    `follow.py` imports crl_husky, inside the one function that needs it."""
    banned = {"rclpy", "ament_index_python", "viser", "crl_husky", "husky_assembly_teleop"}
    files = sorted(Path(base_planner.__file__).parent.glob("*.py")) + [Path(drive_in.__file__)]
    assert len(files) == 8
    for file in files:
        tree = ast.parse(file.read_text())
        names = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        names += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]
        allowed = {"crl_husky"} if file.name == "follow.py" else set()
        assert not {name.split(".")[0] for name in names} & (banned - allowed), file.name
        top = [node.module for node in tree.body if isinstance(node, ast.ImportFrom) and node.module]
        assert not any(name.startswith("crl_husky") for name in top), f"{file.name} needs crl_husky to import"
    assert not ast.parse(Path(base_planner.__file__).read_text()).body[1:], "the package's __init__ imports nothing"


def test_other_pybullet_worlds_are_left_alone(other_world, world, model):
    """A search in the planner's own world leaves another world, and pybullet_planning's client, as they were."""
    world.sync(_scene(model, [POST], bar=True))
    assert plan_drive(world, ROBOT, START, GOAL, time_limit=0.0).path is None
    assert world.mirror.client_id != other_world.client
    assert p.getNumBodies(physicsClientId=other_world.client) == 1
    assert p.getBasePositionAndOrientation(other_world.box, physicsClientId=other_world.client)[0] == (1.0, 2.0, 3.0)
    assert pp.get_client() == other_world.pp_client
