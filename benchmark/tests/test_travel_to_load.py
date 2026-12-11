"""Checks for ``TravelToLoad``: the tries, the margins and the samples it gives tamp's free planner, and its answers.

No robot and no cell: the process, the mirror and the planner are stand-ins. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_travel_to_load.py -q
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scaffolding_assembly_core", reason="needs scaffolding_assembly_core")

from husky_assembly_tamp.benchmark import travel_to_load  # noqa: E402
from husky_assembly_tamp.benchmark.travel_to_load import TravelToLoad  # noqa: E402

NAMES = [f"j{index}" for index in range(12)]
HOME, LOADING = np.zeros(12), np.full(12, 0.5)


def check(monkeypatch, answers, station=(1.0, 2.0, np.pi / 2), **options):
    """A check of bar B1 whose planner gives ``answers`` try by try; what it was asked is in ``.calls``."""
    from scaffolding_assembly_core.geometry import Pose

    robot = SimpleNamespace(joints={"other": 1.0}, base=Pose((5.0, 5.0, 0.1)), unmeasured=frozenset({"j0"}),
                            enabled=False, base_tracked=False)
    scene = SimpleNamespace(robots={"robots/cindy": robot}, world_poses={"bars/B1": 1, "joints/J1": 1, "bars/B0": 1},
                            bodies={"bars/B1": 1, "joints/J1": 1, "bars/B0": 1})
    process = SimpleNamespace(scene_at=lambda movement: scene, halves_of=lambda bar: ["joints/J1"])
    action = SimpleNamespace(robot="robots/cindy", bar="bars/B1")

    @contextmanager
    def lend():
        yield SimpleNamespace(client=SimpleNamespace(robot_puid=7))

    @contextmanager
    def floor(planner, state):
        yield "with floor"

    mirror = SimpleNamespace(sync=lambda scene: synced.append(scene), lend=lend, state="state", close=lambda: None)
    synced, calls = [], []

    def plan(planner, start, goal, **asked):
        calls.append({"start": start, "goal": np.asarray(goal), **asked, "samples": [asked["sample_fn"]()
                                                                                    for _ in range(50)]})
        return answers[len(calls) - 1]

    monkeypatch.setattr(travel_to_load, "require_core", lambda: None)
    monkeypatch.setattr(travel_to_load, "jointing_action", lambda process, bar: action)
    monkeypatch.setattr(travel_to_load, "carry_movement", lambda action: "carry")
    monkeypatch.setattr(travel_to_load, "home_joints", lambda process, bar, robot: dict(zip(NAMES, HOME)))
    monkeypatch.setattr(travel_to_load, "refresh_world_poses", lambda scene: None)
    monkeypatch.setattr(travel_to_load, "floor_added", floor)
    monkeypatch.setattr(travel_to_load.pp, "joints_from_names", lambda body, names: list(range(12)))
    monkeypatch.setattr(travel_to_load.pp, "get_joint_limits", lambda body, joint: (-1.0, 4.0))
    monkeypatch.setattr(travel_to_load.api, "_state_with_conf12", lambda state, conf, names: (state, tuple(conf)))
    monkeypatch.setattr(travel_to_load.api, "plan_free_dual_arm", plan)
    monkeypatch.setattr("scaffolding_assembly_core.mirrors.compas_fab.CompasFabMirror", lambda robot: mirror)
    made = TravelToLoad(process, "B1", NAMES, station, **options)
    made.calls, made.synced = calls, synced
    return made


def test_the_travel_is_planned_at_the_station_from_home_with_empty_arms(monkeypatch):
    travel = check(monkeypatch, [([HOME, LOADING], {})])
    robot = travel.scene.robots["robots/cindy"]
    # The robot stands at the station, at its planned height, its arms at home; the bar and its halves are not there.
    assert robot.base.position == (1.0, 2.0, 0.1) and robot.base.orientation == pytest.approx(
        (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)))
    assert robot.joints == {"other": 1.0, **dict(zip(NAMES, HOME))} and robot.enabled and not robot.unmeasured
    assert set(travel.scene.bodies) == set(travel.scene.world_poses) == {"bars/B0"}
    assert travel.synced == [] and travel(LOADING) == "" and travel.synced == [travel.scene]
    (call,) = travel.calls
    assert call["start"] == ("with floor", tuple(HOME)) and np.array_equal(call["goal"], LOADING)
    # As the monitor plans it: its margins (a function of the world, clamped at the two ends), its joint step, a
    # fine check of the found path, and samples around the two ends, inside the joint limits.
    assert callable(call["search_margins"]) and call["joint_resolution"] == 0.05 and call["verify_step"] == 0.005
    assert call["max_time"] == travel_to_load.TIME_LIMIT_S == 30.0
    samples = np.array(call["samples"])
    assert samples.shape == (50, 12) and samples.min() >= -1.0 and samples.max() <= 0.5 + np.pi
    assert travel.paths[0]["tries"] == 1 and travel.summary()["accepted"] == 1
    # A posture is asked about once.
    assert travel(LOADING + 1e-6) == "" and len(travel.calls) == 1 and travel.asks == 1


def test_a_posture_is_refused_after_its_tries_and_a_later_try_can_take_it(monkeypatch):
    failed = (None, {"failure_reason": "birrt_failed"})
    travel = check(monkeypatch, [failed, (None, {"failure_reason": "path_fails_fine_check"})], time_limit=20.0)
    assert travel(LOADING) == ("travel to load from home: no path in 2 tries of 20 s (birrt_failed, "
                               "path_fails_fine_check)")
    assert travel.refused[0]["tries"] == 2 and travel.summary()["accepted"] == 0
    # The tries draw other samples.
    assert not np.allclose(travel.calls[0]["samples"], travel.calls[1]["samples"])
    travel = check(monkeypatch, [failed, ([HOME, LOADING], {})])
    assert travel(LOADING) == "" and travel.paths[0]["tries"] == 2
    # An end that collides is not tried again.
    travel = check(monkeypatch, [(None, {"failure_reason": "start_or_goal_in_collision"})], station=None)
    assert travel(LOADING) == "travel to load from home: home or the loading posture collides without the bar"
    assert len(travel.calls) == 1 and travel.scene.robots["robots/cindy"].base.position == (5.0, 5.0, 0.1)
