"""Checks for ``plan_margins`` (the monitor's arm plan margins, their clamps and a path's least distances) and for
what ``plan_process_carry.py`` makes of its options.

No robot and no cell: the world is a stand-in that says how close its pairs are. Run with::

    .venv/bin/python -m pytest benchmark/tests/test_plan_margins.py -q
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from husky_assembly_tamp.motion_planner import plan_margins
from husky_assembly_tamp.motion_planner.plan_margins import ArmPlanMargins, arm_plan_margins, least_distances

WRIST_L, WRIST_R, TOOL_L, TOOL_R = "robot/left_ur_arm_wrist_1_link", "robot/right_ur_arm_wrist_1_link", "AT3L", "AT3R"
WRIST_3_L = "robot/left_ur_arm_wrist_3_link"
BAR, BUILT, FLOOR, OTHER = "bars/B1", "bars/B0", "floor", "belle"


def world(near):
    """A placed world with two arms, their tools, a held and a built bar, the floor and another robot; a check of it
    reports the pairs ``near(conf)`` gives that are closer than the margin it was made with for them."""
    tool = lambda group: SimpleNamespace(is_hidden=False, attached_to_group=group)  # noqa: E731
    body = lambda link: SimpleNamespace(is_hidden=False, attached_to_link=link)  # noqa: E731
    state = SimpleNamespace(
        tool_states={TOOL_L: tool("left"), TOOL_R: tool("right"), OTHER: tool(None)},
        rigid_body_states={BAR: body("left_ur_arm_tool0"), BUILT: body(None), FLOOR: body(None)})
    links = [SimpleNamespace(name=name) for name in ("base_link", "left_ur_arm_wrist_1_link",
                                                     "left_ur_arm_wrist_3_link", "right_ur_arm_wrist_1_link")]
    cell = SimpleNamespace(robot_model=SimpleNamespace(links=links),
                           get_end_effector_link_name=lambda group: f"{group}_ur_arm_tool0")
    made = []

    def search_check(names, margin=0.0, self_margin=None, pair_margins=None):
        made.append({"names": list(names), "margin": margin, "self_margin": self_margin,
                     "pair_margins": dict(pair_margins or {})})
        within = lambda pair: (pair_margins or {}).get(frozenset(pair), margin)  # noqa: E731
        return SimpleNamespace(distances=lambda conf: {pair: distance for pair, distance in near(conf).items()
                                                       if distance <= within(pair)})

    return SimpleNamespace(state=state, cell=cell, robot_id="robot", search_check=search_check, made=made)


def test_the_numbers_are_the_monitors():
    """teleop ``clearance.PLAN_DISTANCE`` and ``FLOOR_PLAN_DISTANCE``, ``tamp_route.OWN_ARM_MARGIN`` and
    ``plan_margins.RESOLUTION``: change them there and here together."""
    assert (plan_margins.PLAN_MARGIN, plan_margins.FLOOR_MARGIN) == (0.01, 0.05)
    assert (plan_margins.OWN_ARM_MARGIN, plan_margins.RESOLUTION) == (0.0005, 0.0005)


def test_a_tool_keeps_the_same_half_millimetre_from_every_link_of_its_own_arm():
    """Only that arm's joints set how far a tool is from its links, so one small margin does for all of them: a path
    may turn wrist_3 through the band where Cindy's tools pass their wrist_1 at 0.91 mm (left) and 1.13 mm (right)."""
    assert plan_margins.OWN_ARM_MARGIN == 0.0005 < 0.00091 and not hasattr(plan_margins, "WRIST_1_MARGIN")
    rules = ArmPlanMargins(world(lambda conf: {}), ["j"])
    assert rules.usual(TOOL_L, WRIST_L) == rules.usual(WRIST_R, TOOL_R) == rules.usual(TOOL_L, WRIST_3_L) == 0.0005
    assert set(rules.own_arm.values()) == {0.0005}
    # A loading and a goal posture 1.6 mm and 2 mm from a wrist_1 clamp nothing.
    margins, clamps = rules.clamped({frozenset((TOOL_L, WRIST_L)): 0.0016}, {frozenset((TOOL_L, WRIST_L)): 0.002})
    assert clamps == [] and margins["pair_margins"][frozenset((TOOL_L, WRIST_L))] == 0.0005
    # The other arm's wrist_1 is a pair like any other.
    assert rules.usual(TOOL_L, WRIST_R) == 0.01 and rules.pair_class(TOOL_L, WRIST_L) == "tool_own_arm"


def test_a_pair_keeps_one_centimetre_the_floor_five_and_a_tool_half_a_millimetre_from_its_own_arm():
    rules = ArmPlanMargins(world(lambda conf: {}), ["j"])
    assert rules.usual(WRIST_L, WRIST_R) == rules.usual(BAR, BUILT) == rules.usual(BAR, WRIST_R) == 0.01
    assert rules.usual(BAR, FLOOR) == rules.usual(FLOOR, WRIST_L) == 0.05
    assert rules.usual(TOOL_L, WRIST_3_L) == 0.0005
    # A tool against the other arm is a pair like any other.
    assert rules.usual(TOOL_L, WRIST_R) == 0.01
    margins = rules.unclamped()
    assert margins["margin"] == 0.01 and "self_margin" not in margins
    assert margins["pair_margins"][frozenset((BAR, FLOOR))] == 0.05
    assert margins["pair_margins"][frozenset((TOOL_L, WRIST_3_L))] == 0.0005
    assert frozenset((BAR, BUILT)) not in margins["pair_margins"]


def test_a_pair_closer_at_an_end_keeps_a_little_less_than_it_has_there_rounded_down():
    ends = {"start": {(BAR, FLOOR): 0.048, (WRIST_L, WRIST_R): 0.0017, (TOOL_L, WRIST_L): 0.0011,
                      (TOOL_L, WRIST_3_L): 0.0004},
            "goal": {(BAR, BUILT): 0.0, (WRIST_L, WRIST_R): 0.0042, (TOOL_R, WRIST_R): 0.0003, (BAR, OTHER): 0.02}}
    rules = ArmPlanMargins(world(lambda conf: ends[conf]), ["j"])
    margins, clamps = rules.clamped(rules.distances("start"), rules.distances("goal"))
    kept = {tuple(clamp["pair"]): (clamp["kept_mm"], clamp["usual_mm"], clamp["own_arm"]) for clamp in clamps}
    # The nearer end counts; a distance on a step of the rounding keeps the step below (the end itself stays clear).
    assert kept == {tuple(sorted((BAR, FLOOR))): (pytest.approx(47.5), 50.0, False),
                    tuple(sorted((WRIST_L, WRIST_R))): (pytest.approx(1.5), 10.0, False),
                    tuple(sorted((BAR, BUILT))): (0.0, 10.0, False),
                    # A tool is clamped against its own arm only when closer than usual: wrist_1 at 1.1 mm is not.
                    tuple(sorted((TOOL_L, WRIST_3_L))): (0.0, 0.5, True),
                    tuple(sorted((TOOL_R, WRIST_R))): (0.0, 0.5, True)}
    assert [clamp["kept_mm"] for clamp in clamps] == sorted(clamp["kept_mm"] for clamp in clamps)
    pairs = margins["pair_margins"]
    assert margins["margin"] == 0.01 and pairs[frozenset((BAR, FLOOR))] == pytest.approx(0.0475)
    assert pairs[frozenset((WRIST_L, WRIST_R))] == pytest.approx(0.0015) and pairs[frozenset((BAR, BUILT))] == 0.0
    assert pairs[frozenset((TOOL_L, WRIST_L))] == 0.0005 and pairs[frozenset((TOOL_R, WRIST_R))] == 0.0
    assert pairs[frozenset((TOOL_L, WRIST_3_L))] == 0.0
    # Pairs with the floor nobody is close to keep their five centimetres.
    assert pairs[frozenset((FLOOR, WRIST_L))] == 0.05
    assert plan_margins.clamp_margin(0.002) == pytest.approx(0.0015) and plan_margins.clamp_margin(0.0004) == 0.0
    # Ends that keep the margins clamp nothing.
    assert rules.clamped({}, {frozenset((BAR, OTHER)): 0.02}) == (rules.unclamped(), [])


def test_the_ends_are_measured_up_to_the_margins_a_tool_and_its_arm_up_to_a_centimetre():
    placed = world(lambda conf: {})
    ArmPlanMargins(placed, ["a", "b"]).distances("start")
    check = placed.made[0]
    assert check["names"] == ["a", "b"] and check["margin"] == 0.01 and check["self_margin"] is None
    assert set(check["pair_margins"].values()) == {0.05}
    assert all(FLOOR in pair for pair in check["pair_margins"])


def test_the_planner_is_given_the_margins_clamped_at_the_two_ends_it_plans_between():
    ends = {(1.0,): {(BAR, BUILT): 0.006}, (2.0,): {(BAR, BUILT): 0.0031}}
    kept = ["old"]
    asked = arm_plan_margins((1.0,), (2.0,), kept=kept)(world(lambda conf: ends[tuple(conf)]), ["j"])
    assert asked["pair_margins"][frozenset((BAR, BUILT))] == pytest.approx(0.003)
    assert [clamp["pair"] for clamp in kept] == [sorted((BAR, BUILT))]
    # The monitor's lab floor is floor too, when its predicate says so.
    lab = arm_plan_margins((1.0,), floor=lambda part: part in (FLOOR, BUILT))(world(lambda conf: {}), ["j"])
    assert lab["pair_margins"][frozenset((BAR, BUILT))] == 0.05


def test_a_paths_least_distances_are_measured_between_its_rows_and_told_by_class():
    def near(conf):
        x = float(conf[0])
        return {(WRIST_L, WRIST_R): 0.02 + abs(x - 0.5), (TOOL_L, WRIST_L): 0.002, (BAR, WRIST_R): 0.03,
                (BAR, BUILT): 0.04 - 0.01 * x, (TOOL_R, BUILT): 0.05, (BAR, FLOOR): 0.055, (TOOL_L, OTHER): 0.058,
                (BAR, TOOL_R): 0.2}
    placed = world(near)
    rules = ArmPlanMargins(placed, ["j"])
    least = least_distances(rules, [[0.0], [1.0]], step_rad=0.1, reach=0.06)
    assert placed.made[-1]["margin"] == placed.made[-1]["self_margin"] == 0.06
    assert {name: round(entry["mm"], 3) for name, entry in least.items()} == {
        "self": 20.0, "tool_own_arm": 2.0, "held_robot": 30.0, "held_built": 30.0, "robot_built": 50.0,
        "floor": 55.0, "other_robots": 58.0}
    # The closest the two wrists come is between the two rows.
    assert least["self"]["pair"] == sorted((WRIST_L, WRIST_R)) and least["self"]["row"] == 0
    assert set(least) <= set(plan_margins.PAIR_CLASSES)


def _script():
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "plan_process_carry.py")
    spec = importlib.util.spec_from_file_location("plan_process_carry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_plans_with_margins_by_default_from_a_starts_file_and_at_contact_when_told(monkeypatch, tmp_path,
                                                                                               capsys):
    script = _script()
    (tmp_path / "process.json").write_text("{}")
    asked = []
    monkeypatch.setattr(script, "require_core", lambda: None)
    monkeypatch.setattr(script, "plan_carry", lambda args: asked.append(args.margins) or 0)
    base = [str(tmp_path), "--bar", "B1", "--save-dir", str(tmp_path)]
    starts = ["--starts-file", "starts.json"]
    assert script.main(base + starts) == 0 and script.main(base + starts + ["--no-margins"]) == 0
    assert script.main(base + starts + ["--margins"]) == 0
    # The BiRRT with a start it derives, and the roadmap, plan at contact only; asked for margins, they refuse.
    assert script.main(base) == 0 and script.main(base + ["--cdfm-backend", "prm"]) == 0
    assert asked == [True, False, True, False, False]
    assert script.main(base + ["--margins"]) == 1 and script.main(base + ["--cdfm-backend", "prm", "--margins"]) == 1
    assert "--margins is for the BiRRT with --starts-file" in capsys.readouterr().out


def test_the_script_takes_a_wiggles_yicr_and_steering_efficiency_for_the_drive_in(monkeypatch, tmp_path):
    """The flag names the monitor hands a wiggle's values with; without them, the follower model's."""
    script = _script()
    (tmp_path / "process.json").write_text("{}")
    asked = []
    monkeypatch.setattr(script, "require_core", lambda: None)
    monkeypatch.setattr(script, "plan_carry", lambda args: asked.append(args) or 0)
    base = [str(tmp_path), "--bar", "B1", "--save-dir", str(tmp_path)]
    assert script.main(base + ["--drive-yicr", "0.015", "--drive-steering-efficiency", "1.65"]) == 0
    assert script.main(base) == 0
    assert [(args.drive_yicr, args.drive_steering_efficiency) for args in asked] == [(0.015, 1.65), (None, None)]


def test_the_script_says_which_checks_of_the_birrt_from_a_starts_file_a_run_does_not_make():
    """The roadmap, a start fixed by --start-from and a start the BiRRT derives each name what they leave out."""
    script = _script()

    def args(**more):
        return SimpleNamespace(**{"cdfm_backend": "birrt", "starts_file": "", "goal": "frames", **more})

    assert script.checks_left_out(args(starts_file="starts.json"), None, None) == ([], "")
    left_out, line = script.checks_left_out(args(cdfm_backend="prm"), None, "drive")
    assert line == ("[plan] ! NOT checked with the roadmap backend (only the BiRRT with --starts-file checks them): "
                    "the arms' travel to the loading posture; the authored goal posture searched to first; shoulder "
                    "pan swings over 135 deg ranked last; the drive in per arm posture (one refused drops its whole "
                    "loading pose)")
    assert line.endswith("; ".join(left_out))
    left_out, line = script.checks_left_out(args(goal="carry"), {"path": []}, None)
    assert line.startswith("[plan] ! NOT checked with the start fixed by --start-from") and left_out == [
        "the arms' travel to the loading posture", "shoulder pan swings over 135 deg ranked last"]
    left_out, line = script.checks_left_out(args(), None, None)
    assert line.startswith("[plan] ! NOT checked with the start the BiRRT derives") and left_out[-1] == "the drive in"
