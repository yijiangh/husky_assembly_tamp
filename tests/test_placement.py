"""husky_assembly_tamp.placement without a robot: the chains of one arm or two, the ranked solve, the certification.

The worlds and the probes are made up. On real robots the same code is tested by the design workflow
(bar_joint_rhino_design_workflow: tests/test_base_nudge.py, test_base_tolerance.py), with ssik and the core's distances.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from husky_assembly_tamp.placement import chain as chain_module
from husky_assembly_tamp.placement.arms import Arm, base_groups
from husky_assembly_tamp.placement.chain import Chain, ChainTable, chain_table
from husky_assembly_tamp.placement.frame import frame_at, nudge_of
from husky_assembly_tamp.placement.probe import Followed, Trial
from husky_assembly_tamp.placement.solve import Moved, certify, solve_ranked

BAND, NEED = 0.07, 0.001
ROLES = ("first", "second")


def _arm(name):
    return Arm(name, f"{name}_group", name, tuple(f"{name}_q{i}" for i in range(6)), f"{name}_tool0", (-6.3,) * 6,
               (6.3,) * 6)


def _branch(arm, first):
    return {joint: first if i == 0 else 0.5 for i, joint in enumerate(arm.joints)}


class _World:
    """A robot whose every arm is `q0` centimetres from a box, and a tool that overlaps its bar when asked."""

    def __init__(self, fixed=False):
        self.fixed, self.asked = fixed, 0

    def distances(self, _base_mm, joints, band):
        self.asked += 1
        found = {(name[:-3], "box"): 0.01 * value for name, value in joints.items() if name.endswith("_q0")}
        if self.fixed:
            found[("tool", "bar")] = -0.002
        return {pair: distance for pair, distance in found.items() if distance < band}


def _table(monkeypatch, arms, branches, **world):
    """`chain_table` on made-up branches: role -> the first joint of each of an arm's branches, for every arm."""
    monkeypatch.setattr(chain_module, "set_base", lambda client, base: None)
    worlds = {role: _World(**world) for role in ROLES}
    targets = {role: {arm.name: role for arm in arms} for role in ROLES}
    return worlds, chain_table(SimpleNamespace(client=None), arms, ROLES, targets, worlds, np.eye(4),
                               depends=lambda a, b: b == "box", band=BAND,
                               branches=lambda planner, arm, role: [_branch(arm, q) for q in branches[role]])


@pytest.mark.parametrize("names", [("arm",), ("left", "right")])
def test_one_chain_per_combination_of_first_branches_each_arm_on_to_its_nearest(monkeypatch, names):
    arms = [_arm(name) for name in names]
    worlds, table = _table(monkeypatch, arms, {"first": [1.0, 3.0, 1.0], "second": [3.2, 1.1]})  # one branch twice
    assert len(table.chains) == 2 ** len(arms) and not table.fixed
    for chain in table.chains:
        for arm in arms:
            start = chain.joints["first"][arm.joints[0]]
            assert chain.joints["second"][arm.joints[0]] == {1.0: 1.1, 3.0: 3.2}[start]
    best = max(table.chains, key=lambda chain: chain.lowest(BAND))
    assert best.lowest(BAND) == pytest.approx(0.03)
    assert all(world.asked == len(table.chains) for world in worlds.values())  # each combination measured once
    assert best.per_pose(BAND)["second"][0] == pytest.approx(0.032)


def test_a_branch_goes_on_with_itself_when_ssik_gives_it_on_another_turn(monkeypatch):
    """The same branch a whole turn away is nearer than another branch 1 rad away."""
    table = _table(monkeypatch, [_arm("arm")], {"first": [1.0], "second": [2.0, 1.1 - 2.0 * np.pi]})[1]
    assert [chain.joints["second"]["arm_q0"] for chain in table.chains] == [pytest.approx(1.1 - 2.0 * np.pi)]


def test_a_pose_an_arm_cannot_reach_leaves_no_chain_and_a_fixed_overlap_is_not_ranked(monkeypatch):
    arms = [_arm("left"), _arm("right")]
    assert _table(monkeypatch, arms, {"first": [1.0], "second": []})[1].chains == []
    table = _table(monkeypatch, arms, {"first": [1.0], "second": [1.0]}, fixed=True)[1]
    assert set(table.fixed) == {(role, "tool", "bar") for role in ROLES}
    assert table.chains[0].lowest(BAND) == pytest.approx(0.01)


def test_the_pairs_a_base_can_change():
    """base -> shoulder -> wrist 3: the shoulder moves with the base, wrist 3 and what it carries stay at the target."""
    links = {name: SimpleNamespace(name=name, joints=[]) for name in ("base", "shoulder", "wrist", "tool0")}
    joints = {}
    for joint, parent, child in (("q1", "base", "shoulder"), ("q6", "shoulder", "wrist"), ("flange", "wrist", "tool0")):
        joints[joint] = SimpleNamespace(child=SimpleNamespace(link=child))
        links[parent].joints.append(joints[joint])
    model = SimpleNamespace(links=list(links.values()), get_link_by_name=links.get, get_joint_by_name=joints.get)
    held = SimpleNamespace(rigid_body_states={"bar": SimpleNamespace(attached_to_link="tool0"),
                                              "camera": SimpleNamespace(attached_to_link="base")})
    groups = base_groups("robot", model, [("q1", "q6")], held)
    assert groups.arm == {"robot/shoulder"} and groups.body == {"robot/base", "camera"}
    assert groups.depends("robot/shoulder", "robot/base") and groups.depends("robot/base", "wall")
    assert not groups.depends("bar", "wall") and not groups.depends("robot/base", "camera")


# --- the ranked solve ---

def _chain(low):
    return Chain({"P": {"q": low}}, {("P", "a", "b"): low})


def _trial(low):
    return Trial(True, distances={("P", "a", "b"): low}, data=Followed(np.eye(4), {"P": {"q": low}}))


def _solve(lows, *, fixed=None, follow=lambda chain: _trial(chain.lowest(BAND)), **options):
    lines = []
    found = solve_ranked(ChainTable([_chain(low) for low in lows], fixed or {}), np.eye(4), need=NEED, band=BAND,
                         follow=follow, log=lines.append, **options)
    return found, lines


def test_the_clearest_chain_the_last_checks_keep():
    assert _solve([0.002, 0.030, 0.010])[0].trial.lowest(BAND) == 0.030
    found, _lines = _solve([0.002, 0.030, 0.010], keep=lambda trial, rank: "tight" if rank == 1 else "")
    assert found.why == "" and found.trial.lowest(BAND) == 0.010
    assert _solve([0.030], keep=lambda trial, rank: "tight")[0].why == "tight"
    assert _solve([0.030], keep=lambda trial, rank: "refused")[0].why == "refused"
    assert _solve([0.030], follow=lambda chain: Trial(False, "reach"))[0].why == "refused"


def test_why_a_base_is_declined():
    assert _solve([])[0].why == "reach"
    assert _solve([-0.002, -0.020])[0].why == "collides"
    assert _solve([0.0005])[0].why == "close"
    assert _solve([0.030], fixed={("P", "tool", "bar"): -0.002})[0].why == "fixed"


def test_the_base_moves_out_of_a_small_overlap_not_a_deep_one():
    elsewhere = 2.0 * np.eye(4)
    tried = []

    def move(chain):
        tried.append(chain.lowest(BAND))
        return Moved(elsewhere, _trial(0.02), None, 3)

    found, _lines = _solve([-0.020], move=move, overlap=0.030)
    assert found.why == "" and np.allclose(found.frame, elsewhere) and tried == [-0.020]
    assert _solve([-0.040], move=move, overlap=0.030)[0].why == "collides" and tried == [-0.020]


def test_a_clear_chain_is_kept_where_it_is_when_the_move_fails_or_its_base_is_refused():
    def broken(chain):
        raise RuntimeError("no planner")

    caught = []
    found, lines = _solve([0.030], move=broken, caught=caught.append)
    assert found.why == "" and np.allclose(found.frame, np.eye(4)) and len(caught) == 1 and "no planner" in lines[-1]
    with pytest.raises(RuntimeError):
        _solve([-0.001], move=broken, overlap=0.030)  # nothing to fall back on
    moved = _trial(0.050)
    found, _lines = _solve([0.030], move=lambda chain: Moved(2.0 * np.eye(4), moved, None, 1),
                           keep=lambda trial, rank: "refused" if trial is moved else "")
    assert found.why == "" and np.allclose(found.frame, np.eye(4))


# --- how far a base may be missed ---

def test_certify_reports_the_trial_that_fails_first():
    """A wall 25 mm ahead of the base: 2.5 sigma of 10 mm."""
    seed = frame_at(np.eye(4), (1.0, 0.5, 0.7), (0.0, 0.0), 1.0)

    def at(frames):
        return [Trial(True, distances={("P", "robot", "wall"): 0.025 - nudge_of(seed, frame, (0.0, 0.0), 1.0)[0]})
                for frame in frames]

    result, failing = certify(SimpleNamespace(seed_mm=seed, band=BAND, at=at), need=0.0)
    assert result.k == pytest.approx(2.5, abs=0.11) and failing.lowest(BAND) < 0.0
    clear = SimpleNamespace(seed_mm=seed, band=BAND, at=lambda frames: [Trial(True) for _ in frames])
    assert certify(clear, need=0.0)[0].k == 3.0 and certify(clear, need=0.0)[1] is None
