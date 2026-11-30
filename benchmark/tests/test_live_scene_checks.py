"""The roadmap's collision checks in a live scene: built bars and two standing robots around the carrying one.

It opens a saved scene of the RobArch B1 roadmap under the benchmark data root (read only; set ``HUSKY_BENCH_ROOT``)
and is skipped without it. ! A file of its own: pybullet_planning follows one scene per process, and the smoke scene
of ``test_holding_prm.py`` stays open for that whole file.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest
from compas.data import json_load

from husky_assembly_tamp.benchmark.scene import BarProblem, open_scene
from husky_assembly_tamp.motion_planner.holding_prm.sampling import compas_fab_check, make_collision_fns, tool_pairs
from husky_assembly_tamp.motion_planner.holding_prm.store import read_json

ROOT = os.environ.get("HUSKY_BENCH_ROOT")
LIVE_RUN = os.path.join(ROOT or "", "prm", "260920_RobArch_demo_revamp__B1")
needs_live_scene = pytest.mark.skipif(not glob.glob(os.path.join(LIVE_RUN, "scenes", "*", "cell.json")),
                                      reason="needs HUSKY_BENCH_ROOT with the RobArch B1 roadmap and its scenes")


@needs_live_scene
def test_in_a_scene_with_standing_robots_full_is_robot_side_or_scene_only():
    """Built bars and two standing robots around: the fast full check is compas_fab's with the tool pairs, and the
    split into the robot side and the scene only adds up to it."""
    road = read_json(os.path.join(LIVE_RUN, "roadmap.json.gz"))
    folder = sorted(glob.glob(os.path.join(LIVE_RUN, "scenes", "*")))[0]
    state = json_load(sorted(glob.glob(os.path.join(folder, "state*.json")))[0])
    problem = BarProblem.from_dict(road["meta"]["problem"])
    scene = open_scene(json_load(os.path.join(folder, "cell.json")), state, problem)
    try:
        assert tool_pairs(scene.template_state, list(scene.client.tools_puids), standing_only=True)
        names = list(problem.joint_names_12)
        checks = make_collision_fns(scene.planner, scene.template_state, names)
        slow = compas_fab_check(scene.planner, scene.template_state.copy(), names, {"verbose": False},
                                standing_only=False)
        confs = np.asarray(road["nodes"]["conf"], dtype=float)
        rng = np.random.default_rng(0)
        tests = [(1 - t) * confs[i] + t * confs[j] for (i, j), t in zip(rng.integers(0, len(confs), (120, 2)),
                                                                          rng.random(120))]
        verdicts = [(checks["full"](c), checks["robot_side"](c), checks["scene_only"](c), slow(c)) for c in tests]
        assert all(full == (side or rest) == expected for full, side, rest, expected in verdicts)
        assert any(v[0] for v in verdicts) and not all(v[0] for v in verdicts)
    finally:
        scene.close()
