"""compas_fab's check on one state written in place (``api._build_cfab_collision_fn``) in a real robot cell.

It opens a cached cell under the benchmark data root (read only; ``HUSKY_BENCH_ROOT``, else the Drive's
``data_experiment/cdfm_planner_benchmark``) and is skipped without one.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pytest
from compas_fab.backends import CollisionCheckError

from husky_assembly_tamp.benchmark.scene import load_trimmed_problem, open_scene
from husky_assembly_tamp.motion_planner import api

ROOT = os.environ.get("HUSKY_BENCH_ROOT") or os.path.join(os.environ.get("HUSKY_DRIVE_ROOT", ""), "data_experiment",
                                                          "cdfm_planner_benchmark")
CELLS = sorted(glob.glob(os.path.join(ROOT, "cells", "*", "*", "cell.json")))
needs_cell = pytest.mark.skipif(not CELLS, reason="needs HUSKY_BENCH_ROOT or HUSKY_DRIVE_ROOT with a cached cell")


@needs_cell
def test_the_check_on_one_state_gives_the_verdicts_of_a_fresh_copy_each_time():
    """A free posture, a colliding one, the free one again: each as compas_fab judges a fresh copy of the state, so
    the check would notice compas_fab one day placing only what changed since the state it saw last."""
    folder = os.path.dirname(CELLS[0])
    problem, cell, template = load_trimmed_problem(os.path.dirname(os.path.dirname(os.path.dirname(folder))),
                                                   os.path.basename(os.path.dirname(folder)), os.path.basename(folder))
    scene = open_scene(cell, template, problem)
    try:
        names = list(problem.joint_names_12)

        def fresh(conf) -> bool:
            """compas_fab's own check of a new copy of the state at these joints."""
            try:
                scene.planner.check_collision(api._state_with_conf12(template, conf, names),
                                              options={"verbose": False})
            except CollisionCheckError:
                return True
            return False

        rng = np.random.default_rng(0)
        draws = [np.asarray(problem.home_conf12, dtype=float)] + [rng.uniform(-np.pi, np.pi, 12) for _ in range(300)]
        verdicts = [(conf, fresh(conf)) for conf in draws]
        free = next((conf for conf, hit in verdicts if not hit), None)
        colliding = next((conf for conf, hit in verdicts if hit), None)
        if free is None or colliding is None:
            pytest.skip("the draws in this cell gave no free or no colliding posture")
        collides = api._build_cfab_collision_fn(scene.planner, template, names)
        got = [collides(conf) for conf in (free, colliding, free)]
        assert got == [False, True, False]
        assert got == [fresh(conf) for conf in (free, colliding, free)]
    finally:
        scene.close()
