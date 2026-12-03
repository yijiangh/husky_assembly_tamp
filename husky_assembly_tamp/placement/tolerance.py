"""How far a robot base may miss its spot before the keyframes there stop working: the base's tolerance.

The drive puts the base down with an error of about `SIGMA` (forward, sideways in mm, turn in radians). The
tolerance is the largest k such that every base within k sigmas of the planned one passes the caller's check
(``frame_mm -> bool``, e.g. the IK chain with the held bar, and the collision check).

The search looks along the six pure directions (forward, back, left, right, turning either way: the drive's most
likely single errors) and `DIRECTIONS` more spread over the sphere, in (forward / sigma, sideways / sigma,
turn / sigma), each from the planned base outward. The answer is only the smallest radius over all directions, so
every direction is first checked once, at `K_MAX`: one that passes there cannot make the answer smaller. The ones that
fail are bisected together, and each step keeps only those that still fail at the smaller size. A base costs about 40
to 80 checks, instead of a bisection in every direction (about 200).

`raise_margin` moves a base to where its tolerance is larger, out of an overlap first if there is one: a linear estimate
of it, from how every distance changes with the base, raised by linear programs. The estimate steers, `certify` judges.

numpy and scipy only: what a base must pass comes in as a function (`probe.ChainProbe` gives it, `solve` joins them).

- ! Like any search along rays, it assumes the passing bases form no pockets between two directions and that along
  one direction the bases pass up to some radius and then fail. Between the spread directions (gaps up to about
  25 deg) a flat limit can be overstated by about 10 %.
"""

from __future__ import annotations

from typing import Callable, List, Mapping, NamedTuple, Optional, Sequence

import numpy as np
from scipy.optimize import linprog

#: The drive's placement error, one sigma: forward mm, sideways mm, turn in radians.
SIGMA = (10.0, 10.0, np.radians(1.5))
#: How many directions to look along besides the six pure ones.
DIRECTIONS = 32
#: Beyond this many sigmas the tolerance is not looked for: such a base is safe enough.
K_MAX = 3.0
#: The bisection stops when the radius is known to this many sigmas.
RESOLUTION = 0.1

#: `raise_margin`, in sigmas: the finite-difference step, and the trust radius (first, largest, and the one it gives up
#: below).
PROBE = 0.1
RADIUS, RADIUS_MAX, RADIUS_MIN = 1.0, 3.0, 0.02
#: The share of the promised gain a step must really make, the smallest promised gain worth a step (sigmas), and what a
#: sigma of move costs in the step's program, so that a direction nobody needs stays at 0.
ACCEPT_RATIO, MIN_GAIN, MOVE_COST = 0.1, 0.01, 0.002


class Tolerance(NamedTuple):
    """The result of `certify`.

    Attributes:
        k: The tolerance in sigmas: every base checked within it passed. `k_max` when nothing failed up to it; 0 when
            the planned base itself fails.
        failing (np.ndarray | None): A failing base frame (4, 4) just outside `k`, None when nothing failed.
        checks (int): How many bases were checked.
    """

    k: float
    failing: object
    checks: int


def directions(count: int = DIRECTIONS) -> np.ndarray:
    """The six pure directions first, then `count` spread evenly over the sphere (a Fibonacci lattice):
    (6 + count, 3) unit vectors of (forward, sideways, turn)."""
    i = np.arange(count) + 0.5
    z = 1.0 - 2.0 * i / count
    ring = np.sqrt(1.0 - z * z)
    angle = np.pi * (3.0 - np.sqrt(5.0)) * i
    spread = np.column_stack([ring * np.cos(angle), ring * np.sin(angle), z])
    return np.vstack([np.eye(3), -np.eye(3), spread])


def moved(frame_mm, forward_mm: float, sideways_mm: float, turn: float) -> np.ndarray:
    """The base frame moved in its own plane (along its x and y axes) and turned about its own z axis."""
    frame = np.asarray(frame_mm, dtype=float)
    c, s = np.cos(turn), np.sin(turn)
    local = np.array([[c, -s, 0.0, forward_mm], [s, c, 0.0, sideways_mm], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return frame @ local


def certify(frame_mm, check_many: Callable[[List[np.ndarray]], Sequence[bool]], *, sigma=SIGMA, count: int = DIRECTIONS,
            k_max: float = K_MAX, resolution: float = RESOLUTION) -> Tolerance:
    """The tolerance of a base: the largest k (up to `k_max`) at which every direction still passes.

    The planned base and every direction at `k_max` first; then the radius is bisected over the directions that failed,
    all at the same size at once. A direction that passes at a size has its own radius beyond it, so only the ones that
    fail there can hold the smallest radius and stay in. Taking the bases of one size together lets the check measure
    them pose by pose (`probe.ChainProbe.many`: one scene sync per pose, not per base).

    Args:
        frame_mm: The planned base frame (4, 4), translation in mm.
        check_many: base frames (mm) -> for each, True where the keyframes work at this base.
        sigma: One sigma of the drive's error (forward mm, sideways mm, turn radians).
        count: How many directions to look along.
        k_max: Look no further than this many sigmas.
        resolution: Bisect until the radius is known to this many sigmas.
    """
    frame = np.asarray(frame_mm, dtype=float)
    scale = np.asarray(sigma, dtype=float)

    def at(direction, k) -> np.ndarray:
        return moved(frame, *(k * direction * scale))

    looked = list(directions(count))
    planned, *passed = check_many([frame] + [at(direction, k_max) for direction in looked])
    checks = 1 + len(looked)
    if not planned:
        return Tolerance(0.0, frame, checks)
    looked = [direction for direction, ok in zip(looked, passed) if not ok]
    if not looked:
        return Tolerance(float(k_max), None, checks)
    low, high, failing = 0.0, float(k_max), at(looked[0], k_max)
    while high - low > resolution:
        middle = 0.5 * (low + high)
        passed = check_many([at(direction, middle) for direction in looked])
        checks += len(looked)
        failed = [direction for direction, ok in zip(looked, passed) if not ok]
        if failed:
            high, looked, failing = middle, failed, at(failed[0], middle)
        else:
            low = middle
    return Tolerance(low, failing, checks)


class Margin(NamedTuple):
    """The linear estimate of a base's tolerance (`estimate`).

    Attributes:
        k: In sigmas: how far the first limit is, along its own steepest direction. Below 0: it fails already (an
            overlap, too little clearance), and this far is the way out of it.
        key: That limit.
        room: Per limit, what is left until it fails (N,), in its own unit.
        slopes: Per limit, how its room changes per sigma of (forward, sideways, turn), (N, 3).
    """

    k: float
    key: object
    room: np.ndarray
    slopes: np.ndarray


class Raised(NamedTuple):
    """Where `raise_margin` ended: the base frame (4, 4) in mm, its estimate, and how many steps it took."""

    frame: np.ndarray
    margin: Margin
    steps: int


def estimate(frame_mm, measure: Callable[[List[np.ndarray]], Sequence[Optional[Mapping]]], *, sigma=SIGMA,
             far: float = np.inf) -> Optional[Margin]:
    """The linear estimate of a base's tolerance, from it and one base `PROBE` sigmas away per direction.

    Every limit i has room h_i left and slopes g_i per sigma. An error of k sigmas takes at most k |g_i| of it, so the
    limits hold up to k = min h_i / |g_i|.

    Args:
        frame_mm: The base frame (4, 4), translation in mm.
        measure: base frames -> for each, {limit: what is left until it fails} (below 0: failed), or None where the base
            cannot be measured (an arm cannot follow, off the ground).
        sigma: One sigma of the drive's error (forward mm, sideways mm, turn radians).
        far: What a limit listed at the base but not at a probe counts as there (at least its value at the base).

    Returns:
        Margin | None: None where the base, or both sides of a direction, cannot be measured.
    """
    frame, scale = np.asarray(frame_mm, dtype=float), np.asarray(sigma, dtype=float)

    def beside(axis: int, sign: float) -> np.ndarray:
        return moved(frame, *(sign * PROBE * np.eye(3)[axis] * scale))

    here, *ahead = measure([frame] + [beside(axis, 1.0) for axis in range(3)])
    if not here:
        return None
    sides = [(1.0, found) for found in ahead]
    blocked = [axis for axis in range(3) if ahead[axis] is None]
    if blocked:
        for axis, found in zip(blocked, measure([beside(axis, -1.0) for axis in blocked])):
            if found is None:
                return None
            sides[axis] = (-1.0, found)
    keys = list(here)
    room = np.array([here[key] for key in keys], dtype=float)
    slopes = np.array([[sign * (found.get(key, max(far, here[key])) - here[key]) / PROBE for sign, found in sides]
                       for key in keys], dtype=float)
    ratios = room / np.maximum(np.linalg.norm(slopes, axis=1), 1e-9)
    first = int(np.argmin(ratios))
    return Margin(float(ratios[first]), keys[first], room, slopes)


def raise_margin(frame_mm, measure, allowed: Callable[[np.ndarray], bool], *, aim: float, sigma=SIGMA,
                 far: float = np.inf, max_steps: int = 25, clear_within: Optional[int] = None,
                 stop: Callable[[], bool] = lambda: False,
                 on_step: Optional[Callable[[int, np.ndarray, Margin], None]] = None) -> Optional[Raised]:
    """Move a base until its estimated tolerance reaches `aim` sigmas, or as far up as it goes.

    One search from an overlap (below 0) over clear (0) to a base the drive may miss.

    Per step the linear program that puts the base deepest inside its limits, measured in sigmas,

        maximise k  subject to  h_i + g_i . delta >= k |g_i|  (every limit),  k <= aim,  |delta_j| <= radius

    (delta in sigmas: forward, sideways, turn). The step is kept when the estimate at the new base, with its own slopes,
    rose by `ACCEPT_RATIO` of what was promised; the radius doubles after a good step and halves after a poor or refused
    one. So the estimate at the end is never below the one at the start.

    Args:
        frame_mm: The base to start from (4, 4), mm.
        measure, sigma, far: As `estimate`.
        allowed: base frame -> may the base stand there? Asked before it is measured.
        aim: Where to stop, sigmas.
        max_steps: Kept steps at most.
        clear_within: Give up when the estimate is still below 0 after this many tried steps; None: go on as long as it
            rises.
        stop: Asked before each step; True ends with the base reached so far.
        on_step: Called after each kept step with (steps, frame, margin).

    Returns:
        Raised | None: None when the start cannot be measured.
    """
    scale = np.asarray(sigma, dtype=float)
    frame = np.asarray(frame_mm, dtype=float)
    here = estimate(frame, measure, sigma=sigma, far=far)
    if here is None:
        return None
    steps, tried, radius = 0, 0, RADIUS
    while here.k < aim and steps < max_steps and radius >= RADIUS_MIN and not stop():
        if clear_within is not None and here.k < 0.0 and tried >= clear_within:
            break
        tried += 1
        size = np.linalg.norm(here.slopes, axis=1)
        solved = linprog([MOVE_COST] * 6 + [-1.0], A_ub=np.hstack([-here.slopes, here.slopes, size[:, None]]),
                         b_ub=here.room, bounds=[(0.0, radius)] * 6 + [(None, aim)], method="highs")
        if not solved.success:
            break
        promised = float(solved.x[6]) - here.k
        if promised < MIN_GAIN:
            break
        trial = moved(frame, *((solved.x[:3] - solved.x[3:6]) * scale))
        there = estimate(trial, measure, sigma=sigma, far=far) if allowed(trial) else None
        ratio = (min(there.k, aim) - here.k) / promised if there is not None else -np.inf
        if ratio > ACCEPT_RATIO:
            frame, here, steps = trial, there, steps + 1
            if on_step is not None:
                on_step(steps, frame, here)
        if ratio > 0.75:
            radius = min(2.0 * radius, RADIUS_MAX)
        elif ratio < 0.25:
            radius *= 0.5
    return Raised(frame, here, steps)


def words(k: float, sigma=SIGMA, k_max: float = K_MAX) -> str:
    """A tolerance in sigmas and in the drive's own terms, e.g. "2.0 sigma (20 mm, or 3.0 deg turning in place)".

    Args:
        k: The tolerance in sigmas (`Tolerance.k`).
        sigma: One sigma (forward mm, sideways mm, turn radians).
        k_max: The cap the search used: at it, "at least".
    """
    forward, sideways, turn = (float(value) for value in sigma)
    along = (f"{k * forward:.0f} mm" if forward == sideways
             else f"{k * forward:.0f} mm forward, {k * sideways:.0f} mm sideways")
    head = f"at least {k:.1f} sigma" if k >= k_max else f"{k:.1f} sigma"
    return f"{head} ({along}, or {np.degrees(k * turn):.1f} deg turning in place)"
