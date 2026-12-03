"""The solve at one base: every chain, the clearest first, the base moved for it, and how far it may then be missed."""

from __future__ import annotations

from typing import Callable, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from husky_assembly_tamp.placement import tolerance
from husky_assembly_tamp.placement.chain import Chain, ChainTable
from husky_assembly_tamp.placement.probe import ChainProbe, Trial

#: How many chains `solve_ranked` follows at one base, most clearance first, before it declines the base.
RANKED_TRIES = 6


def gap_words(distance: float) -> str:
    """A signed distance (metres) in words: "3.1 mm deep" or "0.4 mm apart"."""
    return f"{-1000.0 * distance:.1f} mm deep" if distance < 0.0 else f"{1000.0 * distance:.1f} mm apart"


class Moved(NamedTuple):
    """Where `move_base` ended.

    Attributes:
        frame: The base frame (4, 4), mm; the start when it could not be moved.
        trial: The chain there, None when it is not clear.
        margin: The estimate there (`tolerance.Margin`), None when the base cannot be moved from the start.
        steps: Kept steps.
    """

    frame: np.ndarray
    trial: Optional[Trial]
    margin: Optional[tolerance.Margin]
    steps: int


def move_base(probe: ChainProbe, *, need: float, home: Callable, allowed: Callable[[np.ndarray], bool], aim: float,
              sigma=tolerance.SIGMA, **options) -> Moved:
    """Move a chain's base out of its overlaps and on to where the drive may miss it by more: the one nudge.

    Args:
        probe: The chain at the base to start from, with its bounds. Its band: beyond what the drive's error and one
            step can close.
        need: The clearance every pair keeps, metres.
        home: As `ChainProbe.limits`.
        allowed: base frame -> may the base stand there? (e.g. it has a way out)
        aim, sigma, options: As `tolerance.raise_margin` (`max_steps`, `clear_within`, `stop`, `on_step`).
    """
    raised = tolerance.raise_margin(probe.seed_mm, lambda frames: probe.limits(frames, need, home), allowed, aim=aim,
                                    sigma=sigma, far=probe.band - need, **options)
    if raised is None:
        return Moved(probe.seed_mm, None, None, 0)
    trial = probe.at([raised.frame])[0] if raised.margin.k >= 0.0 else None
    if trial is not None and (not trial.allowed or trial.lowest(probe.band) < need):
        trial = None
    return Moved(raised.frame, trial, raised.margin, raised.steps)


def certify(probe: ChainProbe, need: float, sigma=tolerance.SIGMA) -> Tuple[tolerance.Tolerance, Optional[Trial]]:
    """How far the drive may miss a chain's base (`tolerance.certify`).

    Everywhere within it the chain can be followed on its branches, every pair keeps `need`, and the arms at home are
    clear.

    Args:
        probe: The chain at that base, without bounds.
        need: The clearance every pair keeps, metres.
        sigma: One sigma of the drive's error (forward mm, sideways mm, turn radians).

    Returns:
        tuple: (the tolerance, the trial at its failing base, None when nothing failed).
    """
    failed = {}

    def check_many(frames) -> list:
        trials = probe.at(frames)
        passed = [trial.allowed and trial.lowest(probe.band) >= need for trial in trials]
        failed.update((frame.tobytes(), trial) for frame, trial, ok in zip(frames, trials, passed) if not ok)
        return passed

    result = tolerance.certify(probe.seed_mm, check_many, sigma=sigma)
    return result, None if result.failing is None else failed[result.failing.tobytes()]


def full_check(planner, states: Mapping[str, object]) -> Tuple[str, str]:
    """compas_fab's full collision check of a chain's poses (CC.1 to CC.5), before they are kept.

    The chain is chosen and moved on the worlds' distances alone; this is the one check of the joints that are saved
    with the planner's own collision check, so a pose the two would judge differently is never kept.

    Args:
        planner: The planner.
        states: Role -> the pose's compas_fab state, in order.

    Returns:
        tuple: ("", "") when every pose passes; else (the first role that fails, why).
    """
    for role, state in states.items():
        try:
            planner.check_collision(state, options={"full_report": False, "verbose": False})
        except Exception as exc:  # noqa: BLE001 -- compas_fab's CollisionCheckError, or a check that cannot run
            return role, str(exc) or type(exc).__name__
    return "", ""


class Ranked(NamedTuple):
    """What `solve_ranked` found.

    Attributes:
        trial: The chain at the base to keep, or None.
        frame: That base (4, 4), mm, or None.
        why: "" on success, else: "tight" or "refused" (`keep` said so of a clear chain; "refused" also when one could
            not be followed), "close" (no chain keeps the clearance, nor reached it by moving), "collides", "reach" (no
            chain: an arm cannot reach a target, or no branch at the first pose carries through) or "fixed" (something
            overlaps that the base cannot change).
    """

    trial: Optional[Trial]
    frame: Optional[np.ndarray]
    why: str


def solve_ranked(table: ChainTable, base_mm, *, need: float, band: float, follow: Callable[[Chain], Trial],
                 keep: Callable[[Trial, int], str] = lambda trial, rank: "",
                 move: Optional[Callable[[Chain], Moved]] = None, overlap: float = 0.0, tries: int = RANKED_TRIES,
                 short: Callable[[str], str] = str, names: Optional[Mapping[str, str]] = None,
                 caught: Callable[[Exception], None] = lambda exc: None,
                 log: Callable[[str], None] = print) -> Ranked:
    """The chain to keep at a base, every IK branch looked at.

    1. The chains best first, by the smallest distance along each; up to `tries`.
    2. Each is followed from ssik's joints onto its targets (`follow`), so the joints are exact in PyBullet. It must
       stay on its branches and keep `need`.
    3. The base moves for it (`move`): out of an overlap of up to `overlap` when no chain is clear, and on to a larger
       margin.
    4. It is kept when the caller's last checks pass (`keep`); else the chain at the unmoved base, then the next chain.

    Args:
        table: The chains at the base (`chain.chain_table`).
        base_mm: The base frame (4, 4), mm.
        need: The clearance every pair keeps, metres.
        band: What `table` was measured up to, metres.
        follow: chain -> its trial at this base, unbounded.
        keep: (trial, the chain's place from 1) -> "" to keep it, else "tight" or "refused". It says why itself.
        move: chain -> the base moved for it (`move_base`); None: the base stays.
        overlap: How deep a chain may overlap and still be moved, metres.
        tries: How many chains are followed, clearest first, before the base is declined.
        short: part -> its name in the lines.
        names: Role -> its words in the lines; None: the role.
        caught: Told when moving the base of a clear chain raised; that chain is kept where it is.
        log: Where the lines go.
    """
    names = names or {}
    if table.fixed:
        pairs = ", ".join(sorted({f"{short(a)} <-> {short(b)}" for _role, a, b in table.fixed}))
        log(f"[x] {pairs} overlap with the tools at their targets: no IK branch or base changes that.")
        return Ranked(None, None, "fixed")
    chains = sorted(table.chains, key=lambda chain: -chain.lowest(band))
    if not chains:
        log("[x] no chain of IK branches here: an arm cannot reach a target, or no branch at the first pose carries "
            "through the others.")
        return Ranked(None, None, "reach")
    overlap = overlap if move is not None else 0.0
    said = set()
    for rank, chain in enumerate(chains[:tries], start=1):
        low = chain.lowest(band)
        if low < -overlap:
            role, a, b = chain.nearest()
            log(f"[x] every remaining chain of IK branches overlaps something; the best is {gap_words(low)} "
                f"({short(a)} <-> {short(b)}, {names.get(role, role)}).")
            break
        here = None
        if low >= 0.0:
            here = follow(chain)
            if not here.allowed:
                if low >= need:
                    said.add("refused")
                log(f"chain {rank} ({gap_words(low)}): {here.detail or here.why}; trying the next.")
                continue
            chain = Chain(here.data.joints, here.distances)  # ? the move begins on exactly the joints that were checked
        clear = here is not None and here.lowest(band) >= need
        log(f"chain {rank} of {len(chains)}: {gap_words(low if here is None else here.lowest(band))} along the chain.")
        found = [(here, np.asarray(base_mm, dtype=float))] if clear else []
        if move is not None:
            try:
                moved = move(chain)
                if moved.trial is not None:
                    found.insert(0, (moved.trial, moved.frame))
            except Exception as exc:  # noqa: BLE001 -- never lose a clear chain to the move
                if not clear:
                    raise
                caught(exc)
                log(f"the base could not be moved ({type(exc).__name__}: {exc}); it stays.")
        for trial, frame in found:
            why = keep(trial, rank)
            if not why:
                return Ranked(trial, frame, "")
            said.add(why)
        if low < need:
            break  # ? the clearest chain that is not clear got its move; the later ones are closer still
    why = next((word for word in ("tight", "refused") if word in said), "")
    return Ranked(None, None, why or ("close" if chains[0].lowest(band) >= 0.0 else "collides"))
