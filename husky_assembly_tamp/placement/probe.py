"""One chain at other bases: its arms followed there, every distance measured, and what is left until it fails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from husky_assembly_tamp.placement.arms import Arm
from husky_assembly_tamp.placement.branch import SINGULAR_SIN, arm_jacobian_det, branch_change, follow_arm, set_base
from husky_assembly_tamp.placement.chain import Chain, Targets, nearest_key
from husky_assembly_tamp.placement.frame import frame_at, nudge_of, turn_centre

#: A base farther than this from the ground, in plan or in height, does not stand on it, mm.
OFF_GROUND_MM = 1.0


class Followed(NamedTuple):
    """`Trial.data`: the base frame (4, 4), mm, and role -> {joint name: radians} of the arms there."""

    frame: np.ndarray
    joints: Dict[str, Dict[str, float]]


@dataclass
class Trial:
    """What a `ChainProbe` found at one nudge.

    Attributes:
        allowed: The base may be used: inside the bounds, on the ground, home clear, every arm on its branch.
        why: Why not: "bound", "ground", "home", "reach" or "branch".
        detail: Words for the message, e.g. "the left arm's elbow at assembled (M2)".
        distances: (role, part, part) -> metres, signed (below 0: overlap), of every pair the base can change that
            is within the band, e.g. {("M1", "robots/cindy/left_ur_arm_forearm_link", "bars/B12"): -0.0031}.
        data: The base and the joints followed there: `Followed`, or what the probe's `poses` makes of them.
    """

    allowed: bool
    why: str = ""
    detail: str = ""
    distances: Dict[Tuple[str, str, str], float] = field(default_factory=dict)
    data: object = None

    def lowest(self, band: float) -> float:
        """The smallest distance, metres; `band` when no pair is near."""
        return min(self.distances.values(), default=band)

    def nearest(self) -> Optional[Tuple[str, str, str]]:
        """The (role, part, part) with the smallest distance, or None."""
        return nearest_key(self.distances)


def anywhere(point_mm):
    """No ground check: every point is on the ground (`ChainProbe`'s `snap`)."""
    return np.asarray(point_mm, dtype=float), None


def unchecked(_frame_mm) -> float:
    """No home check (`ChainProbe`'s `home_check`)."""
    return float("nan")


class ChainProbe:
    """One chain's poses at a nudged base.

    Each pose's joints come from Newton's method (`follow_arm`), always started from the chain's joints at the seed
    base, so a trial depends on `u` alone. Each pose's distances come from its own `World` (see the package): set up
    once, then only the robot's base and joints are set. `many` goes pose by pose through all its bases, so it sets each
    up once; asking for one base at a time may cost that each time. The bounds, the ground and the home check come
    first: a trial that fails them is refused before any IK.

    Attributes:
        seed_mm: The base the nudges start from, (4, 4) mm.
        band: Distances are listed up to this, metres. May be changed between trials.
        centre_mm, rho_m: The turn's centre and scale (`frame.turn_centre`).
    """

    def __init__(self, planner, arms: Sequence[Arm], roles: Sequence[str], targets: Targets,
                 worlds: Mapping[str, object], chain: Chain, seed_mm, *, depends: Callable[[str, str], bool],
                 band: float, snap: Callable = anywhere, home_check: Callable = unchecked, max_mm: float = np.inf,
                 max_deg: float = np.inf, branch_deg: float = 45.0, off_ground_mm: float = OFF_GROUND_MM,
                 names: Optional[Mapping[str, str]] = None, poses: Callable = Followed):
        """
        Args:
            planner, arms, roles, targets, worlds, depends: As `chain.chain_table`.
            chain: The chain to follow.
            seed_mm: The seed base frame (4, 4), mm.
            band: Distances are listed up to this, metres.
            snap: point_mm -> (ground point mm, normal), or (None, None) off the ground.
            home_check: frame -> None where the robot, arms at home, collides.
            max_mm, max_deg: How far the base may move and turn from the seed.
            branch_deg: How far any joint may get from the chain's at the seed, degrees.
            off_ground_mm: See `OFF_GROUND_MM`.
            names: Role -> its words in a refusal, e.g. {"M2": "assembled (M2)"}; None: the role.
            poses: (base frame, role -> joints) -> `Trial.data`, where the caller wants more than `Followed`.
        """
        self._arms, self._roles, self._targets, self._worlds = tuple(arms), tuple(roles), targets, worlds
        self.seed_mm = np.asarray(seed_mm, dtype=float)
        self._snap, self._home, self._depends = snap, home_check, depends
        self.band, self.max_mm, self.max_deg = float(band), float(max_mm), float(max_deg)
        self._branch, self._off_ground_mm = float(np.radians(branch_deg)), float(off_ground_mm)
        self._names, self._poses = dict(names or {}), poses
        self.centre_mm, self.rho_m = turn_centre(
            self.seed_mm, [np.asarray(targets[role][arm.name].point, dtype=float) * 1000.0
                           for role in self._roles for arm in self._arms])
        self._seeds = {(role, arm.name): [float(chain.joints[role][name]) for name in arm.joints]
                       for role in self._roles for arm in self._arms}
        self._dets = {(role, arm.name): arm_jacobian_det(planner.client, arm.joints, arm.end_link,
                                                         self._seeds[role, arm.name])
                      for role in self._roles for arm in self._arms}

    def frame(self, u) -> np.ndarray:
        """The base frame of a nudge, (4, 4) mm."""
        return frame_at(self.seed_mm, u, self.centre_mm, self.rho_m)

    def moved(self, u) -> Tuple[float, float]:
        """(mm the base origin moved, degrees it turned) from the seed."""
        frame = self.frame(u)
        return float(np.linalg.norm(frame[:3, 3] - self.seed_mm[:3, 3])), float(np.degrees(u[2] / self.rho_m))

    def __call__(self, u) -> Trial:
        return self.many([u])[0]

    def at(self, frames) -> List[Trial]:
        """The trials at base frames in the seed's plane, (4, 4) mm: e.g. where the drive put the robot."""
        return self.many([nudge_of(self.seed_mm, frame, self.centre_mm, self.rho_m) for frame in frames])

    def many(self, points) -> List[Trial]:
        """The trials at many nudges, as one call each would give, measured pose by pose (each world set up once)."""
        frames = [self.frame(u) for u in points]
        trials: List[Optional[Trial]] = [self._refused(u, frame) for u, frame in zip(points, frames)]
        joints: List[Dict[str, Dict[str, float]]] = [{} for _ in frames]
        found: List[Dict[Tuple[str, str, str], float]] = [{} for _ in frames]
        for role in self._roles:
            for i, frame in enumerate(frames):
                if trials[i] is not None:
                    continue
                followed, trials[i] = self._follow(role, frame)
                if trials[i] is not None:
                    continue
                joints[i][role] = followed
                for (a, b), distance in self._worlds[role].distances(frame, followed, self.band).items():
                    if self._depends(a, b):
                        found[i][(role, a, b)] = float(distance)
        return [trial or Trial(True, distances=found[i], data=self._poses(frames[i], joints[i]))
                for i, trial in enumerate(trials)]

    def limits(self, frames, need: float, home: Callable) -> List[Optional[Dict[tuple, float]]]:
        """What is left at each base until the chain fails there: `tolerance.raise_margin`'s `measure`.

        The limits `tolerance.certify` finds by trying: every listed pair down to `need`, the arms at home down to
        contact, and what ends an arm's branch: the elbow straight (or folded) and wrist 2 near its singular pose
        (`SINGULAR_SIN`), and the joint limits. Not among them: the shoulder's singular pose.

        Args:
            frames: Base frames (4, 4), mm, in the seed's plane.
            need: The clearance every pair keeps, metres.
            home: base frame -> {(part, part): signed metres} with the arms at home.

        Returns:
            list: Per base {(role, part, part) or (role, joint, what): room, metres or radians (the elbow: in its
            cosine, which the arm's reach follows evenly)}, below 0 where it fails; None where the base is refused.
        """
        found: List[Optional[Dict[tuple, float]]] = []
        for trial, frame in zip(self.at(frames), frames):
            if not trial.allowed:
                found.append(None)
                continue
            rooms = {key: distance - need for key, distance in trial.distances.items()}
            rooms.update({("home", *pair): distance for pair, distance in home(frame).items()})
            for role, joints in trial.data.joints.items():
                for arm in self._arms:
                    values = [joints[name] for name in arm.joints]
                    rooms[(role, arm.joints[2], "straight or folded")] = float(
                        np.sqrt(1.0 - SINGULAR_SIN ** 2) - abs(np.cos(values[2])))
                    rooms[(role, arm.joints[4], "singular")] = float(
                        np.arcsin(min(1.0, abs(np.sin(values[4])))) - np.arcsin(SINGULAR_SIN))
                    for name, value, low, high in zip(arm.joints, values, arm.lower, arm.upper):
                        rooms[(role, name, "lower limit")] = value - low
                        rooms[(role, name, "upper limit")] = high - value
            found.append(rooms)
        return found

    def _refused(self, u, frame) -> Optional[Trial]:
        """Why a base is refused before any IK (the bounds, the ground, the arms at home), or None."""
        moved_mm, turned_deg = self.moved(u)
        if moved_mm > self.max_mm or abs(turned_deg) > self.max_deg:
            return Trial(False, "bound")
        # ? In height too: this base keeps the seed's plane instead of following the ground.
        ground, _normal = self._snap(frame[:3, 3])
        off = None if ground is None else float(np.linalg.norm(np.asarray(ground, dtype=float) - frame[:3, 3]))
        if off is None or off > self._off_ground_mm:
            return Trial(False, "ground")
        if self._home(frame) is None:
            return Trial(False, "home")
        return None

    def _follow(self, role: str, frame) -> Tuple[Dict[str, float], Optional[Trial]]:
        """The arms' joints on their targets at a pose and base, on the chain's branch; else ({}, why refused)."""
        client = self._worlds[role].ready(self.band)
        set_base(client, frame)  # ? where Newton's method needs it
        word = self._names.get(role, role)
        joints: Dict[str, float] = {}
        for arm in self._arms:
            whose = f"the {arm.name} arm" if len(self._arms) > 1 else "the arm"
            seed = self._seeds[role, arm.name]
            followed = follow_arm(client, arm.joints, arm.end_link, seed, self._targets[role][arm.name])
            if followed is None:
                return {}, Trial(False, "reach", f"{whose} at {word}")
            values, det = followed
            change = branch_change(values, seed, arm.lower, arm.upper, self._branch, det, self._dets[role, arm.name])
            if change:
                return {}, Trial(False, "branch", f"{whose}'s {change} at {word}")
            joints.update(zip(arm.joints, (float(value) for value in values)))
        return joints, None
