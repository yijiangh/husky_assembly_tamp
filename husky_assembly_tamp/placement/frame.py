"""A base nudged in its own ground plane: `u` = (dx, dy, rho * d_alpha) in metres, and the frame it gives.

numpy only.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def turn_centre(seed_mm, targets_mm) -> Tuple[np.ndarray, float]:
    """Where the base turns about, and the scale of a turn: the targets' centroid in the seed's plane.

    Turning about the targets instead of the base origin keeps a turn from looking like a sideways shift to the
    optimiser. Scaled by the targets' RMS distance from the centroid, one unit of turn moves them about as far as
    one unit of shift.

    Args:
        seed_mm: The seed base frame (4, 4), mm.
        targets_mm: The flange targets, (N, 3) world points in mm.

    Returns:
        tuple: (centre (2,) in mm in the seed's own x, y; the RMS radius in metres, at least 0.1).
    """
    seed = np.asarray(seed_mm, dtype=float)
    points = np.asarray(targets_mm, dtype=float).reshape(-1, 3)
    local = (np.linalg.inv(seed) @ np.c_[points, np.ones(len(points))].T).T[:, :2]
    centre = local.mean(axis=0)
    rho = float(np.sqrt(np.mean(np.sum((local - centre) ** 2, axis=1)))) / 1000.0
    return centre, max(rho, 0.1)


def frame_at(seed_mm, u, centre_mm, rho_m: float) -> np.ndarray:
    """The base frame nudged by `u` from the seed: the one place the nudge is turned into a frame.

    Args:
        seed_mm: The seed base frame (4, 4), mm; its z axis is the ground normal.
        u: (dx, dy, rho * d_alpha) in metres: the shift along the seed's own x and y, and the turn about the vertical
            through `centre_mm`, as the distance it moves a point `rho_m` away.
        centre_mm: The turn's centre, (2,) mm in the seed's own x, y (`turn_centre`).
        rho_m: The turn's scale, metres.

    Returns:
        np.ndarray: (4, 4) base frame, mm, in the seed's plane.
    """
    dx, dy, arc = (float(value) for value in u)
    angle = arc / float(rho_m)
    cos, sin = np.cos(angle), np.sin(angle)
    centre = np.asarray(centre_mm, dtype=float)[:2]
    turn = np.eye(4)
    turn[:2, :2] = [[cos, -sin], [sin, cos]]
    turn[:2, 3] = centre - turn[:2, :2] @ centre
    shift = np.eye(4)
    shift[:2, 3] = (1000.0 * dx, 1000.0 * dy)
    return np.asarray(seed_mm, dtype=float) @ shift @ turn


def nudge_of(seed_mm, frame_mm, centre_mm, rho_m: float) -> np.ndarray:
    """The nudge `u` that `frame_at` turns into `frame_mm`: its inverse, for a frame in the seed's plane.

    Args:
        seed_mm, centre_mm, rho_m: As `frame_at`.
        frame_mm: A base frame (4, 4), mm, moved in the seed's plane and turned about its normal.

    Returns:
        np.ndarray: (dx, dy, rho * d_alpha) in metres.
    """
    local = np.linalg.solve(np.asarray(seed_mm, dtype=float), np.asarray(frame_mm, dtype=float))
    angle = float(np.arctan2(local[1, 0], local[0, 0]))
    centre = np.asarray(centre_mm, dtype=float)[:2]
    # frame_at's local transform is shift @ turn: rotation R, translation shift + centre - R centre.
    shift = local[:2, 3] - (centre - local[:2, :2] @ centre)
    return np.array([shift[0] / 1000.0, shift[1] / 1000.0, angle * float(rho_m)])
