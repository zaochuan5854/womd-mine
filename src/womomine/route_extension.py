"""Continuing an observed path along a lane without a jump.

A track that ends in the middle of a turn is rarely exactly on the lane's
centreline. Appending the centreline as it is makes the path step sideways,
which puts conflict regions in the wrong place and looks like a sharp bend.
Which lane to follow is for the caller to decide.

The continuation is driven rather than fitted: a vehicle starts at the last
position with its own heading and is steered along the lane. At every step it
turns towards the lane's direction a little ahead, corrected by an angle that
grows with its sideways distance, and never more sharply than a vehicle can.
Unlike a curve fitted in lane coordinates this has no singular case on the
inside of a tight bend, at a kink of the map, or at a large angle to the lane,
and the added length is exactly the requested one.
"""

from __future__ import annotations

import numpy as np

from womomine import kernels

# Tightest path of a vehicle's centre.
MAX_CURVATURE = 1.0 / 4.0

# Distances over which the sideways offset and the heading error fade. Chosen
# on development shards by hiding the future of vehicles and comparing the
# continuation with where they went 5, 10 and 20 m later: drivers return to
# the centreline slowly.
APPROACH_M = 12.0
RESPONSE_M = 3.0

# A vehicle at a larger angle, or further away, is not following this lane.
MAX_HEADING_DIFF_RAD = np.deg2rad(90.0)
MAX_LATERAL_OFFSET_M = 8.0

STEP_M = 0.5
KEEP_EVERY = 2  # points of the result are 1 m apart
CHORD_M = 1.0  # half length of the chord that gives the lane's direction


def straight_on(observed: np.ndarray, heading: float, length_m: float) -> np.ndarray:
    """``observed`` (P, 2) continued straight in direction ``heading`` for ``length_m``."""
    obs = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    if len(obs) == 0 or not length_m > 0.0 or not np.isfinite(heading):
        return obs.copy()
    n = max(1, int(np.ceil(length_m / (STEP_M * KEEP_EVERY))))
    along = np.linspace(0.0, float(length_m), n + 1)[1:]
    return np.vstack([obs, obs[-1] + along[:, None] * [np.cos(heading), np.sin(heading)]])


def extend_along(
    observed: np.ndarray, heading: float, centreline: np.ndarray, length_m: float
) -> np.ndarray:
    """``observed`` (P, 2) continued for ``length_m`` metres along ``centreline`` (Q, 2).

    The added part starts at the last observed position in direction
    ``heading`` (radians; the vehicle's own, not that of the last two points)
    and approaches the centreline gradually. It never turns more sharply than
    a vehicle can. Past the end of ``centreline`` it goes straight on, and so
    it does from the start when the vehicle is not travelling along this lane
    (beside or across it). The observed points are returned unchanged at the
    front.
    """
    obs = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    if len(obs) == 0 or not length_m > 0.0 or not np.isfinite(heading):
        return obs.copy()
    lane = np.asarray(centreline, dtype=np.float64).reshape(-1, 2)
    lane = lane[np.isfinite(lane).all(axis=1)]
    if len(lane) >= 2:
        lane = lane[np.r_[True, np.linalg.norm(np.diff(lane, axis=0), axis=1) > 1e-6]]
    if len(lane) < 2:
        return straight_on(obs, heading, length_m)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(lane, axis=0), axis=1))]
    s, distance = kernels.polyline_project(lane, obs[-1])
    angle = heading - kernels.lane_heading_at(lane, cum, s, CHORD_M)
    if distance > MAX_LATERAL_OFFSET_M or np.cos(angle) < np.cos(MAX_HEADING_DIFF_RAD):
        return straight_on(obs, heading, length_m)
    n = max(1, int(np.ceil(length_m / (STEP_M * KEEP_EVERY)))) * KEEP_EVERY
    driven = kernels.steer_along(
        lane,
        cum,
        s,
        obs[-1, 0],
        obs[-1, 1],
        float(heading),
        n,
        float(length_m) / n,
        APPROACH_M,
        RESPONSE_M,
        MAX_CURVATURE,
        CHORD_M,
    )
    return np.vstack([obs, driven[KEEP_EVERY - 1 :: KEEP_EVERY]])
