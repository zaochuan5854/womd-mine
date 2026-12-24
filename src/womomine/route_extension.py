"""Continuing an observed path along a lane without a jump.

A track that ends in the middle of a turn is rarely exactly on the lane's
centreline. Appending the centreline as it is makes the path step sideways,
which puts conflict regions in the wrong place and looks like a sharp bend.
Which lane to follow is for the caller to decide.
"""

from __future__ import annotations

import numpy as np


def extend_along(
    observed: np.ndarray, heading: float, centreline: np.ndarray, length_m: float
) -> np.ndarray:
    """``observed`` (P, 2) continued for ``length_m`` metres along ``centreline`` (Q, 2).

    The added part starts at the last observed position in direction
    ``heading`` (radians; the vehicle's own, not that of the last two points)
    and approaches the centreline gradually: the sideways distance is a smooth
    function of the distance travelled along the lane and reaches zero with no
    sideways movement left. It never runs backwards and never turns more
    sharply than a vehicle can. Past the end of ``centreline`` it goes straight
    on. The observed points are returned unchanged at the front.
    """
    raise NotImplementedError
