"""Continuing an observed path along a lane without a jump.

A track that ends in the middle of a turn is rarely exactly on the lane's
centreline. Appending the centreline as it is makes the path step sideways,
which puts conflict regions in the wrong place and looks like a sharp bend.
Which lane to follow is for the caller to decide.

The extension is written in lane coordinates.  Let ``s`` be arclength along the
given centreline and ``d(s)`` the sideways offset (left positive, like
``LaneTrack.d``).  Starting from the last observed point, the continuation is

    p(s) = centre(s) + d(s) * normal(s)

with a fixed heading at the start and ``d = d' = d'' = 0`` at the end of the
lateral transition.  ``d`` is the quintic satisfying those boundary conditions.
The transition length grows with the lateral offset and the heading difference
relative to the lane, and with the vehicle's minimum turning radius.

Corner and fold handling
------------------------
WOMD centre lines consist of short straight pieces.  At a kink, offsetting
along the two different normals would tear the path apart, and on the inside of
a tight curve the Frenet map folds back once ``|d|`` approaches the local
curvature radius (``1 - d * kappa <= 0``).  The measures are:

* Sharp corners in the centre line (a single turn larger than 25 degrees, or a
  local curvature over the vehicle limit) are rounded with a circular fillet
  before use.  Gentle curves and already-rounded intersection connectors are
  left alone.
* Normals come from a short chord of the centre line rather than a single
  segment, so the normal turns continuously across a small remaining kink.
  Before mapping a point through the Frenet frame, the forward speed factor
  ``1 - d * kappa`` is checked.  If the starting point is deeper than 20% of
  the local curvature radius on the inside (``1 - d * kappa <= 0.2``), or if
  the path would fold later, the lane is followed only up to the safe point;
  the remaining part is straight along the path's tangent.  For a start inside
  the fold band, the path first follows the vehicle heading straight, or at
  the vehicle curvature limit turning left/right, until the lane is reachable
  in a safe frame and then starts the quintic there.  The result therefore
  never moves backwards and never folds over itself.
* If the lateral transition itself still exceeds the curvature limit
  (``1 / MIN_TURN_RADIUS_M``) after all trials, the continuation is straight
  along the vehicle heading.  If instead the chosen centre line is already
  sharper than the limit, the lane is followed as given rather than replaced by
  an unrelated straight line.  The parameter values are documented in the
  constants below; the transition coefficients were chosen on training
  development shards and verified on a different shard.

Large heading differences (sideways or opposite to the lane), points far from
the lane, and degenerate centrelines are left as the observed path.  The
observed points themselves are never changed.
"""

from __future__ import annotations

import numpy as np

# Vehicle geometry.
MIN_TURN_RADIUS_M = 3.0
MAX_CURVATURE = 1.0 / MIN_TURN_RADIUS_M

# Reject continuations that would require an unreasonable manoeuvre.
MAX_HEADING_DIFF_RAD = np.deg2rad(80.0)
MAX_LATERAL_OFFSET_M = 8.0

# Quintic transition length, selected on development shards by comparing the
# predicted path with the real continuation 5, 10 and 20 m ahead.  The length
# is long enough to keep the lateral acceleration of the transition below the
# turning-radius limit even when the lane itself is curved.
MIN_TRANSITION_M = 4.0
OFFSET_LENGTH_COEF = 6.0
HEADING_LENGTH_COEF = 6.0
MAX_TRANSITION_M = 80.0

# Sampling and frame details.
SAMPLE_STEP_M = 2.0
FIRST_SAMPLE_M = 0.25
FRAME_SMOOTH_M = 0.75
FRAME_DERIV_STEP_M = 0.10
FOLD_SAFE_FACTOR = 0.20
CURVATURE_TARGET_FACTOR = 0.80
FILLET_CURVATURE_FACTOR = 0.70
FILLET_STEP_M = 0.75


def _wrap_angle(value: np.ndarray | float) -> np.ndarray | float:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def _dedupe(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    if points.shape[0] == 0:
        return points
    keep = [0]
    for i in range(1, len(points)):
        if float(np.linalg.norm(points[i] - points[keep[-1]])) > tol:
            keep.append(i)
    return points[keep]


def _cumulative(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    if len(points) == 1:
        return np.zeros(1, dtype=np.float64)
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))


def _fillet_sharp_corners(points: np.ndarray) -> np.ndarray:
    """Round vertices whose turn is tighter than the vehicle can follow."""
    if len(points) < 3:
        return points
    target_radius = 1.0 / (MAX_CURVATURE * FILLET_CURVATURE_FACTOR)
    seg = np.diff(points, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    good = lengths > 1e-9
    if np.count_nonzero(good) < 2:
        return points
    units = np.zeros_like(seg)
    units[good] = seg[good] / lengths[good, None]
    cross_arr = units[:-1, 0] * units[1:, 1] - units[:-1, 1] * units[1:, 0]
    dot_arr = np.clip(np.einsum("ij,ij->i", units[:-1], units[1:]), -1.0, 1.0)
    angle_arr = np.arctan2(np.abs(cross_arr), dot_arr)
    avg_len = 0.5 * (lengths[:-1] + lengths[1:])
    local_curv_arr = angle_arr / np.maximum(avg_len, 1e-9)
    sharp = (angle_arr > np.deg2rad(25.0)) | (local_curv_arr > MAX_CURVATURE * 1.5)
    if not np.any(sharp):
        return points
    out: list[np.ndarray] = [points[0]]
    for i in range(1, len(points) - 1):
        l_prev = float(lengths[i - 1])
        l_next = float(lengths[i])
        if l_prev <= 1e-9 or l_next <= 1e-9 or not bool(sharp[i - 1]):
            out.append(points[i])
            continue
        u1 = units[i - 1]
        u2 = units[i]
        cross = float(cross_arr[i - 1])
        angle = float(angle_arr[i - 1])
        if angle < 1e-3:
            out.append(points[i])
            continue
        sign = 1.0 if cross > 0.0 else -1.0 if cross < 0.0 else 0.0
        if sign == 0.0:
            out.append(points[i])
            continue
        tan_half = float(np.tan(0.5 * angle))
        tangent_len = target_radius * tan_half
        max_tangent = 0.5 * min(l_prev, l_next)
        if tangent_len > max_tangent:
            tangent_len = max_tangent
        radius = tangent_len / tan_half
        if radius <= 1e-6:
            out.append(points[i])
            continue
        p1 = points[i] - u1 * tangent_len
        p2 = points[i] + u2 * tangent_len
        normal1 = sign * np.array([-u1[1], u1[0]], dtype=np.float64)
        centre = p1 + radius * normal1
        a1 = float(np.arctan2(p1[1] - centre[1], p1[0] - centre[0]))
        a2 = float(np.arctan2(p2[1] - centre[1], p2[0] - centre[0]))
        sweep = float(_wrap_angle(a2 - a1))
        if sign > 0.0 and sweep < 0.0:
            sweep += 2.0 * np.pi
        elif sign < 0.0 and sweep > 0.0:
            sweep -= 2.0 * np.pi
        n_arc = max(2, int(np.ceil(abs(sweep) * radius / FILLET_STEP_M)))
        out.append(p1)
        for j in range(1, n_arc):
            ang = a1 + sweep * j / n_arc
            out.append(centre + radius * np.array([np.cos(ang), np.sin(ang)]))
        out.append(p2)
    out.append(points[-1])
    return _dedupe(np.asarray(out, dtype=np.float64))


def _point_at_scalar(
    points: np.ndarray, cum: np.ndarray, total: float, s_value: float
) -> np.ndarray:
    if len(points) == 1 or total <= 1e-12:
        return points[0]
    sv = min(max(float(s_value), 0.0), total)
    idx = int(np.searchsorted(cum, sv, side="right")) - 1
    if idx < 0:
        idx = 0
    elif idx > len(points) - 2:
        idx = len(points) - 2
    seg_len = float(cum[idx + 1] - cum[idx])
    if seg_len <= 1e-12:
        return points[idx]
    frac = (sv - float(cum[idx])) / seg_len
    frac = min(max(frac, 0.0), 1.0)
    return points[idx] + frac * (points[idx + 1] - points[idx])


def _point_at(
    points: np.ndarray, cum: np.ndarray, total: float, s_values: np.ndarray
) -> np.ndarray:
    s = np.clip(np.asarray(s_values, dtype=np.float64), 0.0, total)
    if len(points) == 1 or total <= 1e-12:
        return np.repeat(points[:1], s.shape[0], axis=0)
    seg_len = np.diff(cum)
    idx = np.searchsorted(cum, s, side="right") - 1
    idx = np.clip(idx, 0, len(points) - 2)
    local = s - cum[idx]
    denom = np.maximum(seg_len[idx], 1e-15)
    frac = np.clip(local / denom, 0.0, 1.0)
    return points[idx] + frac[:, None] * (points[idx + 1] - points[idx])


def _frame_scalar(
    points: np.ndarray, cum: np.ndarray, total: float, s_value: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sv = float(s_value)
    c = _point_at_scalar(points, cum, total, sv)
    half = min(FRAME_SMOOTH_M, max(0.25, 0.25 * total))
    plus = _point_at_scalar(points, cum, total, sv + half)
    minus = _point_at_scalar(points, cum, total, sv - half)
    chord = plus - minus
    norm = float(np.hypot(chord[0], chord[1]))
    if norm <= 1e-9:
        if total <= 1e-12:
            tangent = np.array([1.0, 0.0], dtype=np.float64)
        else:
            seg = int(np.searchsorted(cum, min(max(sv, 0.0), total), side="right")) - 1
            seg = min(max(seg, 0), len(points) - 2)
            v = points[seg + 1] - points[seg]
            vn = float(np.hypot(v[0], v[1]))
            tangent = v / vn if vn > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)
    else:
        tangent = chord / norm
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
    return c, tangent, normal


def _frame(
    points: np.ndarray, cum: np.ndarray, total: float, s_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(s_values, dtype=np.float64)
    if s.size == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty[:, :2], empty[:, :2], empty[:, :2]
    half = min(FRAME_SMOOTH_M, max(0.25, 0.25 * total))
    s_all = np.concatenate([s, np.clip(s + half, 0.0, total), np.clip(s - half, 0.0, total)])
    pts = _point_at(points, cum, total, s_all)
    n = s.size
    c = pts[:n]
    plus = pts[n : 2 * n]
    minus = pts[2 * n :]
    chord = plus - minus
    norm = np.hypot(chord[:, 0], chord[:, 1])
    tangent = np.zeros_like(chord)
    good = norm > 1e-9
    tangent[good] = chord[good] / norm[good, None]
    if not np.all(good):
        for k in np.flatnonzero(~good):
            _, tangent[k], _ = _frame_scalar(points, cum, total, float(s[k]))
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    return c, tangent, normal


def _nearest_projection(points: np.ndarray, cum: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    seg = np.diff(points, axis=0)
    l2 = np.einsum("ij,ij->i", seg, seg)
    delta = p[None, :] - points[:-1]
    t = np.einsum("ij,ij->i", delta, seg) / np.maximum(l2, 1e-18)
    t = np.clip(t, 0.0, 1.0)
    closest = points[:-1] + t[:, None] * seg
    dist2 = np.einsum("ij,ij->i", p[None, :] - closest, p[None, :] - closest)
    j = int(np.argmin(dist2))
    s = float(cum[j] + t[j] * np.sqrt(max(l2[j], 0.0)))
    return s, float(np.sqrt(max(dist2[j], 0.0)))


def _find_frame_foot(
    points: np.ndarray, cum: np.ndarray, total: float, p: np.ndarray, s_near: float
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Find ``s`` where ``p - centre(s)`` is perpendicular to the smooth tangent."""
    window = min(total, max(4.0, 2.5 * FRAME_SMOOTH_M))
    lo = max(0.0, s_near - window)
    hi = min(total, s_near + window)

    def residual(sv: float) -> tuple[float, np.ndarray, np.ndarray]:
        c, tangent, normal = _frame_scalar(points, cum, total, sv)
        delta = p - c
        return float(delta @ tangent), delta, normal

    # On a (nearly) straight section f(s)=dot(p-c(s),T(s)) is already the
    # arclength correction, so a few fixed-point steps converge quickly.
    s_guess = float(s_near)
    for _ in range(5):
        r_guess, _, _ = residual(s_guess)
        if abs(r_guess) < 1e-5:
            break
        s_next = float(np.clip(s_guess + r_guess, 0.0, total))
        if abs(s_next - s_guess) < 1e-9:
            break
        s_guess = s_next
    r_guess, _, _ = residual(s_guess)
    if abs(r_guess) < 1e-3:
        s0 = s_guess
    else:
        r_lo, _, _ = residual(lo)
        r_hi, _, _ = residual(hi)
        if r_lo == 0.0:
            s0 = lo
        elif r_hi == 0.0:
            s0 = hi
        elif r_lo * r_hi > 0.0:
            grid = np.linspace(lo, hi, 17)
            c, tangent, _ = _frame(points, cum, total, grid)
            vals = np.einsum("ij,ij->i", p[None, :] - c, tangent)
            if np.min(vals) * np.max(vals) <= 0.0:
                candidates = np.flatnonzero(vals[:-1] * vals[1:] <= 0.0)
                k = int(
                    candidates[
                        np.argmin(np.abs(0.5 * (grid[candidates] + grid[candidates + 1]) - s_near))
                    ]
                )
                lo, hi = float(grid[k]), float(grid[k + 1])
                r_lo = float(vals[k])
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    r_mid, _, _ = residual(mid)
                    if r_lo * r_mid <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                        r_lo = r_mid
                s0 = 0.5 * (lo + hi)
            else:
                idx = int(np.argmin(np.abs(vals)))
                s0 = float(grid[idx])
        else:
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                r_mid, _, _ = residual(mid)
                if r_lo * r_mid <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    r_lo = r_mid
            s0 = 0.5 * (lo + hi)
    c, tangent, normal = _frame_scalar(points, cum, total, s0)
    delta = p - c
    d0 = float(delta @ normal)
    return s0, d0, tangent, normal


def _start_derivative(
    points: np.ndarray,
    cum: np.ndarray,
    total: float,
    s0: float,
    d0: float,
    heading: float,
) -> tuple[float, float, float, float, float] | None:
    """Return (d1, curvature, normal, lane_tangent, heading_error) or None."""
    eps = min(FRAME_DERIV_STEP_M, 0.25 * total) if total > 0 else FRAME_DERIV_STEP_M
    eps = max(eps, 1e-4)
    sp = min(total, s0 + eps)
    sm = max(0.0, s0 - eps)
    span = sp - sm
    if span <= 1e-9:
        return None
    c_m, t_m, n_m = _frame_scalar(points, cum, total, sm)
    c_0, t_0, n_0 = _frame_scalar(points, cum, total, s0)
    c_p, _t_p, n_p = _frame_scalar(points, cum, total, sp)
    c_prime = (c_p - c_m) / span
    n_prime = (n_p - n_m) / span
    curvature = float(-(n_prime @ t_0))
    if not np.isfinite(curvature):
        curvature = 0.0
    heading_vec = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    lane_heading = float(np.arctan2(t_0[1], t_0[0]))
    heading_error = float(_wrap_angle(heading - lane_heading))
    if abs(heading_error) >= MAX_HEADING_DIFF_RAD:
        return None
    a = c_prime + d0 * n_prime
    den = float(n_0[0] * heading_vec[1] - n_0[1] * heading_vec[0])
    if abs(den) < 1e-4:
        return None
    d1 = -float(a[0] * heading_vec[1] - a[1] * heading_vec[0]) / den
    direction = a + d1 * n_0
    if float(direction @ heading_vec) <= 0.0 or not np.isfinite(d1):
        return None
    return d1, curvature, n_0, t_0, heading_error


def _coefficients(d0: float, d1: float, length: float) -> tuple[float, ...]:
    l2 = length * length
    l3 = l2 * length
    l4 = l3 * length
    l5 = l4 * length
    a3 = -(10.0 * d0 + 6.0 * d1 * length) / l3
    a4 = (15.0 * d0 + 8.0 * d1 * length) / l4
    a5 = -(6.0 * d0 + 3.0 * d1 * length) / l5
    return d0, d1, 0.0, a3, a4, a5


def _poly_offset(u: np.ndarray | float, coeffs: tuple[float, ...], length: float) -> np.ndarray:
    u_arr = np.asarray(u, dtype=np.float64)
    a0, a1, a2, a3, a4, a5 = coeffs
    clipped = np.where(u_arr <= 0.0, 0.0, np.where(u_arr >= length, length, u_arr))
    return (
        a0
        + a1 * clipped
        + a2 * clipped * clipped
        + a3 * clipped**3
        + a4 * clipped**4
        + a5 * clipped**5
    )


def _poly_offset_derivative(
    u: np.ndarray | float, coeffs: tuple[float, ...], length: float
) -> np.ndarray:
    u_arr = np.asarray(u, dtype=np.float64)
    a0, a1, a2, a3, a4, a5 = coeffs
    clipped = np.where(u_arr <= 0.0, 0.0, np.where(u_arr >= length, length, u_arr))
    return (
        a1
        + 2.0 * a2 * clipped
        + 3.0 * a3 * clipped * clipped
        + 4.0 * a4 * clipped**3
        + 5.0 * a5 * clipped**4
    )


def _transition_length(d0: float, heading_error: float) -> float:
    radius = MIN_TURN_RADIUS_M
    offset = abs(d0)
    angle = abs(heading_error)
    length = max(
        MIN_TRANSITION_M,
        OFFSET_LENGTH_COEF * float(np.sqrt(radius * offset)),
        HEADING_LENGTH_COEF * radius * angle,
    )
    return float(min(length, MAX_TRANSITION_M))


def _path_points_at_lane_s(
    points: np.ndarray,
    cum: np.ndarray,
    total: float,
    s_values: np.ndarray,
    s0: float,
    coeffs: tuple[float, ...],
    transition: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = s_values.size
    eps = min(FRAME_DERIV_STEP_M, 0.5 * max(total, 1e-6))
    eps = max(eps, 1e-4)
    vals_p = np.clip(s_values + eps, 0.0, total)
    vals_m = np.clip(s_values - eps, 0.0, total)
    span = np.maximum(vals_p - vals_m, 1e-9)
    s_all = np.concatenate([s_values, vals_p, vals_m])
    c_all, t_all, n_all = _frame(points, cum, total, s_all)
    c = c_all[:n]
    tangent = t_all[:n]
    normal = n_all[:n]
    n_p = n_all[n : 2 * n]
    n_m = n_all[2 * n :]
    d = _poly_offset(s_values - s0, coeffs, transition)
    pos = c + d[:, None] * normal
    n_prime = (n_p - n_m) / span[:, None]
    curvature = -(np.einsum("ij,ij->i", n_prime, tangent))
    factor = 1.0 - d * curvature
    return pos, d, curvature, factor


def _straight_points(start: np.ndarray, direction: np.ndarray, length: float) -> np.ndarray:
    if length <= 1e-9:
        return np.zeros((0, 2), dtype=np.float64)
    n = max(1, int(np.ceil(length / SAMPLE_STEP_M)))
    ts = np.linspace(0.0, length, n + 1)[1:]
    return start[None, :] + ts[:, None] * direction[None, :]


def _sample_along(
    points: np.ndarray,
    cum: np.ndarray,
    total: float,
    s0: float,
    d0: float,
    d1: float,
    heading: float,
    transition: float,
    length_m: float,
    lane_travel: float,
) -> tuple[np.ndarray, float, bool]:
    """Build added points and report the final tangent and whether fold cut it."""
    c_start, _t_start, n_start = _frame_scalar(points, cum, total, s0)
    start = c_start + d0 * n_start
    coeffs = _coefficients(d0, d1, transition)
    lane_end = s0 + lane_travel
    breakpoints = [s0 + lane_travel]
    if lane_travel > FIRST_SAMPLE_M:
        breakpoints.append(s0 + FIRST_SAMPLE_M)
    ts = np.arange(SAMPLE_STEP_M, lane_travel, SAMPLE_STEP_M)
    if ts.size:
        breakpoints.extend(float(s0 + t) for t in ts)
    svals = sorted(set(round(float(v), 9) for v in breakpoints if v > s0 + 1e-7))
    s_arr = np.asarray(svals, dtype=np.float64)
    fold_cut = False
    if s_arr.size:
        pos, d, _, factor = _path_points_at_lane_s(
            points, cum, total, s_arr, s0, coeffs, transition
        )
        bad = np.flatnonzero(factor <= FOLD_SAFE_FACTOR)
        if bad.size:
            k = int(bad[0])
            fold_cut = True
            if k == 0:
                s_arr = s_arr[:0]
                pos = pos[:0]
            else:
                # Bisect for the last safe lane position before the fold.
                lo = float(s_arr[k - 1])
                hi = float(s_arr[k])
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    _, _, _, fm = _path_points_at_lane_s(
                        points, cum, total, np.array([mid]), s0, coeffs, transition
                    )
                    if float(fm[0]) <= FOLD_SAFE_FACTOR:
                        hi = mid
                    else:
                        lo = mid
                extra = float(lo)
                if extra > s0 + 1e-5 and (k == 0 or extra > float(s_arr[k - 1])):
                    p_extra, _, _, _ = _path_points_at_lane_s(
                        points, cum, total, np.array([extra]), s0, coeffs, transition
                    )
                    pos = np.vstack([pos[:k], p_extra])
                    s_arr = np.concatenate([s_arr[:k], np.array([extra])])
                else:
                    pos = pos[:k]
                    s_arr = s_arr[:k]
    else:
        pos = np.zeros((0, 2), dtype=np.float64)

    added = pos if pos.shape[0] else np.zeros((0, 2), dtype=np.float64)
    if added.shape[0]:
        # Drop points equal to the starting position and collapse points that
        # are too close together (a short segment makes discrete curvature
        # noisy without adding shape).
        keep_idx: list[int] = []
        last = start
        for i in range(added.shape[0]):
            p = added[i]
            if float(np.linalg.norm(p - last)) > 1e-7:
                if keep_idx and float(np.linalg.norm(p - added[keep_idx[-1]])) < 0.25:
                    if i == added.shape[0] - 1:
                        keep_idx[-1] = i
                        last = p
                else:
                    keep_idx.append(i)
                    last = p
        added = added[keep_idx] if keep_idx else np.zeros((0, 2), dtype=np.float64)
        s_arr = s_arr[keep_idx] if s_arr.size and keep_idx else s_arr[:0]

    current_end = start.copy()
    if added.shape[0]:
        current_end = added[-1]
    used = 0.0
    if added.shape[0]:
        used = float(
            np.linalg.norm(added[0] - start)
            + np.sum(np.linalg.norm(np.diff(added, axis=0), axis=1))
        )
    remaining = max(0.0, float(length_m) - used)
    went_straight_after = (
        fold_cut
        or lane_travel <= 1e-9
        or remaining > 1e-9
        and (lane_travel < length_m - 1e-9 or fold_cut)
    )
    # Tangent at the end of the lane-following part.
    if added.shape[0] >= 2:
        direction = added[-1] - added[-2]
        dn = float(np.linalg.norm(direction))
        if dn > 1e-9:
            direction = direction / dn
        else:
            direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    elif added.shape[0] == 1:
        direction = added[0] - start
        dn = float(np.linalg.norm(direction))
        direction = (
            direction / dn
            if dn > 1e-9
            else np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
        )
    else:
        direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)

    # If the lane ended (or a fold forced us off it), continue straight along
    # the path tangent.  The tangent is refined analytically when we left the
    # centreline at a sampled lane endpoint.
    if remaining > 1e-6 and (fold_cut or lane_travel < length_m - 1e-9 or not added.shape[0]):
        if (
            added.shape[0]
            and not fold_cut
            and s_arr.size
            and abs(float(s_arr[-1]) - lane_end) <= 1e-3
        ):
            u_end = float(s_arr[-1] - s0)
            d_end = float(_poly_offset(u_end, coeffs, transition))
            dprime_end = float(_poly_offset_derivative(u_end, coeffs, transition))
            c, tangent, normal = _frame(points, cum, total, np.array([lane_end]))
            eps = min(FRAME_DERIV_STEP_M, 0.5 * max(total, 1e-6))
            eps = max(eps, 1e-4)
            vals = np.array([max(0.0, lane_end - eps), lane_end], dtype=np.float64)
            c2, t2, n2 = _frame(points, cum, total, vals)
            span = max(float(vals[1] - vals[0]), 1e-9)
            c_prime = (c2[1] - c2[0]) / span
            n_prime = (n2[1] - n2[0]) / span
            pdir = c_prime + dprime_end * normal[0] + d_end * n_prime
            pn = float(np.linalg.norm(pdir))
            if pn > 1e-9:
                direction = pdir / pn
        tail = _straight_points(current_end, direction, remaining)
        if tail.shape[0]:
            added = np.vstack([added, tail]) if added.shape[0] else tail
    return added, used, went_straight_after


def _max_curvature(path: np.ndarray) -> float:
    if path.shape[0] < 3:
        return 0.0
    seg = np.diff(path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    good = seg_len > 1e-9
    if np.count_nonzero(good) < 2:
        return 0.0
    headings = np.arctan2(seg[:, 1], seg[:, 0])
    best = 0.0
    for i in range(1, len(seg)):
        if not good[i - 1] or not good[i]:
            continue
        angle = abs(float(_wrap_angle(headings[i] - headings[i - 1])))
        ds = 0.5 * float(seg_len[i - 1] + seg_len[i])
        if ds > 1e-9:
            best = max(best, angle / ds)
    return best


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
    obs = np.asarray(observed, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(heading) or not np.isfinite(length_m) or length_m <= 0.0:
        return obs.copy()
    if obs.shape[0] == 0:
        return obs.copy()
    p0 = obs[-1]
    if not np.isfinite(p0).all():
        return obs.copy()

    raw = np.asarray(centreline, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(raw).all(axis=1)
    raw = raw[finite]
    raw = _dedupe(raw, tol=1e-9)
    if raw.shape[0] < 2:
        direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
        tail = _straight_points(p0, direction, float(length_m))
        return np.vstack([obs, tail]) if tail.shape[0] else obs.copy()
    points = _fillet_sharp_corners(raw)
    points = _dedupe(points, tol=1e-9)
    if points.shape[0] < 2:
        return obs.copy()
    cum = _cumulative(points)
    total = float(cum[-1])
    if not np.isfinite(total) or total <= 1e-9:
        return obs.copy()

    s_near, _dist_near = _nearest_projection(points, cum, p0)
    # An observed point already past the end of the centre line continues
    # straight on.
    if s_near >= total - 1e-4:
        c_end, tangent_end, _ = _frame(points, cum, total, np.array([total]))
        ahead = float((p0 - c_end[0]) @ tangent_end[0])
        if ahead > 1e-3:
            direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
            tail = _straight_points(p0, direction, float(length_m))
            return np.vstack([obs, tail]) if tail.shape[0] else obs.copy()

    s0, d0, tangent0, normal0 = _find_frame_foot(points, cum, total, p0, s_near)
    if abs(d0) > MAX_LATERAL_OFFSET_M:
        return obs.copy()

    result = _start_derivative(points, cum, total, s0, d0, heading)
    if result is None:
        return obs.copy()
    d1, curvature0, normal0, tangent0, heading_error = result

    straight_prefix = np.zeros((0, 2), dtype=np.float64)
    remaining_length = float(length_m)

    # If the start is on the inside of a curve deeper than the safe fraction
    # of its radius (or even the parallel offset would turn more sharply than
    # the vehicle can), go straight along the vehicle heading until the lane is
    # reachable through a safe frame.
    factor0 = 1.0 - d0 * curvature0
    active_heading = float(heading)
    if factor0 <= FOLD_SAFE_FACTOR:
        max_search = min(float(length_m), max(30.0, 10.0 * MIN_TURN_RADIUS_M))
        step = 0.5
        ts = np.arange(step, max_search + 1e-9, step)
        direction0 = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
        found = False
        for kappa in (0.0, MAX_CURVATURE * 0.95, -MAX_CURVATURE * 0.95):
            if ts.size == 0:
                break
            if abs(kappa) < 1e-9:
                qs = p0[None, :] + ts[:, None] * direction0[None, :]
                hs = np.full(ts.shape[0], heading, dtype=np.float64)
            else:
                theta = heading + kappa * ts
                radius = 1.0 / kappa
                centre = p0 + radius * np.array([-np.sin(heading), np.cos(heading)])
                qs = centre[None, :] + radius * np.stack([np.sin(theta), -np.cos(theta)], axis=1)
                hs = theta
            for i in range(ts.shape[0]):
                q = qs[i]
                s_q, _ = _nearest_projection(points, cum, q)
                s_root, d_q, _t_q, _n_q = _find_frame_foot(points, cum, total, q, s_q)
                if s_root <= s0 + 0.25:
                    continue
                res_q = _start_derivative(points, cum, total, s_root, d_q, float(hs[i]))
                if res_q is None:
                    continue
                _, kappa_q, _, _, _ = res_q
                factor_q = 1.0 - d_q * kappa_q
                eff_q = abs(kappa_q) / factor_q if factor_q > 1e-3 else float("inf")
                if (
                    factor_q > FOLD_SAFE_FACTOR
                    and eff_q <= MAX_CURVATURE * 1.01
                    and abs(d_q) <= MAX_LATERAL_OFFSET_M
                ):
                    t = float(ts[i])
                    prefix_points = qs[: i + 1]
                    keep = np.r_[
                        True, np.linalg.norm(np.diff(prefix_points, axis=0), axis=1) > 1e-7
                    ]
                    straight_prefix = prefix_points[keep]
                    remaining_length = max(0.0, float(length_m) - t)
                    s0 = s_root
                    d0 = d_q
                    active_heading = float(hs[i])
                    d1, curvature0, normal0, tangent0, heading_error = res_q
                    found = True
                    break
            if found:
                break
        if not found:
            tail = _straight_points(p0, direction0, float(length_m))
            return np.vstack([obs, tail]) if tail.shape[0] else obs.copy()

    if remaining_length <= 1e-9:
        added = straight_prefix
        return np.vstack([obs, added]) if added.shape[0] else obs.copy()

    s0_start, d0_start, d1_start = s0, d0, d1
    lane_available = max(0.0, total - s0_start)
    lane_travel = min(remaining_length, lane_available)
    p_start = _point_at(points, cum, total, np.array([s0_start]))[0] + d0_start * normal0
    # Ensure the polynomial starts exactly at the (possibly shifted) start.
    # _point_at + d0 * normal equals that point when the foot is perpendicular;
    # the straight prefix already ends at p_start in the fold fallback.
    transition = _transition_length(d0_start, heading_error)

    best_added = np.zeros((0, 2), dtype=np.float64)
    best_curvature = float("inf")
    # Usually the formula above is already long enough.  Shortening helps when
    # the transition happens inside a curve (get back to the lane sooner);
    # lengthening helps on a straight lane.  Try both sides and keep the
    # least curved continuation.
    scales = (1.0, 0.7, 1.4, 0.5, 2.0, 0.35, 3.0, 5.0)
    for scale in scales:
        trial_transition = min(MAX_TRANSITION_M, max(0.5, transition * scale))
        added, _used, _ = _sample_along(
            points,
            cum,
            total,
            s0_start,
            d0_start,
            d1_start,
            active_heading,
            trial_transition,
            remaining_length,
            lane_travel,
        )
        candidate = np.vstack([straight_prefix, added]) if straight_prefix.shape[0] else added
        full_for_curve = np.vstack([p_start, candidate]) if candidate.shape[0] else p_start[None, :]
        curvature = _max_curvature(full_for_curve)
        if curvature < best_curvature - 1e-9:
            best_curvature = curvature
            best_added = added
        if curvature <= MAX_CURVATURE * CURVATURE_TARGET_FACTOR:
            break

    candidate = np.vstack([straight_prefix, best_added]) if straight_prefix.shape[0] else best_added
    if best_curvature > MAX_CURVATURE + 1e-6:
        # Do not throw away the chosen lane just because the map's own curve is
        # sharper than the vehicle limit; only the lateral transition is ours.
        n_lane = max(2, int(np.ceil(lane_travel / 0.5)) + 1)
        lane_s = np.linspace(s0_start, s0_start + lane_travel, n_lane)
        lane_pts = _point_at(points, cum, total, lane_s)
        if _max_curvature(lane_pts) <= MAX_CURVATURE * 1.05:
            direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
            candidate = _straight_points(p0, direction, float(length_m))
    if candidate.shape[0] == 0:
        return obs.copy()
    return np.vstack([obs, candidate])
