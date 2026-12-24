"""Compiled numeric loops over plain arrays (see docs/performance.md).

Nothing here knows about scenarios, lanes or thresholds. Callers go through
``geometry`` and ``kinematics``, which check inputs and name the question.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

# ---------------------------------------------------------------------------
# Polyline projection and sampling


@njit(cache=True, parallel=False, fastmath=False)
def polyline_prepare_core(points, seg, seg_len, cum):
    """Fill segment vectors, lengths and cumulative arclength in one pass."""
    n = points.shape[0]
    cum[0] = 0.0
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        seg[k, 0] = sx
        seg[k, 1] = sy
        length = np.sqrt(sx * sx + sy * sy)
        seg_len[k] = length
        cum[k + 1] = cum[k] + length


@njit(cache=True, parallel=False, fastmath=False)
def polyline_segment_lengths(points, out):
    """Per-segment Euclidean lengths in one pass (matching numpy row norms)."""
    n = points.shape[0]
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        out[k] = np.sqrt(sx * sx + sy * sy)


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _polyline_locate_one(points, seg, seg_len, cum, next_good, first_idx, last_idx, total, qx, qy):
    """Closest arclength/lateral offset and pose, matching ``LanePath.locate``."""
    n = points.shape[0]
    n_seg = seg.shape[0]
    best_d2 = np.inf
    best_k = 0
    best_t = 0.0
    best_len = 0.0
    for k in range(n - 1):
        px = points[k, 0]
        py = points[k, 1]
        sx = seg[k, 0]
        sy = seg[k, 1]
        l2 = sx * sx + sy * sy
        t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        dx = qx - (px + t * sx)
        dy = qy - (py + t * sy)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_k = k
            best_t = t
            best_len = seg_len[k]
    s_val = cum[best_k] + best_t * best_len

    # Closest point at s_val (same piecewise-linear sampling as
    # geometry.polyline_sample_positions).
    s_clip = s_val
    if s_clip < 0.0:
        s_clip = 0.0
    elif s_clip > total:
        s_clip = total
    k = np.searchsorted(cum, s_clip, side="right") - 1
    if k < 0:
        k = 0
    elif k > n_seg - 1:
        k = n_seg - 1
    sx = points[k + 1, 0] - points[k, 0]
    sy = points[k + 1, 1] - points[k, 1]
    cum_len = cum[k + 1] - cum[k]
    local = s_clip - cum[k]
    scale = local / cum_len if cum_len > 1e-12 else 0.0
    px = points[k, 0] + scale * sx
    py = points[k, 1] + scale * sy

    # Tangent of the closest non-degenerate segment (matching locate()).
    seg_ids = np.searchsorted(cum, s_clip, side="right") - 1
    if seg_ids < 0:
        seg_ids = 0
    elif seg_ids > n_seg - 1:
        seg_ids = n_seg - 1
    chosen = next_good[seg_ids]
    tx = seg[chosen, 0] / seg_len[chosen]
    ty = seg[chosen, 1] / seg_len[chosen]

    if (
        not (np.isfinite(qx) and np.isfinite(qy))
        or not np.isfinite(s_val)
    ):
        return np.nan, np.nan, px, py, tx, ty
    first_tx = seg[first_idx, 0] / seg_len[first_idx]
    first_ty = seg[first_idx, 1] / seg_len[first_idx]
    first_px = points[first_idx, 0]
    first_py = points[first_idx, 1]
    last_tx = seg[last_idx, 0] / seg_len[last_idx]
    last_ty = seg[last_idx, 1] / seg_len[last_idx]
    last_px = points[last_idx + 1, 0]
    last_py = points[last_idx + 1, 1]
    ahead_start = (qx - first_px) * first_tx + (qy - first_py) * first_ty
    ahead_end = (qx - last_px) * last_tx + (qy - last_py) * last_ty
    if s_val <= 1e-9 and ahead_start < -1e-7:
        return np.nan, np.nan, px, py, tx, ty
    if s_val >= total - 1e-9 and ahead_end > 1e-7:
        return np.nan, np.nan, px, py, tx, ty
    delta_x = qx - px
    delta_y = qy - py
    d_val = tx * delta_y - ty * delta_x
    if not np.isfinite(d_val):
        return np.nan, np.nan, px, py, tx, ty
    return s_val, d_val, px, py, tx, ty


@njit(cache=True, parallel=False, fastmath=False)
def polyline_locate_single(points, seg, seg_len, cum, next_good, first_idx, last_idx, total, qx, qy):
    """Prepared single-point locate: ``(s, d, px, py, tx, ty)``."""
    return _polyline_locate_one(
        points, seg, seg_len, cum, next_good, first_idx, last_idx, total, qx, qy
    )


@njit(cache=True, parallel=False, fastmath=False)
def _locate_finish(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    best_k,
    best_t,
    best_len,
    qx,
    qy,
):
    """Finish a locate from the best segment candidate (matches locate_one)."""
    n_seg = seg.shape[0]
    s_val = cum[best_k] + best_t * best_len
    s_clip = s_val
    if s_clip < 0.0:
        s_clip = 0.0
    elif s_clip > total:
        s_clip = total
    k = np.searchsorted(cum, s_clip, side="right") - 1
    if k < 0:
        k = 0
    elif k > n_seg - 1:
        k = n_seg - 1
    sx = points[k + 1, 0] - points[k, 0]
    sy = points[k + 1, 1] - points[k, 1]
    cum_len = cum[k + 1] - cum[k]
    local = s_clip - cum[k]
    scale = local / cum_len if cum_len > 1e-12 else 0.0
    px = points[k, 0] + scale * sx
    py = points[k, 1] + scale * sy
    seg_ids = k
    chosen = next_good[seg_ids]
    tx = seg[chosen, 0] / seg_len[chosen]
    ty = seg[chosen, 1] / seg_len[chosen]
    if (
        not (np.isfinite(qx) and np.isfinite(qy))
        or not np.isfinite(s_val)
    ):
        return np.nan, np.nan, px, py, tx, ty
    if s_val <= 1e-9:
        first_tx = seg[first_idx, 0] / seg_len[first_idx]
        first_ty = seg[first_idx, 1] / seg_len[first_idx]
        first_px = points[first_idx, 0]
        first_py = points[first_idx, 1]
        ahead_start = (qx - first_px) * first_tx + (qy - first_py) * first_ty
        if ahead_start < -1e-7:
            return np.nan, np.nan, px, py, tx, ty
    if s_val >= total - 1e-9:
        last_tx = seg[last_idx, 0] / seg_len[last_idx]
        last_ty = seg[last_idx, 1] / seg_len[last_idx]
        last_px = points[last_idx + 1, 0]
        last_py = points[last_idx + 1, 1]
        ahead_end = (qx - last_px) * last_tx + (qy - last_py) * last_ty
        if ahead_end > 1e-7:
            return np.nan, np.nan, px, py, tx, ty
    delta_x = qx - px
    delta_y = qy - py
    d_val = tx * delta_y - ty * delta_x
    if not np.isfinite(d_val):
        return np.nan, np.nan, px, py, tx, ty
    return s_val, d_val, px, py, tx, ty



@njit(cache=True, parallel=False, fastmath=False)
def polyline_locate_many_sd(
    points, seg, seg_len, cum, next_good, first_idx, last_idx, total, queries, out_s, out_d
):
    """Prepared batch locate writing only ``(s, d)`` (bbox-pruned nearest)."""
    n_seg = points.shape[0] - 1
    m = queries.shape[0]
    minx = np.empty(n_seg, dtype=np.float64)
    maxx = np.empty(n_seg, dtype=np.float64)
    miny = np.empty(n_seg, dtype=np.float64)
    maxy = np.empty(n_seg, dtype=np.float64)
    for k in range(n_seg):
        ax = points[k, 0]
        ay = points[k, 1]
        bx = points[k + 1, 0]
        by = points[k + 1, 1]
        if ax <= bx:
            minx[k] = ax
            maxx[k] = bx
        else:
            minx[k] = bx
            maxx[k] = ax
        if ay <= by:
            miny[k] = ay
            maxy[k] = by
        else:
            miny[k] = by
            maxy[k] = ay
    for j in range(m):
        qx = queries[j, 0]
        qy = queries[j, 1]
        best_d2 = np.inf
        best_k = 0
        best_t = 0.0
        best_len = 0.0
        for k in range(n_seg):
            if qx < minx[k]:
                dxb = minx[k] - qx
            elif qx > maxx[k]:
                dxb = qx - maxx[k]
            else:
                dxb = 0.0
            if qy < miny[k]:
                dyb = miny[k] - qy
            elif qy > maxy[k]:
                dyb = qy - maxy[k]
            else:
                dyb = 0.0
            if dxb * dxb + dyb * dyb > best_d2:
                continue
            px = points[k, 0]
            py = points[k, 1]
            sx = seg[k, 0]
            sy = seg[k, 1]
            l2 = sx * sx + sy * sy
            t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = qx - (px + t * sx)
            dy = qy - (py + t * sy)
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
                best_t = t
                best_len = seg_len[k]
        sd_s, sd_d, _px, _py, _tx, _ty = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        out_s[j] = sd_s
        out_d[j] = sd_d


@njit(cache=True, parallel=False, fastmath=False)
def polyline_locate_many_full(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    queries,
    out_s,
    out_d,
    out_px,
    out_py,
    out_tx,
    out_ty,
):
    """Prepared batch locate writing arclength, offset, closest point and tangent."""
    for j in range(queries.shape[0]):
        s, d, px, py, tx, ty = _polyline_locate_one(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            queries[j, 0],
            queries[j, 1],
        )
        out_s[j] = s
        out_d[j] = d
        out_px[j] = px
        out_py[j] = py
        out_tx[j] = tx
        out_ty[j] = ty


@njit(cache=True, parallel=False, fastmath=False)
def polyline_sample_prepared(pts, seg, seg_len, cum, s):
    """Sample position and unit tangent on a filtered prepared polyline."""
    m = seg.shape[0]
    if m < 1:
        return np.nan, np.nan, np.nan, np.nan, False
    total = cum[m]
    if s <= 0.0:
        k = 0
        local = s
    elif s >= total:
        k = m - 1
        local = s - cum[k]
    else:
        k = np.searchsorted(cum, s, side="right") - 1
        if k < 0:
            k = 0
        elif k > m - 1:
            k = m - 1
        local = s - cum[k]
    sx = seg[k, 0]
    sy = seg[k, 1]
    norm = np.sqrt(sx * sx + sy * sy)
    if not np.isfinite(norm) or norm <= 1e-9:
        return np.nan, np.nan, np.nan, np.nan, False
    tx = sx / norm
    ty = sy / norm
    scale = local / seg_len[k]
    px = pts[k, 0] + seg[k, 0] * scale
    py = pts[k, 1] + seg[k, 1] * scale
    return px, py, tx, ty, True


@njit(cache=True, parallel=False, fastmath=False)
def polyline_sample_position_prepared(points, cum, total, s):
    """Single position at arclength ``s``, matching polyline_sample_positions."""
    n_seg = points.shape[0] - 1
    if total <= 1e-9:
        return points[0, 0], points[0, 1]
    sc = s
    if sc < 0.0:
        sc = 0.0
    elif sc > total:
        sc = total
    k = np.searchsorted(cum, sc, side="right") - 1
    if k < 0:
        k = 0
    elif k > n_seg - 1:
        k = n_seg - 1
    sx = points[k + 1, 0] - points[k, 0]
    sy = points[k + 1, 1] - points[k, 1]
    seg_len = cum[k + 1] - cum[k]
    local = sc - cum[k]
    scale = local / seg_len if seg_len > 1e-12 else 0.0
    return points[k, 0] + scale * sx, points[k, 1] + scale * sy


@njit(cache=True, parallel=False, fastmath=False)
def polyline_sample_positions_prepared(points, cum, total, s_values, out):
    """Batch positions at arclengths on a polyline with precomputed ``cum``."""
    n_seg = points.shape[0] - 1
    m = s_values.shape[0]
    if total <= 1e-9:
        for j in range(m):
            out[j, 0] = points[0, 0]
            out[j, 1] = points[0, 1]
        return
    for j in range(m):
        s = s_values[j]
        if s < 0.0:
            s = 0.0
        elif s > total:
            s = total
        k = np.searchsorted(cum, s, side="right") - 1
        if k < 0:
            k = 0
        elif k > n_seg - 1:
            k = n_seg - 1
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        seg_len = cum[k + 1] - cum[k]
        local = s - cum[k]
        scale = local / seg_len if seg_len > 1e-12 else 0.0
        out[j, 0] = points[k, 0] + scale * sx
        out[j, 1] = points[k, 1] + scale * sy


@njit(cache=True, parallel=False, fastmath=False)
def beside_relation_values(
    base_pts,
    base_seg,
    base_len,
    base_cum,
    base_s,
    other_pts,
    other_seg,
    other_seg_len,
    other_cum,
    other_next_good,
    other_first_idx,
    other_last_idx,
    other_total,
    other_s_pts,
    other_s_seg,
    other_s_len,
    other_s_cum,
):
    """Poses needed by a same-direction beside check at ``base_s``.

    Returns ``(base_xy, base_tan, other_s, other_d, other_tan, other_xy,
    valid)`` where all values are NaNs when the base sample is invalid.
    """
    bx, by, btx, bty, bvalid = polyline_sample_prepared(
        base_pts, base_seg, base_len, base_cum, base_s
    )
    if not bvalid:
        nan = np.nan
        return nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, 0
    s_o, d_o, _opx, _opy, _otx_l, _oty_l = _polyline_locate_one(
        other_pts,
        other_seg,
        other_seg_len,
        other_cum,
        other_next_good,
        other_first_idx,
        other_last_idx,
        other_total,
        bx,
        by,
    )
    if not np.isfinite(s_o) or not np.isfinite(d_o):
        return bx, by, btx, bty, s_o, d_o, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0
    ox, oy, otx, oty, ovalid = polyline_sample_prepared(
        other_s_pts, other_s_seg, other_s_len, other_s_cum, s_o
    )
    if not ovalid:
        return bx, by, btx, bty, s_o, d_o, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0
    sx, sy = polyline_sample_position_prepared(other_pts, other_cum, other_total, s_o)
    return bx, by, btx, bty, s_o, d_o, ox, oy, otx, oty, sx, sy, 1


@njit(cache=True, parallel=False, fastmath=False)
def beside_relation_check(
    base_pts,
    base_seg,
    base_len,
    base_cum,
    base_s,
    other_pts,
    other_seg,
    other_seg_len,
    other_cum,
    other_next_good,
    other_first_idx,
    other_last_idx,
    other_total,
    other_s_pts,
    other_s_seg,
    other_s_len,
    other_s_cum,
    side_sign,
    same_dir_rad,
    min_sep,
    max_sep,
):
    """Whether ``other`` is beside ``base`` at ``base_s`` on ``side_sign``."""
    bx, by, btx, bty, bvalid = polyline_sample_prepared(
        base_pts, base_seg, base_len, base_cum, base_s
    )
    if not bvalid:
        return 0, 0.0
    s_o, d_o, _opx, _opy, _otx_l, _oty_l = _polyline_locate_one(
        other_pts,
        other_seg,
        other_seg_len,
        other_cum,
        other_next_good,
        other_first_idx,
        other_last_idx,
        other_total,
        bx,
        by,
    )
    if not np.isfinite(s_o) or not np.isfinite(d_o):
        return 0, 0.0
    ox, oy, otx, oty, ovalid = polyline_sample_prepared(
        other_s_pts, other_s_seg, other_s_len, other_s_cum, s_o
    )
    if not ovalid:
        return 0, 0.0
    if not (
        np.isfinite(ox)
        and np.isfinite(oy)
        and np.isfinite(otx)
        and np.isfinite(oty)
    ):
        return 0, 0.0
    dot = btx * otx + bty * oty
    if dot <= 0.0:
        return 0, 0.0
    cos_angle = dot
    if cos_angle < -1.0:
        cos_angle = -1.0
    elif cos_angle > 1.0:
        cos_angle = 1.0
    if np.arccos(cos_angle) > same_dir_rad:
        return 0, 0.0
    sx, sy = polyline_sample_position_prepared(other_pts, other_cum, other_total, s_o)
    lateral = (sx - bx) * (-bty) + (sy - by) * btx
    if side_sign * lateral <= 0.0:
        return 0, 0.0
    separation = abs(lateral)
    if separation < min_sep or separation > max_sep:
        return 0, 0.0
    return 1, separation


@njit(cache=True, parallel=False, fastmath=False)
def beside_relation_check_many(
    base_pts,
    base_seg,
    base_len,
    base_cum,
    s_values,
    other_pts,
    other_seg,
    other_seg_len,
    other_cum,
    other_next_good,
    other_first_idx,
    other_last_idx,
    other_total,
    other_s_pts,
    other_s_seg,
    other_s_len,
    other_s_cum,
    side_sign,
    same_dir_rad,
    min_sep,
    max_sep,
    out_ok,
):
    """Batch form of :func:`beside_relation_check` writing 0/1 flags."""
    for j in range(s_values.shape[0]):
        ok, _sep = beside_relation_check(
            base_pts,
            base_seg,
            base_len,
            base_cum,
            s_values[j],
            other_pts,
            other_seg,
            other_seg_len,
            other_cum,
            other_next_good,
            other_first_idx,
            other_last_idx,
            other_total,
            other_s_pts,
            other_s_seg,
            other_s_len,
            other_s_cum,
            side_sign,
            same_dir_rad,
            min_sep,
            max_sep,
        )
        out_ok[j] = ok


@njit(cache=True, parallel=False, fastmath=False)
def beside_candidate_check(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    bx,
    by,
    btx,
    bty,
    side_sign,
    same_dir_rad,
    min_sep,
    max_sep,
):
    """Separation of a candidate lane at the base pose, or -1 when rejected."""
    s_c, d_c, px_c, py_c, _tx_l, _ty_l = _polyline_locate_one(
        points, seg, seg_len, cum, next_good, first_idx, last_idx, total, bx, by
    )
    if not (np.isfinite(s_c) and np.isfinite(d_c)):
        return -1.0
    tcx, tcy, tan_valid = polyline_tangent_prepared(seg, seg_len, cum, total, s_c)
    if not tan_valid:
        return -1.0
    dot = btx * tcx + bty * tcy
    if dot <= 0.0:
        return -1.0
    cos_angle = dot
    if cos_angle < -1.0:
        cos_angle = -1.0
    elif cos_angle > 1.0:
        cos_angle = 1.0
    if np.arccos(cos_angle) > same_dir_rad:
        return -1.0
    lateral = (px_c - bx) * (-bty) + (py_c - by) * btx
    if side_sign * lateral <= 0.0:
        return -1.0
    separation = abs(lateral)
    if separation < min_sep or separation > max_sep:
        return -1.0
    return separation


@njit(cache=True, parallel=False, fastmath=False)
def extended_locate_prepared(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    qx,
    qy,
):
    """Locate with end extension: ``(s, d, heading, valid)``."""
    s, d, _px, _py, tx, ty = _polyline_locate_one(
        points, seg, seg_len, cum, next_good, first_idx, last_idx, total, qx, qy
    )
    if np.isfinite(s) and np.isfinite(d):
        if not (np.isfinite(tx) and np.isfinite(ty)):
            return np.nan, np.nan, np.nan, 0
        return s, d, np.arctan2(ty, tx), 1
    if not (np.isfinite(qx) and np.isfinite(qy)):
        return np.nan, np.nan, np.nan, 0
    # Raw closest arclength (matching geometry.polyline_project).
    n = points.shape[0]
    best_d = np.inf
    best_s = 0.0
    cum_s = 0.0
    for k in range(n - 1):
        px = points[k, 0]
        py = points[k, 1]
        sx = seg[k, 0]
        sy = seg[k, 1]
        l2 = sx * sx + sy * sy
        seg_len_k = seg_len[k]
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = ((qx - px) * sx + (qy - py) * sy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        proj_x = px + t * sx
        proj_y = py + t * sy
        dx = qx - proj_x
        dy = qy - proj_y
        dist = np.sqrt(dx * dx + dy * dy)
        if dist < best_d:
            best_d = dist
            best_s = cum_s + t * seg_len_k
        cum_s += seg_len_k
    if not np.isfinite(best_s):
        return np.nan, np.nan, np.nan, 0
    si = best_s
    if si < 0.0:
        si = 0.0
    elif si > total:
        si = total
    tx, ty, tan_valid = polyline_tangent_prepared(seg, seg_len, cum, total, si)
    if not tan_valid:
        return np.nan, np.nan, np.nan, 0
    heading = np.arctan2(ty, tx)
    px, py = polyline_sample_position_prepared(points, cum, total, si)
    dx = qx - px
    dy = qy - py
    along = dx * tx + dy * ty
    lateral = tx * dy - ty * dx
    if si <= 1e-9 and along < 0.0:
        return along, lateral, heading, 1
    if si >= total - 1e-9 and along > 0.0:
        return total + along, lateral, heading, 1
    return si, lateral, heading, 1


@njit(cache=True, parallel=False, fastmath=False)
def polyline_tangent_prepared(seg, seg_len, cum, total, s):
    """Unit tangent at ``s`` matching geometry.polyline_tangent."""
    m = seg.shape[0]
    if m < 1 or total <= 1e-9:
        return 0.0, 0.0, False
    sc = s
    if sc < 0.0:
        sc = 0.0
    elif sc > total:
        sc = total
    k = np.searchsorted(cum, sc, side="right") - 1
    if k < 0:
        k = 0
    elif k > m - 1:
        k = m - 1
    while k < m - 1 and seg_len[k] <= 1e-9:
        k += 1
    sx = seg[k, 0]
    sy = seg[k, 1]
    norm = np.sqrt(sx * sx + sy * sy)
    if not np.isfinite(norm) or norm <= 1e-9:
        return 0.0, 0.0, False
    return sx / norm, sy / norm, True


@njit(cache=True, parallel=False, fastmath=False)
def polyline_headings_prepared(seg, seg_len, cum, next_good, total, s_values, out):
    """Tangent heading at each finite arclength (NaN where non-finite)."""
    m = s_values.shape[0]
    n_seg = seg.shape[0]
    for j in range(m):
        s = s_values[j]
        if not np.isfinite(s):
            out[j] = np.nan
            continue
        if s < 0.0:
            s = 0.0
        elif s > total:
            s = total
        seg_id = np.searchsorted(cum, s, side="right") - 1
        if seg_id < 0:
            seg_id = 0
        elif seg_id > n_seg - 1:
            seg_id = n_seg - 1
        chosen = next_good[seg_id]
        out[j] = np.arctan2(seg[chosen, 1] / seg_len[chosen], seg[chosen, 0] / seg_len[chosen])


@njit(cache=True, parallel=False, fastmath=False)
def polyline_project(points, target):
    """Closest arclength and distance from ``target`` to ``points`` (P,2)."""
    n = points.shape[0]
    if n == 0:
        return 0.0, np.inf
    gx = target[0]
    gy = target[1]
    if n == 1:
        dx = gx - points[0, 0]
        dy = gy - points[0, 1]
        return 0.0, np.sqrt(dx * dx + dy * dy)
    cum = 0.0
    best_s = 0.0
    best_d = np.inf
    for k in range(n - 1):
        px = points[k, 0]
        py = points[k, 1]
        sx = points[k + 1, 0] - px
        sy = points[k + 1, 1] - py
        l2 = sx * sx + sy * sy
        seg_len = np.sqrt(l2)
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = ((gx - px) * sx + (gy - py) * sy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        proj_x = px + t * sx
        proj_y = py + t * sy
        dx = gx - proj_x
        dy = gy - proj_y
        d = np.sqrt(dx * dx + dy * dy)
        if d < best_d:
            best_d = d
            best_s = cum + t * seg_len
        cum += seg_len
    return best_s, best_d


@njit(cache=True, parallel=False, fastmath=False)
def polyline_arclengths(points, targets, out_s, out_d):
    """Closest arclength and distance for each target point."""
    n = points.shape[0]
    m = targets.shape[0]
    if m == 0:
        return
    if n == 0:
        for j in range(m):
            out_s[j] = 0.0
            out_d[j] = np.inf
        return
    if n == 1:
        for j in range(m):
            dx = targets[j, 0] - points[0, 0]
            dy = targets[j, 1] - points[0, 1]
            out_s[j] = 0.0
            out_d[j] = np.sqrt(dx * dx + dy * dy)
        return
    # Cumulative lengths.
    cum = np.empty(n, dtype=np.float64)
    cum[0] = 0.0
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        cum[k + 1] = cum[k] + np.sqrt(sx * sx + sy * sy)
    for j in range(m):
        gx = targets[j, 0]
        gy = targets[j, 1]
        best_d2 = np.inf
        best_k = 0
        best_t = 0.0
        best_len = 0.0
        for k in range(n - 1):
            px = points[k, 0]
            py = points[k, 1]
            sx = points[k + 1, 0] - px
            sy = points[k + 1, 1] - py
            l2 = sx * sx + sy * sy
            seg_len = np.sqrt(l2)
            t = ((gx - px) * sx + (gy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx = px + t * sx
            qy = py + t * sy
            dx = gx - qx
            dy = gy - qy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
                best_t = t
                best_len = seg_len
        out_s[j] = cum[best_k] + best_t * best_len
        out_d[j] = np.sqrt(best_d2)


@njit(cache=True, parallel=False, fastmath=False)
def polyline_distance_prepared(points, seg, qx, qy):
    """Distance from one point to a polyline with precomputed segment vectors."""
    n = points.shape[0]
    if n == 0:
        return np.inf
    if n == 1:
        dx = qx - points[0, 0]
        dy = qy - points[0, 1]
        return np.sqrt(dx * dx + dy * dy)
    best_d2 = np.inf
    for k in range(n - 1):
        px = points[k, 0]
        py = points[k, 1]
        sx = seg[k, 0]
        sy = seg[k, 1]
        l2 = sx * sx + sy * sy
        t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        gx = px + t * sx
        gy = py + t * sy
        dx = qx - gx
        dy = qy - gy
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    return np.sqrt(best_d2)


@njit(cache=True, parallel=False, fastmath=False)
def polyline_distances_prepared(points, seg, targets, out):
    """Distance from each target point to a polyline with precomputed segments."""
    m = targets.shape[0]
    n = points.shape[0]
    if m == 0:
        return
    if n == 0:
        for j in range(m):
            out[j] = np.inf
        return
    if n == 1:
        for j in range(m):
            dx = targets[j, 0] - points[0, 0]
            dy = targets[j, 1] - points[0, 1]
            out[j] = np.sqrt(dx * dx + dy * dy)
        return
    for j in range(m):
        gx = targets[j, 0]
        gy = targets[j, 1]
        best_d2 = np.inf
        for k in range(n - 1):
            px = points[k, 0]
            py = points[k, 1]
            sx = seg[k, 0]
            sy = seg[k, 1]
            l2 = sx * sx + sy * sy
            t = ((gx - px) * sx + (gy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx = px + t * sx
            qy = py + t * sy
            dx = gx - qx
            dy = gy - qy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
        out[j] = np.sqrt(best_d2)


@njit(cache=True, parallel=False, fastmath=False)
def polyline_distances(targets, polyline, out):
    """Distance from each target point to ``polyline``."""
    m = targets.shape[0]
    n = polyline.shape[0]
    if m == 0:
        return
    if n == 0:
        for j in range(m):
            out[j] = np.inf
        return
    if n == 1:
        for j in range(m):
            dx = targets[j, 0] - polyline[0, 0]
            dy = targets[j, 1] - polyline[0, 1]
            out[j] = np.sqrt(dx * dx + dy * dy)
        return
    for j in range(m):
        gx = targets[j, 0]
        gy = targets[j, 1]
        best_d2 = np.inf
        for k in range(n - 1):
            px = polyline[k, 0]
            py = polyline[k, 1]
            sx = polyline[k + 1, 0] - px
            sy = polyline[k + 1, 1] - py
            l2 = sx * sx + sy * sy
            t = ((gx - px) * sx + (gy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx = px + t * sx
            qy = py + t * sy
            dx = gx - qx
            dy = gy - qy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
        out[j] = np.sqrt(best_d2)


@njit(cache=True, parallel=False, fastmath=False)
def polyline_sample_positions(points, s_values, out):
    """Positions at arclengths clipped to the polyline range."""
    n = points.shape[0]
    m = s_values.shape[0]
    if n < 2:
        for j in range(m):
            if n > 0:
                out[j, 0] = points[0, 0]
                out[j, 1] = points[0, 1]
            else:
                out[j, 0] = np.nan
                out[j, 1] = np.nan
        return
    cum = np.empty(n, dtype=np.float64)
    cum[0] = 0.0
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        cum[k + 1] = cum[k] + np.sqrt(sx * sx + sy * sy)
    total = cum[n - 1]
    if total <= 1e-9:
        for j in range(m):
            out[j, 0] = points[0, 0]
            out[j, 1] = points[0, 1]
        return
    for j in range(m):
        s = s_values[j]
        if s < 0.0:
            s = 0.0
        elif s > total:
            s = total
        # searchsorted(cum, s, side="right") - 1, clipped.
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] <= s:
                lo = mid + 1
            else:
                hi = mid
        k = lo - 1
        if k < 0:
            k = 0
        if k > n - 2:
            k = n - 2
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        seg_len = cum[k + 1] - cum[k]
        local = s - cum[k]
        scale = local / seg_len if seg_len > 1e-12 else 0.0
        out[j, 0] = points[k, 0] + scale * sx
        out[j, 1] = points[k, 1] + scale * sy


@njit(cache=True, parallel=False, fastmath=False)
def polyline_project_many(points, queries, out_s, out_d, out_idx):
    """Project many query points onto a polyline (batch form used by behavior)."""
    n = points.shape[0]
    m = queries.shape[0]
    if m == 0:
        return
    if n < 2:
        if n == 0:
            for j in range(m):
                out_s[j] = 0.0
                out_d[j] = np.inf
                out_idx[j] = 0
            return
        for j in range(m):
            dx = queries[j, 0] - points[0, 0]
            dy = queries[j, 1] - points[0, 1]
            out_s[j] = 0.0
            out_d[j] = np.sqrt(dx * dx + dy * dy)
            out_idx[j] = 0
        return
    l2 = np.empty(n - 1, dtype=np.float64)
    seg_len = np.empty(n - 1, dtype=np.float64)
    cum = np.empty(n, dtype=np.float64)
    cum[0] = 0.0
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        raw = sx * sx + sy * sy
        if raw < 1e-12:
            raw = 1e-12
        l2[k] = raw
        seg_len[k] = np.sqrt(raw)
        cum[k + 1] = cum[k] + seg_len[k]
    for j in range(m):
        qx = queries[j, 0]
        qy = queries[j, 1]
        best_d2 = np.inf
        best_idx = 0
        best_t = 0.0
        for k in range(n - 1):
            px = points[k, 0]
            py = points[k, 1]
            sx = points[k + 1, 0] - px
            sy = points[k + 1, 1] - py
            t = ((qx - px) * sx + (qy - py) * sy) / l2[k]
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            gx = px + t * sx
            gy = py + t * sy
            dx = qx - gx
            dy = qy - gy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_idx = k
                best_t = t
        out_idx[j] = best_idx
        out_d[j] = np.sqrt(best_d2)
        out_s[j] = cum[best_idx] + best_t * seg_len[best_idx]


# ---------------------------------------------------------------------------
# Polygon / oriented-box area and distance


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _clip_halfplane(xs, ys, n, ox, oy, axis, bound, keep_greater):
    """Clip an n-vertex polygon against one axis-aligned half-plane."""
    out_n = 0
    if n == 0:
        return 0
    px = xs[n - 1]
    py = ys[n - 1]
    if axis == 0:
        pin = px >= bound if keep_greater else px <= bound
    else:
        pin = py >= bound if keep_greater else py <= bound
    for i in range(n):
        cx = xs[i]
        cy = ys[i]
        if axis == 0:
            cin = cx >= bound if keep_greater else cx <= bound
        else:
            cin = cy >= bound if keep_greater else cy <= bound
        if cin != pin:
            if axis == 0:
                den = cx - px
                if den != 0.0:
                    t = (bound - px) / den
                    oy[out_n] = py + t * (cy - py)
                else:
                    oy[out_n] = cy
                ox[out_n] = bound
            else:
                den = cy - py
                if den != 0.0:
                    t = (bound - py) / den
                    ox[out_n] = px + t * (cx - px)
                else:
                    ox[out_n] = cx
                oy[out_n] = bound
            out_n += 1
        if cin:
            ox[out_n] = cx
            oy[out_n] = cy
            out_n += 1
        px = cx
        py = cy
        pin = cin
    return out_n


@njit(cache=True, parallel=False, fastmath=False)
def _triangle_clip_area(ax, ay, bx, by, cx, cy, xmin, xmax, ymin, ymax, x0, y0, x1, y1):
    """Signed area of a triangle clipped to an axis-aligned rectangle."""
    # The triangle has at most 3 vertices+4 clip planes = 7; buffers of 16.
    x0[0] = ax
    y0[0] = ay
    x0[1] = bx
    y0[1] = by
    x0[2] = cx
    y0[2] = cy
    n = 3
    n = _clip_halfplane(x0, y0, n, x1, y1, 0, xmin, True)
    n = _clip_halfplane(x1, y1, n, x0, y0, 0, xmax, False)
    n = _clip_halfplane(x0, y0, n, x1, y1, 1, ymin, True)
    n = _clip_halfplane(x1, y1, n, x0, y0, 1, ymax, False)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        j = i + 1
        if j == n:
            j = 0
        area2 += x0[i] * y0[j] - x0[j] * y0[i]
    return 0.5 * area2


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _point_in_polygon(verts, offsets, signs, px, py):
    n_rings = offsets.shape[0] - 1
    inside = False
    for k in range(n_rings):
        start = offsets[k]
        end = offsets[k + 1]
        if end - start < 3:
            continue
        ring_in = False
        jx = verts[end - 1, 0]
        jy = verts[end - 1, 1]
        for idx in range(start, end):
            ix = verts[idx, 0]
            iy = verts[idx, 1]
            crosses = ((iy > py) != (jy > py)) and (px < (jx - ix) * (py - iy) / (jy - iy) + ix)
            if crosses:
                ring_in = not ring_in
            jx = ix
            jy = iy
        if k == 0:
            inside = ring_in
        elif ring_in:
            inside = False
    return inside


@njit(cache=True, parallel=False, fastmath=False)
def polygon_box_geometry(
    verts, offsets, signs, centers, headings, half_l, half_w, out_area, out_dist
):
    """Area and boundary distance of oriented boxes against a polygon.

    The polygon is an outer ring (sign +1) plus optional holes (sign -1).
    ``out_dist`` is the boundary distance; callers set it to zero when
    ``out_area > 0`` (matching Shapely's overlapping distance).
    """
    n_boxes = centers.shape[0]
    n_verts = verts.shape[0]
    n_rings = offsets.shape[0] - 1
    lx = np.empty(n_verts, dtype=np.float64)
    ly = np.empty(n_verts, dtype=np.float64)
    # Scratch buffers reused by every clipped triangle (max 7 vertices).
    x0 = np.empty(16, dtype=np.float64)
    y0 = np.empty(16, dtype=np.float64)
    x1 = np.empty(16, dtype=np.float64)
    y1 = np.empty(16, dtype=np.float64)
    box_x = np.empty(4, dtype=np.float64)
    box_y = np.empty(4, dtype=np.float64)
    for b in range(n_boxes):
        cx = centers[b, 0]
        cy = centers[b, 1]
        h = headings[b]
        ux = np.cos(h)
        uy = np.sin(h)
        vx = -uy
        vy = ux
        # Box corners: front-left, rear-left, rear-right, front-right.
        for c in range(4):
            su = half_l if c in (0, 3) else -half_l
            sv = half_w if c in (0, 1) else -half_w
            box_x[c] = cx + su * ux + sv * vx
            box_y[c] = cy + su * uy + sv * vy
        total_area = 0.0
        any_vertex_in_box = False
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 3:
                continue
            for idx in range(start, end):
                dx = verts[idx, 0] - cx
                dy = verts[idx, 1] - cy
                px_l = dx * ux + dy * uy
                py_l = dx * vx + dy * vy
                lx[idx] = px_l
                ly[idx] = py_l
                if -half_l <= px_l <= half_l and -half_w <= py_l <= half_w:
                    any_vertex_in_box = True
            p0x = lx[start]
            p0y = ly[start]
            ring_signed = 0.0
            for idx in range(start + 1, end - 1):
                ax = p0x
                ay = p0y
                bx = lx[idx]
                by = ly[idx]
                cxp = lx[idx + 1]
                cyp = ly[idx + 1]
                # Skip zero-area triangles (the fan cancels outside the ring).
                if (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax) == 0.0:
                    continue
                ring_signed += _triangle_clip_area(
                    ax, ay, bx, by, cxp, cyp, -half_l, half_l, -half_w, half_w, x0, y0, x1, y1
                )
            ring_area = ring_signed
            if ring_area < 0.0:
                ring_area = -ring_area
            total_area += signs[k] * ring_area
        if total_area < 0.0:
            total_area = 0.0
        out_area[b] = total_area
        if any_vertex_in_box or _point_in_polygon(verts, offsets, signs, box_x[0], box_y[0]):
            out_dist[b] = 0.0
            continue
        # Boundary distance between the box edges and all polygon ring edges.
        best = np.inf
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 1:
                continue
            for idx in range(start, end):
                nxt = idx + 1
                if nxt == end:
                    nxt = start
                px = verts[idx, 0]
                py = verts[idx, 1]
                qx = verts[nxt, 0]
                qy = verts[nxt, 1]
                for e in range(4):
                    e2 = e + 1
                    if e2 == 4:
                        e2 = 0
                    d = _segment_segment_distance(
                        box_x[e], box_y[e], box_x[e2], box_y[e2], px, py, qx, qy
                    )
                    if d < best:
                        best = d
        if best <= 0.0:
            best = 0.0
        out_dist[b] = best


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _point_segment_distance(px, py, ax, ay, bx, by):
    sx = bx - ax
    sy = by - ay
    l2 = sx * sx + sy * sy
    if l2 <= 0.0:
        dx = px - ax
        dy = py - ay
        return np.sqrt(dx * dx + dy * dy)
    t = ((px - ax) * sx + (py - ay) * sy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    qx = ax + t * sx
    qy = ay + t * sy
    dx = px - qx
    dy = py - qy
    return np.sqrt(dx * dx + dy * dy)


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
    def _cross(ox, oy, px, py, qx, qy):
        return (px - ox) * (qy - oy) - (py - oy) * (qx - ox)

    c1 = _cross(ax, ay, bx, by, cx, cy)
    c2 = _cross(ax, ay, bx, by, dx, dy)
    c3 = _cross(cx, cy, dx, dy, ax, ay)
    c4 = _cross(cx, cy, dx, dy, bx, by)
    if ((c1 > 0.0 and c2 < 0.0) or (c1 < 0.0 and c2 > 0.0)) and (
        (c3 > 0.0 and c4 < 0.0) or (c3 < 0.0 and c4 > 0.0)
    ):
        return True
    eps = 1e-12
    if (
        abs(c1) <= eps
        and min(ax, bx) - eps <= cx <= max(ax, bx) + eps
        and min(ay, by) - eps <= cy <= max(ay, by) + eps
    ):
        return True
    if (
        abs(c2) <= eps
        and min(ax, bx) - eps <= dx <= max(ax, bx) + eps
        and min(ay, by) - eps <= dy <= max(ay, by) + eps
    ):
        return True
    if (
        abs(c3) <= eps
        and min(cx, dx) - eps <= ax <= max(cx, dx) + eps
        and min(cy, dy) - eps <= ay <= max(cy, dy) + eps
    ):
        return True
    return (
        abs(c4) <= eps
        and min(cx, dx) - eps <= bx <= max(cx, dx) + eps
        and min(cy, dy) - eps <= by <= max(cy, dy) + eps
    )


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _segment_segment_distance(ax, ay, bx, by, cx, cy, dx, dy):
    if _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
        return 0.0
    d = _point_segment_distance(ax, ay, cx, cy, dx, dy)
    d2 = _point_segment_distance(bx, by, cx, cy, dx, dy)
    if d2 < d:
        d = d2
    d2 = _point_segment_distance(cx, cy, ax, ay, bx, by)
    if d2 < d:
        d = d2
    d2 = _point_segment_distance(dx, dy, ax, ay, bx, by)
    if d2 < d:
        d = d2
    return d


@njit(cache=True, parallel=False, fastmath=False)
def points_polygon_distances(verts, offsets, signs, points, out):
    """Distance from points to a polygon (zero inside outer, outside holes)."""
    n_rings = offsets.shape[0] - 1
    for j in range(points.shape[0]):
        px = points[j, 0]
        py = points[j, 1]
        best = np.inf
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 1:
                continue
            for idx in range(start, end):
                nxt = idx + 1
                if nxt == end:
                    nxt = start
                d = _point_segment_distance(
                    px, py, verts[idx, 0], verts[idx, 1], verts[nxt, 0], verts[nxt, 1]
                )
                if d < best:
                    best = d
        if best <= 0.0:
            out[j] = 0.0
            continue
        inside = False
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 3:
                continue
            ring_in = False
            jx = verts[end - 1, 0]
            jy = verts[end - 1, 1]
            for idx in range(start, end):
                ix = verts[idx, 0]
                iy = verts[idx, 1]
                crosses = ((iy > py) != (jy > py)) and (px < (jx - ix) * (py - iy) / (jy - iy) + ix)
                if crosses:
                    ring_in = not ring_in
                jx = ix
                jy = iy
            if k == 0:
                inside = ring_in
            elif ring_in:
                inside = False
        out[j] = 0.0 if inside else best


# ---------------------------------------------------------------------------
# Kinematics


@njit(cache=True, parallel=False, fastmath=False)
def interpolate_gaps(observed, xy, heading, vel, valid, interpolated, max_gap_steps):
    """Fill short internal gaps in place (same rules as kinematics.interpolate)."""
    n, t_len = observed.shape
    two_pi = 2.0 * np.pi
    pi = np.pi
    for i in range(n):
        # Scan observed samples and fill gaps up to max_gap_steps.
        lo = -1
        for t in range(t_len):
            if not observed[i, t]:
                continue
            if lo >= 0:
                gap_len = t - lo - 1
                if gap_len > 0 and gap_len <= max_gap_steps:
                    h0 = np.float64(heading[i, lo])
                    h1 = np.float64(heading[i, t])
                    delta = ((h1 - h0 + pi) % two_pi) - pi
                    x0 = np.float64(xy[i, lo, 0])
                    y0 = np.float64(xy[i, lo, 1])
                    x1 = np.float64(xy[i, t, 0])
                    y1 = np.float64(xy[i, t, 1])
                    vx0 = np.float64(vel[i, lo, 0])
                    vy0 = np.float64(vel[i, lo, 1])
                    vx1 = np.float64(vel[i, t, 0])
                    vy1 = np.float64(vel[i, t, 1])
                    for fill in range(lo + 1, t):
                        frac = (fill - lo) / np.float64(t - lo)
                        xy[i, fill, 0] = np.float32(x0 * (1.0 - frac) + x1 * frac)
                        xy[i, fill, 1] = np.float32(y0 * (1.0 - frac) + y1 * frac)
                        vel[i, fill, 0] = np.float32(vx0 * (1.0 - frac) + vx1 * frac)
                        vel[i, fill, 1] = np.float32(vy0 * (1.0 - frac) + vy1 * frac)
                        heading[i, fill] = np.float32(h0 + frac * delta)
                        valid[i, fill] = True
                        interpolated[i, fill] = True
            lo = t


@njit(cache=True, parallel=False, fastmath=False)
def _sample_speed(sp, t_len, pos, out_row):
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo < 0 or hi >= t_len:
        return False
    if lo == hi:
        out_row[:] = sp[lo]
        return True
    w = pos - lo
    out_row[:] = sp[lo] * (1.0 - w) + sp[hi] * w
    return True


@njit(cache=True, parallel=False, fastmath=False)
def longitudinal_acceleration(vel, mask, out, window_s, dt):
    """Centered speed-difference acceleration, shape (N,T,2)->(N,T).

    Uses the same float32 arithmetic as the former NumPy implementation.
    """
    n, t_len, _ = vel.shape
    half_steps = np.float64(0.5 * window_s / dt)
    sp = np.empty((n, t_len), dtype=np.float32)
    for i in range(n):
        for t in range(t_len):
            vx = vel[i, t, 0]
            vy = vel[i, t, 1]
            if not mask[i, t] or not (np.isfinite(vx) and np.isfinite(vy)):
                sp[i, t] = np.nan
            else:
                sp[i, t] = np.float32(np.sqrt(vx * vx + vy * vy))
    before = np.empty(n, dtype=np.float32)
    after = np.empty(n, dtype=np.float32)
    inv_w = np.float32(window_s)
    for t in range(t_len):
        for i in range(n):
            out[i, t] = np.nan
        pos = np.float64(t) - half_steps
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo < 0 or hi >= t_len:
            continue
        pos2 = np.float64(t) + half_steps
        lo2 = int(np.floor(pos2))
        hi2 = int(np.ceil(pos2))
        if lo2 < 0 or hi2 >= t_len:
            continue
        if lo == hi:
            for i in range(n):
                before[i] = sp[i, lo]
        else:
            w64 = pos - lo
            w = np.float32(w64)
            ow = np.float32(1.0 - w64)
            for i in range(n):
                before[i] = sp[i, lo] * ow + sp[i, hi] * w
        if lo2 == hi2:
            for i in range(n):
                after[i] = sp[i, lo2]
        else:
            w64 = pos2 - lo2
            w = np.float32(w64)
            ow = np.float32(1.0 - w64)
            for i in range(n):
                after[i] = sp[i, lo2] * ow + sp[i, hi2] * w
        for i in range(n):
            out[i, t] = (after[i] - before[i]) / inv_w


# ---------------------------------------------------------------------------
# Lane assignment (HMM Viterbi)


@njit(cache=True, parallel=False, fastmath=False)
def viterbi_runs(emit, trans, run_starts, run_ends, off_index, floor, out_states):
    """Decode contiguous valid runs of a lane HMM.

    ``emit`` is (S, T) log-emission, ``trans`` is (S, S) log-transition
    ``[from, to]``, and ``run_starts`` / ``run_ends`` index columns of
    ``emit`` (end exclusive).  ``out_states`` (T,) receives the chosen state
    index per column, or -1 for the off-lane state.  States whose emission is
    not above ``floor`` are pruned, matching the reference Python loop.
    """
    n_states, n_valid = emit.shape
    for i in range(n_valid):
        out_states[i] = -1
    for rr in range(run_starts.shape[0]):
        r0 = run_starts[rr]
        r1 = run_ends[rr]
        run_len = r1 - r0
        if run_len <= 0:
            continue
        states = np.empty((run_len, n_states), dtype=np.int64)
        counts = np.empty(run_len, dtype=np.int64)
        for k in range(run_len):
            t = r0 + k
            cnt = 0
            for s in range(off_index):
                if emit[s, t] > floor:
                    states[k, cnt] = s
                    cnt += 1
            states[k, cnt] = off_index
            cnt += 1
            counts[k] = cnt
        dp_prev = np.empty(n_states, dtype=np.float64)
        dp_cur = np.empty(n_states, dtype=np.float64)
        nprev = counts[0]
        for i in range(nprev):
            dp_prev[i] = emit[states[0, i], r0]
        backs = np.empty((run_len, n_states), dtype=np.int64)
        for k in range(1, run_len):
            t = r0 + k
            ncur = counts[k]
            for ci in range(ncur):
                cs = states[k, ci]
                best = -1e300
                bi = 0
                for i in range(nprev):
                    val = dp_prev[i] + trans[states[k - 1, i], cs]
                    if val > best:
                        best = val
                        bi = i
                dp_cur[ci] = best + emit[cs, t]
                backs[k, ci] = bi
            for i in range(ncur):
                dp_prev[i] = dp_cur[i]
            nprev = ncur
        cur_idx = 0
        best_val = dp_prev[0]
        for i in range(1, nprev):
            if dp_prev[i] > best_val:
                best_val = dp_prev[i]
                cur_idx = i
        chosen = np.empty(run_len, dtype=np.int64)
        chosen[run_len - 1] = cur_idx
        for k in range(run_len - 2, -1, -1):
            cur_idx = backs[k + 1, cur_idx]
            chosen[k] = cur_idx
        for k in range(run_len):
            state = states[k, chosen[k]]
            if state != off_index:
                out_states[r0 + k] = state


@njit(cache=True, parallel=False, fastmath=False)
def lane_candidate_mask(
    dists,
    idxs,
    h_valid,
    sample_heading,
    sample_lane_idx,
    sample_bike,
    exclude_bike,
    use_gate,
    gate_rad,
    k_query,
    two_pi,
    pi,
    out_mask,
):
    """Nearest-sample candidate lane mask for one agent's valid poses.

    ``dists``/``idxs`` are the KD-tree query result (T, k_query); ``out_mask``
    is (T, n_lanes) bool.  Returns 1 when any row used all ``k_query`` finite
    neighbours, telling the caller to redo the query without a fixed k.
    """
    t_len = dists.shape[0]
    n_q = dists.shape[1]
    n_lanes = out_mask.shape[1]
    dense = 0
    for t in range(t_len):
        for j in range(n_lanes):
            out_mask[t, j] = False
        count = 0
        hv = h_valid[t]
        for q in range(n_q):
            d = dists[t, q]
            if not np.isfinite(d):
                continue
            idx = idxs[t, q]
            if not (0 <= idx < sample_heading.shape[0]):
                continue
            keep = True
            if use_gate:
                sh = sample_heading[idx]
                if np.isfinite(sh):
                    diff = hv - sh
                    wrapped = (diff + pi) % two_pi - pi
                    if abs(wrapped) > gate_rad:
                        keep = False
            if not keep:
                continue
            count += 1
            li = sample_lane_idx[idx]
            if li >= 0 and not (exclude_bike and sample_bike[idx]):
                out_mask[t, li] = True
        if count >= k_query:
            dense = 1
    return dense


@njit(cache=True, parallel=False, fastmath=False)
def observed_heading_delta(h_valid, valid_times, win_steps, pi, two_pi, out):
    """Heading change over +/- ``win_steps`` valid steps, unwrapped like NumPy.

    Matches ``np.unwrap(h)[hi] - np.unwrap(h)[lo]`` with sample lookups by
    time (``side='left'`` for the window start, ``side='right'`` for the end).
    """
    n = h_valid.shape[0]
    hu = np.empty(n, dtype=np.float64)
    hu[0] = h_valid[0]
    correction = 0.0
    for i in range(1, n):
        d = h_valid[i] - h_valid[i - 1]
        x = d + pi
        q = np.floor(x / two_pi)
        ddmod = x - q * two_pi - pi
        if ddmod == -pi and d > 0.0:
            ddmod = pi
        ph = ddmod - d
        if abs(d) < pi:
            ph = 0.0
        correction += ph
        hu[i] = h_valid[i] + correction
    for i in range(n):
        target = valid_times[i] - win_steps
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            if valid_times[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        idx_lo = lo
        target = valid_times[i] + win_steps
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            if valid_times[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        idx_hi = lo - 1
        if idx_lo > n - 1:
            idx_lo = n - 1
        if idx_hi < 0:
            idx_hi = 0
        if idx_hi > n - 1:
            idx_hi = n - 1
        out[i] = hu[idx_hi] - hu[idx_lo]


@njit(cache=True, parallel=False, fastmath=False)
def heading_swings_extract(
    angle,
    tol,
    parallel_rad,
    first_obs,
    side_out,
    t_start_out,
    t_peak_out,
    t_end_out,
    start_rad_out,
    peak_rad_out,
    end_rad_out,
    grew_out,
    start_obs_out,
    end_obs_out,
):
    """Extract heading swings from a relative-angle series (steps 0..T-1)."""
    n = angle.shape[0]
    count = 0
    if n < 2:
        return count
    ext_t = np.empty(n, dtype=np.int64)
    ext_v = np.empty(n, dtype=np.float64)
    ext_kind = np.empty(n, dtype=np.int64)
    ext_pos = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        if not np.isfinite(angle[i]):
            i += 1
            continue
        j = i
        while j < n and np.isfinite(angle[j]):
            j += 1
        run_len = j - i
        if run_len < 2:
            i = j
            continue
        # Alternating turning points (min/max) with amplitude at least tol.
        ext_count = 0
        lo_i = 0
        hi_i = 0
        lo_v = angle[i]
        hi_v = angle[i]
        k = 1
        direction = 0
        cur_i = 0
        cur_v = angle[i]
        while k < run_len:
            v = angle[i + k]
            if v <= lo_v:
                lo_v = v
                lo_i = k
            if v >= hi_v:
                hi_v = v
                hi_i = k
            if hi_v - lo_v >= tol:
                if hi_i > lo_i:
                    direction = 1
                    ext_pos[ext_count] = lo_i
                    ext_t[ext_count] = i + lo_i
                    ext_v[ext_count] = lo_v
                    ext_kind[ext_count] = -1
                    ext_count += 1
                    cur_i = hi_i
                    cur_v = hi_v
                else:
                    direction = -1
                    ext_pos[ext_count] = hi_i
                    ext_t[ext_count] = i + hi_i
                    ext_v[ext_count] = hi_v
                    ext_kind[ext_count] = 1
                    ext_count += 1
                    cur_i = lo_i
                    cur_v = lo_v
                break
            k += 1
        if direction != 0:
            for kk in range(k + 1, run_len):
                v = angle[i + kk]
                if direction == 1:
                    if v >= cur_v:
                        cur_v = v
                        cur_i = kk
                    elif cur_v - v >= tol:
                        ext_pos[ext_count] = cur_i
                        ext_t[ext_count] = i + cur_i
                        ext_v[ext_count] = cur_v
                        ext_kind[ext_count] = 1
                        ext_count += 1
                        direction = -1
                        cur_i = kk
                        cur_v = v
                else:
                    if v <= cur_v:
                        cur_v = v
                        cur_i = kk
                    elif v - cur_v >= tol:
                        ext_pos[ext_count] = cur_i
                        ext_t[ext_count] = i + cur_i
                        ext_v[ext_count] = cur_v
                        ext_kind[ext_count] = -1
                        ext_count += 1
                        direction = 1
                        cur_i = kk
                        cur_v = v
            last_t = ext_t[ext_count - 1]
            last_v = ext_v[ext_count - 1]
            last_kind = ext_kind[ext_count - 1]
            if direction == 1 and last_kind == -1:
                if cur_v - last_v >= tol or (
                    cur_i != i + ext_pos[ext_count - 1] and cur_v > last_v
                ):
                    ext_pos[ext_count] = cur_i
                    ext_t[ext_count] = i + cur_i
                    ext_v[ext_count] = cur_v
                    ext_kind[ext_count] = 1
                    ext_count += 1
            elif direction == -1 and last_kind == 1 and (
                last_v - cur_v >= tol
                or (cur_i != i + ext_pos[ext_count - 1] and cur_v < last_v)
            ):
                ext_pos[ext_count] = cur_i
                ext_t[ext_count] = i + cur_i
                ext_v[ext_count] = cur_v
                ext_kind[ext_count] = -1
                ext_count += 1
            _ = last_t

        run_first = i
        run_last = j - 1
        for idx_e in range(ext_count):
            t_peak = ext_t[idx_e]
            v_peak = ext_v[idx_e]
            kind = ext_kind[idx_e]
            if kind == 1:
                if v_peak <= 0.0:
                    continue
                side = 1
                peak_rad = abs(v_peak)
            else:
                if v_peak >= 0.0:
                    continue
                side = -1
                peak_rad = abs(v_peak)
            p_idx = ext_pos[idx_e]
            if abs(peak_rad) < tol - 1e-12:
                continue
            # --- start ---------------------------------------------------
            if idx_e == 0:
                t_start = t_peak
                start_rad = peak_rad
                grew = False
            else:
                t_prev = ext_t[idx_e - 1]
                prev_idx = ext_pos[idx_e - 1]
                v_prev = ext_v[idx_e - 1]
                if side * v_prev >= 0.0:
                    t_start = t_prev
                    start_rad = abs(v_prev)
                    grew = p_idx > prev_idx and peak_rad > start_rad + 1e-9
                else:
                    t_start = i + p_idx
                    start_rad = 0.0
                    for kk in range(prev_idx, p_idx + 1):
                        val = angle[i + kk]
                        if side == 1:
                            if val > 0.0:
                                t_start = i + kk
                                start_rad = 0.0 if kk == prev_idx else 0.0
                                break
                        else:
                            if val < 0.0:
                                t_start = i + kk
                                start_rad = 0.0
                                break
                    grew = p_idx > prev_idx and peak_rad > start_rad + 1e-9
            # --- end -----------------------------------------------------
            if idx_e + 1 >= ext_count:
                min_val = side * angle[i + p_idx]
                for kk in range(p_idx + 1, run_len):
                    val = side * angle[i + kk]
                    if val < min_val:
                        min_val = val
                if min_val <= parallel_rad + 1e-9:
                    t_end = t_peak
                    for kk in range(p_idx, run_len):
                        if side * angle[i + kk] <= parallel_rad + 1e-9:
                            t_end = i + kk
                            break
                    v_end = angle[t_end]
                    end_rad = 0.0 if side * v_end < 0.0 else abs(v_end)
                    end_observed = True
                else:
                    t_end = run_last
                    v_end = angle[run_last]
                    end_rad = 0.0 if side * v_end < 0.0 else abs(v_end)
                    end_observed = end_rad <= parallel_rad + 1e-9
            else:
                t_next = ext_t[idx_e + 1]
                next_idx = ext_pos[idx_e + 1]
                v_next = ext_v[idx_e + 1]
                if side * v_next >= 0.0:
                    end_rad = abs(v_next)
                    if end_rad <= parallel_rad + 1e-9:
                        t_end = t_next
                        for kk in range(p_idx, next_idx + 1):
                            if side * angle[i + kk] <= parallel_rad + 1e-9:
                                t_end = i + kk
                                break
                        v_end = angle[t_end]
                        end_rad = 0.0 if side * v_end < 0.0 else abs(v_end)
                    else:
                        t_end = t_next
                    end_observed = not (
                        t_next == run_last and end_rad > parallel_rad + 1e-9
                    )
                else:
                    t_end = i + next_idx
                    end_rad = 0.0
                    for kk in range(p_idx, next_idx + 1):
                        val = angle[i + kk]
                        if side == -1:
                            if val > 0.0:
                                t_end = i + kk
                                end_rad = 0.0 if kk == p_idx else 0.0
                                break
                        else:
                            if val < 0.0:
                                t_end = i + kk
                                end_rad = 0.0
                                break
                    end_observed = True
            start_observed = not (
                t_start == run_first and start_rad > parallel_rad + 1e-9
            )
            if not grew:
                first_proj = side * angle[run_first]
                if first_proj > parallel_rad + 1e-9:
                    start_observed = False
            if t_start < first_obs:
                start_observed = False
            side_out[count] = side
            t_start_out[count] = t_start
            t_peak_out[count] = t_peak
            t_end_out[count] = t_end
            start_rad_out[count] = start_rad
            peak_rad_out[count] = peak_rad
            end_rad_out[count] = end_rad
            grew_out[count] = grew
            start_obs_out[count] = start_observed
            end_obs_out[count] = end_observed
            count += 1
        i = j
    return count


@njit(cache=True, parallel=False, fastmath=False)
def heading_turn_delta(valid, heading, lo, hi, side_sign):
    """Unwrapped heading change over valid finite steps in ``[lo, hi]``."""
    if hi <= lo:
        return 0.0
    started = False
    first = 0.0
    prev_raw = 0.0
    prev_unwrapped = 0.0
    correction = 0.0
    count = 0
    for t in range(lo, hi + 1):
        if not valid[t] or not np.isfinite(heading[t]):
            continue
        raw = heading[t]
        if not started:
            started = True
            first = raw
            prev_raw = raw
            prev_unwrapped = raw
            count = 1
            continue
        d = raw - prev_raw
        ddmod = ((d + np.pi) % (2.0 * np.pi)) - np.pi
        if ddmod == -np.pi and d > 0.0:
            ddmod = np.pi
        ph = ddmod - d
        if abs(d) < np.pi:
            ph = 0.0
        correction += ph
        prev_raw = raw
        prev_unwrapped = raw + correction
        count += 1
    if count < 2:
        return 0.0
    return side_sign * (prev_unwrapped - first)


@njit(cache=True, parallel=False, fastmath=False)
def relative_heading_prepared(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    xy,
    heading,
    finite,
    max_lateral,
    window,
    out,
):
    """Smoothed heading minus path direction for every finite step."""
    n = heading.shape[0]
    nan = np.nan
    for j in range(n):
        out[j] = nan
    two_pi = 2.0 * np.pi
    pi = np.pi
    if points.shape[0] < 2 or seg.shape[0] < 1:
        return
    for t in range(n):
        if not finite[t]:
            continue
        qx = xy[t, 0]
        qy = xy[t, 1]
        s, d, _px, _py, _tx_l, _ty_l = _polyline_locate_one(
            points, seg, seg_len, cum, next_good, first_idx, last_idx, total, qx, qy
        )
        if not (np.isfinite(s) and np.isfinite(d)):
            continue
        if abs(d) > max_lateral + 1e-9:
            continue
        sc = s
        if sc < 0.0:
            sc = 0.0
        elif sc > total:
            sc = total
        seg_id = np.searchsorted(cum, sc, side="right") - 1
        if seg_id < 0:
            seg_id = 0
        elif seg_id > seg.shape[0] - 1:
            seg_id = seg.shape[0] - 1
        chosen = next_good[seg_id]
        path_h = np.arctan2(seg[chosen, 1] / seg_len[chosen], seg[chosen, 0] / seg_len[chosen])
        if not np.isfinite(path_h):
            continue
        rel = heading[t] - path_h
        out[t] = pi - ((pi - rel) % two_pi)
    if window > 1:
        half = window // 2
        i = 0
        while i < n:
            if not np.isfinite(out[i]):
                i += 1
                continue
            j = i
            while j < n and np.isfinite(out[j]):
                j += 1
            m = j - i
            if m >= 2:
                seg_vals = np.empty(m, dtype=np.float64)
                seg_vals[0] = out[i]
                correction = 0.0
                for k in range(1, m):
                    raw = out[i + k]
                    d = raw - out[i + k - 1]
                    ddmod = ((d + pi) % two_pi) - pi
                    if ddmod == -pi and d > 0.0:
                        ddmod = pi
                    ph = ddmod - d
                    if abs(d) < pi:
                        ph = 0.0
                    correction += ph
                    seg_vals[k] = raw + correction
                csum = np.empty(m + 1, dtype=np.float64)
                csum[0] = 0.0
                for k in range(m):
                    csum[k + 1] = csum[k] + seg_vals[k]
                for pos in range(m):
                    lo = pos - half
                    if lo < 0:
                        lo = 0
                    hi = pos + half + 1
                    if hi > m:
                        hi = m
                    out[i + pos] = (csum[hi] - csum[lo]) / (hi - lo)
            i = j
    for t in range(n):
        v = out[t]
        if np.isfinite(v):
            out[t] = pi - ((pi - v) % two_pi)


@njit(cache=True, parallel=False, fastmath=False)
def polyline_dedupe_indices(points, tol, out_indices):
    """Indices kept when consecutive points closer than ``tol`` are dropped.

    Non-finite points after the first are skipped, matching the former Python
    loop.  Returns the number of kept indices written to ``out_indices``.
    """
    n = points.shape[0]
    if n == 0:
        return 0
    out_indices[0] = 0
    count = 1
    last = 0
    for i in range(1, n):
        if not (np.isfinite(points[i, 0]) and np.isfinite(points[i, 1])):
            continue
        dx = points[i, 0] - points[last, 0]
        dy = points[i, 1] - points[last, 1]
        if np.sqrt(dx * dx + dy * dy) > tol:
            out_indices[count] = i
            count += 1
            last = i
    return count


# ---------------------------------------------------------------------------
# Driving along a lane


@njit(cache=True, parallel=False, fastmath=False)
def _lane_point_at(points, cum, s):
    """Position at ``s``; straight on beyond either end."""
    i = np.searchsorted(cum, s, side="right") - 1
    i = min(max(i, 0), points.shape[0] - 2)
    f = (s - cum[i]) / (cum[i + 1] - cum[i])
    return (
        points[i, 0] + f * (points[i + 1, 0] - points[i, 0]),
        points[i, 1] + f * (points[i + 1, 1] - points[i, 1]),
    )


@njit(cache=True, parallel=False, fastmath=False)
def lane_heading_at(points, cum, s, half_chord):
    ax, ay = _lane_point_at(points, cum, s - half_chord)
    bx, by = _lane_point_at(points, cum, s + half_chord)
    return np.arctan2(by - ay, bx - ax)


@njit(cache=True, parallel=False, fastmath=False)
def _lane_point_at_hint(points, cum, s, hint):
    """``_lane_point_at`` using a nearby segment index as search hint."""
    n = points.shape[0]
    i = hint
    if i < 0:
        i = 0
    elif i > n - 2:
        i = n - 2
    while i < n - 2 and cum[i + 1] <= s:
        i += 1
    while i > 0 and cum[i] > s:
        i -= 1
    f = (s - cum[i]) / (cum[i + 1] - cum[i])
    return (
        points[i, 0] + f * (points[i + 1, 0] - points[i, 0]),
        points[i, 1] + f * (points[i + 1, 1] - points[i, 1]),
        i,
    )


@njit(cache=True, parallel=False, fastmath=False)
def _lane_heading_at_hint(points, cum, s, half_chord, hint):
    ax, ay, _ = _lane_point_at_hint(points, cum, s - half_chord, hint)
    bx, by, _ = _lane_point_at_hint(points, cum, s + half_chord, hint)
    return np.arctan2(by - ay, bx - ax)


@njit(cache=True, parallel=False, fastmath=False)
def steer_along(points, cum, s, x, y, heading, n_steps, step, approach, response, kappa_max, chord):
    """Positions of a vehicle steered along ``points`` for ``n_steps`` of ``step`` metres.

    ``points`` must have no zero-length segments and ``cum`` is its arclength;
    ``s`` is where the vehicle at (``x``, ``y``) stands along it.
    """
    out = np.empty((n_steps, 2))
    n_pts = points.shape[0]
    i_s = np.searchsorted(cum, s, side="right") - 1
    if i_s < 0:
        i_s = 0
    elif i_s > n_pts - 2:
        i_s = n_pts - 2
    for k in range(n_steps):
        # The foot on the lane only moves forward, so a bend never pulls it back.
        for _ in range(3):
            cx, cy, i_s = _lane_point_at_hint(points, cum, s, i_s)
            lane = _lane_heading_at_hint(points, cum, s, chord, i_s)
            ahead = (x - cx) * np.cos(lane) + (y - cy) * np.sin(lane)
            s += min(max(ahead, 0.0), 2.0 * step)
        cx, cy, i_s = _lane_point_at_hint(points, cum, s, i_s)
        lane = _lane_heading_at_hint(points, cum, s, chord, i_s)
        offset = (y - cy) * np.cos(lane) - (x - cx) * np.sin(lane)
        wanted = _lane_heading_at_hint(points, cum, s + response, chord, i_s) - np.arctan(offset / approach)
        error = (wanted - heading + np.pi) % (2.0 * np.pi) - np.pi
        kappa = min(max(error / response, -kappa_max), kappa_max)
        middle = heading + 0.5 * kappa * step
        x += step * np.cos(middle)
        y += step * np.sin(middle)
        heading += kappa * step
        out[k, 0] = x
        out[k, 1] = y
    return out


# ---------------------------------------------------------------------------
# Selection-stage checks (perf-select): route separation and polygon nearest


@njit(cache=True, parallel=False, fastmath=False)
def polylines_within_distance(a, b, max_distance):
    """Whether the minimum distance between two polylines is <= max_distance.

    Segment pairs are pruned by their axis-aligned bounds first.  Single-point
    polylines are handled as points against the other polyline's segments.
    """
    na = a.shape[0]
    nb = b.shape[0]
    if na == 0 or nb == 0:
        return False
    if na == 1 and nb == 1:
        dx = a[0, 0] - b[0, 0]
        dy = a[0, 1] - b[0, 1]
        return np.sqrt(dx * dx + dy * dy) <= max_distance
    if na == 1:
        px = a[0, 0]
        py = a[0, 1]
        for j in range(nb - 1):
            d = _point_segment_distance(
                px, py, b[j, 0], b[j, 1], b[j + 1, 0], b[j + 1, 1]
            )
            if d <= max_distance:
                return True
        return False
    if nb == 1:
        px = b[0, 0]
        py = b[0, 1]
        for i in range(na - 1):
            d = _point_segment_distance(
                px, py, a[i, 0], a[i, 1], a[i + 1, 0], a[i + 1, 1]
            )
            if d <= max_distance:
                return True
        return False
    for i in range(na - 1):
        ax = a[i, 0]
        ay = a[i, 1]
        bx = a[i + 1, 0]
        by = a[i + 1, 1]
        aminx = min(ax, bx)
        amaxx = max(ax, bx)
        aminy = min(ay, by)
        amaxy = max(ay, by)
        for j in range(nb - 1):
            cx = b[j, 0]
            cy = b[j, 1]
            dx = b[j + 1, 0]
            dy = b[j + 1, 1]
            if (
                aminx > max(cx, dx) + max_distance
                or min(cx, dx) > amaxx + max_distance
                or aminy > max(cy, dy) + max_distance
                or min(cy, dy) > amaxy + max_distance
            ):
                continue
            if _segment_segment_distance(ax, ay, bx, by, cx, cy, dx, dy) <= max_distance:
                return True
    return False


@njit(cache=True, parallel=False, fastmath=False)
def points_polygon_nearest(verts, offsets, signs, points, out_dist, out_x, out_y):
    """Distance from points to a polygon and the nearest boundary point.

    Distance matches :func:`points_polygon_distances` (zero inside the outer
    ring and outside holes); ``out_x``/``out_y`` hold the nearest point on the
    ring edges.
    """
    n_rings = offsets.shape[0] - 1
    for j in range(points.shape[0]):
        px = points[j, 0]
        py = points[j, 1]
        best = np.inf
        best_x = np.nan
        best_y = np.nan
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 1:
                continue
            for idx in range(start, end):
                nxt = idx + 1
                if nxt == end:
                    nxt = start
                ax = verts[idx, 0]
                ay = verts[idx, 1]
                bx = verts[nxt, 0]
                by = verts[nxt, 1]
                sx = bx - ax
                sy = by - ay
                l2 = sx * sx + sy * sy
                if l2 <= 0.0:
                    qx = ax
                    qy = ay
                else:
                    t = ((px - ax) * sx + (py - ay) * sy) / l2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    qx = ax + t * sx
                    qy = ay + t * sy
                ex = px - qx
                ey = py - qy
                d = np.sqrt(ex * ex + ey * ey)
                if d < best:
                    best = d
                    best_x = qx
                    best_y = qy
        out_x[j] = best_x
        out_y[j] = best_y
        if best <= 0.0:
            out_dist[j] = 0.0
            continue
        inside = False
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 3:
                continue
            ring_in = False
            jx = verts[end - 1, 0]
            jy = verts[end - 1, 1]
            for idx in range(start, end):
                ix = verts[idx, 0]
                iy = verts[idx, 1]
                crosses = ((iy > py) != (jy > py)) and (px < (jx - ix) * (py - iy) / (jy - iy) + ix)
                if crosses:
                    ring_in = not ring_in
                jx = ix
                jy = iy
            if k == 0:
                inside = ring_in
            elif ring_in:
                inside = False
        out_dist[j] = 0.0 if inside else best


# ---------------------------------------------------------------------------
# Lane matching, turn recognition and future-path loops (perf-select)


@njit(cache=True, parallel=False, fastmath=False)
def lane_runs(lane_ids, out_lane, out_start, out_end):
    """Run-length encoding of a lane-id series; returns the run count."""
    n = lane_ids.shape[0]
    if n == 0:
        return 0
    count = 0
    start = 0
    cur = lane_ids[0]
    for i in range(1, n):
        val = lane_ids[i]
        if val != cur:
            out_lane[count] = cur
            out_start[count] = start
            out_end[count] = i - 1
            count += 1
            start = i
            cur = val
    out_lane[count] = cur
    out_start[count] = start
    out_end[count] = n - 1
    return count + 1


@njit(cache=True, parallel=False, fastmath=False, inline="always")
def _csr_contains(indptr, indices, row, value):
    k = indptr[row]
    end = indptr[row + 1]
    while k < end:
        if indices[k] == value:
            return True
        k += 1
    return False


@njit(cache=True, parallel=False, fastmath=False)
def lane_transition_matrix(
    union_dense,
    succ_indptr,
    succ_indices,
    pred_indptr,
    pred_indices,
    adj_indptr,
    adj_indices,
    log_same,
    log_succ,
    log_pred,
    log_adj,
    log_succ_adj,
    log_adj_succ,
    log_off_enter,
    log_off_stay,
    log_off_exit,
    log_disconnected,
    out,
):
    """Log transition weights among the candidate lanes plus the off state."""
    u_count = union_dense.shape[0]
    n = u_count + 1
    off = u_count
    for i in range(n):
        for j in range(n):
            out[i, j] = log_disconnected
    for i in range(u_count):
        di = union_dense[i]
        out[i, i] = log_same
        for j in range(u_count):
            if i == j:
                continue
            dj = union_dense[j]
            if _csr_contains(succ_indptr, succ_indices, di, dj):
                out[i, j] = log_succ
            elif _csr_contains(pred_indptr, pred_indices, di, dj):
                out[i, j] = log_pred
            elif _csr_contains(adj_indptr, adj_indices, di, dj):
                out[i, j] = log_adj
            else:
                in_adj_of_succ = False
                for k in range(succ_indptr[di], succ_indptr[di + 1]):
                    succ = succ_indices[k]
                    if _csr_contains(adj_indptr, adj_indices, succ, dj):
                        in_adj_of_succ = True
                        break
                if in_adj_of_succ:
                    out[i, j] = log_succ_adj
                else:
                    in_succ_of_adj = False
                    for k in range(adj_indptr[di], adj_indptr[di + 1]):
                        adj = adj_indices[k]
                        if _csr_contains(succ_indptr, succ_indices, adj, dj):
                            in_succ_of_adj = True
                            break
                    if in_succ_of_adj:
                        out[i, j] = log_adj_succ
        out[i, off] = log_off_enter
    for j in range(u_count):
        out[off, j] = log_off_exit
    out[off, off] = log_off_stay


@njit(cache=True, parallel=False, fastmath=False)
def observed_sequence(xy, valid, t0, out):
    """Contiguous observed positions from ``t0`` with consecutive duplicates removed."""
    n = valid.shape[0]
    if t0 < 0 or t0 >= n or not valid[t0]:
        return 0
    count = 0
    for t in range(t0, n):
        if not valid[t]:
            break
        x = xy[t, 0]
        y = xy[t, 1]
        if count == 0:
            out[0, 0] = x
            out[0, 1] = y
            count = 1
        else:
            dx = x - out[count - 1, 0]
            dy = y - out[count - 1, 1]
            if np.sqrt(dx * dx + dy * dy) > 1e-9:
                out[count, 0] = x
                out[count, 1] = y
                count += 1
    return count


@njit(cache=True, parallel=False, fastmath=False)
def lane_span_ids(lane_ids, t0, count, out):
    """Distinct consecutive non-negative lane ids in ``[t0, t0+count)``."""
    n = lane_ids.shape[0]
    end = min(n, t0 + count)
    n_out = 0
    for t in range(t0, end):
        lid = lane_ids[t]
        if lid >= 0 and (n_out == 0 or out[n_out - 1] != lid):
            out[n_out] = lid
            n_out += 1
    return n_out


@njit(cache=True, parallel=False, fastmath=False)
def lane_sample_segment(points, cum, seg_unit, s_cur, take, step, out):
    """Positions sampled every ``step`` along a lane from ``s_cur`` for ``take`` metres."""
    n = max(1, int(np.ceil(take / step)))
    last_seg = seg_unit.shape[0] - 1
    for k in range(n + 1):
        s = s_cur + take * k / n
        idx = np.searchsorted(cum, s, side="right") - 1
        if idx < 0:
            idx = 0
        elif idx > last_seg:
            idx = last_seg
        local = s - cum[idx]
        out[k, 0] = points[idx, 0] + local * seg_unit[idx, 0]
        out[k, 1] = points[idx, 1] + local * seg_unit[idx, 1]
    return n + 1


@njit(cache=True, parallel=False, fastmath=False)
def consecutive_runs(indices, out_starts, out_ends):
    """Inclusive runs of consecutive integer indices; returns the run count."""
    n = indices.shape[0]
    if n == 0:
        return 0
    count = 0
    start = int(indices[0])
    prev = start
    for i in range(1, n):
        val = int(indices[i])
        if val != prev + 1:
            out_starts[count] = start
            out_ends[count] = prev
            count += 1
            start = val
        prev = val
    out_starts[count] = start
    out_ends[count] = prev
    return count + 1


@njit(cache=True, parallel=False, fastmath=False)
def direction_intervals(
    codes,
    lane_ids,
    run_starts,
    run_ends,
    out_dir,
    out_start,
    out_end,
    out_conn_start,
    out_conn_count,
    out_conn_lanes,
):
    """Contiguous same-direction connector intervals inside valid runs."""
    count = 0
    conn_total = 0
    n_runs = run_starts.shape[0]
    for r in range(n_runs):
        t = int(run_starts[r])
        run_end = int(run_ends[r])
        while t <= run_end:
            d = codes[t]
            if d == 0:
                t += 1
                continue
            a = t
            while t <= run_end and codes[t] == d:
                t += 1
            b = t - 1
            out_dir[count] = d
            out_start[count] = a
            out_end[count] = b
            out_conn_start[count] = conn_total
            n_conn = 0
            for k in range(a, b + 1):
                lid = lane_ids[k]
                found = False
                for c in range(n_conn):
                    if out_conn_lanes[conn_total + c] == lid:
                        found = True
                        break
                if not found:
                    out_conn_lanes[conn_total + n_conn] = lid
                    n_conn += 1
            out_conn_count[count] = n_conn
            conn_total += n_conn
            count += 1
    return count, conn_total


@njit(cache=True, parallel=False, fastmath=False)
def trailing_below_count(steps, values, threshold):
    """Number of trailing entries of ``steps`` whose value is finite and below threshold."""
    count = 0
    for i in range(steps.shape[0] - 1, -1, -1):
        v = values[steps[i]]
        if np.isfinite(v) and v < threshold:
            count += 1
        else:
            break
    return count


@njit(cache=True, parallel=False, fastmath=False)
def clip_polyline_near(
    points_a,
    points_b,
    limit,
    out_points,
    out_piece_start,
    out_piece_end,
):
    """Keep the connected segments of A within ``limit`` of polyline B.

    Returns ``(point_count, piece_count)``; each piece is a contiguous run of
    kept segments written to ``out_points``.
    """
    na = points_a.shape[0]
    nb = points_b.shape[0]
    if na < 2 or nb < 2:
        return 0, 0
    count = 0
    pieces = 0
    in_piece = False
    for i in range(na - 1):
        ax = points_a[i, 0]
        ay = points_a[i, 1]
        bx = points_a[i + 1, 0]
        by = points_a[i + 1, 1]
        aminx = min(ax, bx)
        amaxx = max(ax, bx)
        aminy = min(ay, by)
        amaxy = max(ay, by)
        near = False
        for j in range(nb - 1):
            cx = points_b[j, 0]
            cy = points_b[j, 1]
            dx = points_b[j + 1, 0]
            dy = points_b[j + 1, 1]
            if (
                aminx > max(cx, dx) + limit
                or min(cx, dx) > amaxx + limit
                or aminy > max(cy, dy) + limit
                or min(cy, dy) > amaxy + limit
            ):
                continue
            if _segment_segment_distance(ax, ay, bx, by, cx, cy, dx, dy) <= limit:
                near = True
                break
        if near:
            if not in_piece:
                out_piece_start[pieces] = count
                in_piece = True
            if count == 0 or ax != out_points[count - 1, 0] or ay != out_points[count - 1, 1]:
                out_points[count, 0] = ax
                out_points[count, 1] = ay
                count += 1
            if bx != out_points[count - 1, 0] or by != out_points[count - 1, 1]:
                out_points[count, 0] = bx
                out_points[count, 1] = by
                count += 1
        elif in_piece:
            out_piece_end[pieces] = count
            pieces += 1
            in_piece = False
    if in_piece:
        out_piece_end[pieces] = count
        pieces += 1
    return count, pieces


@njit(cache=True, parallel=False, fastmath=False)
def lane_match_emissions(
    pts_valid,
    h_valid,
    cand_mask,
    union_idx,
    seg_s0,
    seg_vec,
    seg_l2,
    seg_unit,
    seg_cum_start,
    seg_len,
    seg_heading,
    lane_seg_start,
    lane_seg_count,
    lane_own_turn,
    obs_delta,
    radius,
    sigma_d_turn,
    sigma_d_straight,
    sigma_h_turn,
    sigma_h_straight,
    turn_lane_angle,
    turn_sign_penalty,
    turn_sign_min_lane,
    turn_sign_min_obs,
    pi,
    two_pi,
    lane_emit,
    out_s,
    out_d,
    out_herr,
):
    """Project candidate (time, lane) pairs and fill HMM emissions."""
    t_count = pts_valid.shape[0]
    u_count = cand_mask.shape[1]
    for u in range(u_count):
        dense = union_idx[u]
        cnt = lane_seg_count[dense]
        if cnt <= 0:
            continue
        start = lane_seg_start[dense]
        own = lane_own_turn[dense]
        turning = abs(own) >= turn_lane_angle
        sigma_d = sigma_d_turn if turning else sigma_d_straight
        sigma_h = sigma_h_turn if turning else sigma_h_straight
        for t in range(t_count):
            if not cand_mask[t, u]:
                continue
            px = pts_valid[t, 0]
            py = pts_valid[t, 1]
            best_d2 = np.inf
            best_seg = start
            best_t = 0.0
            best_gx = 0.0
            best_gy = 0.0
            for k in range(start, start + cnt):
                ax = seg_s0[k, 0]
                ay = seg_s0[k, 1]
                vx = seg_vec[k, 0]
                vy = seg_vec[k, 1]
                l2 = seg_l2[k]
                if l2 < 1e-18:
                    l2 = 1e-18
                tt = ((px - ax) * vx + (py - ay) * vy) / l2
                if tt < 0.0:
                    tt = 0.0
                elif tt > 1.0:
                    tt = 1.0
                gx = ax + tt * vx
                gy = ay + tt * vy
                dx = px - gx
                dy = py - gy
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_seg = k
                    best_t = tt
                    best_gx = gx
                    best_gy = gy
            dist = np.sqrt(best_d2)
            if not (np.isfinite(dist) and dist <= radius + 1e-6):
                continue
            dx = px - best_gx
            dy = py - best_gy
            ux = seg_unit[best_seg, 0]
            uy = seg_unit[best_seg, 1]
            out_s[u, t] = seg_cum_start[best_seg] + best_t * seg_len[best_seg]
            out_d[u, t] = ux * dy - uy * dx
            raw = h_valid[t] - seg_heading[best_seg]
            herr = np.mod(raw + pi, two_pi) - pi
            out_herr[u, t] = herr
            value = -0.5 * ((dist / sigma_d) ** 2 + (herr / sigma_h) ** 2)
            if turn_sign_penalty > 0.0:
                delta = obs_delta[t]
                if (
                    abs(own) >= turn_sign_min_lane
                    and abs(delta) >= turn_sign_min_obs
                    and ((own > 0.0) != (delta > 0.0))
                ):
                    value -= turn_sign_penalty
            lane_emit[u, t] = value


@njit(cache=True, parallel=False, fastmath=False)
def lane_samples(s0, s1, lane_arr, n_per_seg, step, out_pts, out_lane, out_heading):
    """KD-tree sample points in the same (sample index, segment index) order."""
    n_seg = s0.shape[0]
    count = 0
    max_n = 0
    for i in range(n_seg):
        if n_per_seg[i] > max_n:
            max_n = n_per_seg[i]
    for k in range(max_n):
        for i in range(n_seg):
            n = n_per_seg[i]
            if k >= n:
                continue
            frac = (k + 0.5) / n
            ax = s0[i, 0]
            ay = s0[i, 1]
            bx = s1[i, 0]
            by = s1[i, 1]
            out_pts[count, 0] = ax + frac * (bx - ax)
            out_pts[count, 1] = ay + frac * (by - ay)
            out_lane[count] = lane_arr[i]
            out_heading[count] = np.arctan2(by - ay, bx - ax)
            count += 1
    return count


@njit(cache=True, parallel=False, fastmath=False)
def lane_crossing_pairs(
    s0,
    s1,
    seg_lane_idx,
    lane_start,
    lane_end,
    min_cx,
    min_cy,
    n_cx,
    n_cy,
    cell,
    endpoint_margin,
    out_mask,
):
    """Mark lane pairs whose centerline segments cross or overlap (same grid rules)."""
    m = s0.shape[0]
    k_lanes = lane_start.shape[0]
    if m == 0:
        return
    c0x = np.empty(m, dtype=np.int64)
    c0y = np.empty(m, dtype=np.int64)
    c1x = np.empty(m, dtype=np.int64)
    c1y = np.empty(m, dtype=np.int64)
    seg_minx = np.empty(m, dtype=np.float64)
    seg_maxx = np.empty(m, dtype=np.float64)
    seg_miny = np.empty(m, dtype=np.float64)
    seg_maxy = np.empty(m, dtype=np.float64)
    for i in range(m):
        ax = s0[i, 0]
        ay = s0[i, 1]
        bx = s1[i, 0]
        by = s1[i, 1]
        minx = min(ax, bx)
        maxx = max(ax, bx)
        miny = min(ay, by)
        maxy = max(ay, by)
        seg_minx[i] = minx
        seg_maxx[i] = maxx
        seg_miny[i] = miny
        seg_maxy[i] = maxy
        c0x[i] = int(np.floor(minx / cell)) - min_cx
        c1x[i] = int(np.floor(maxx / cell)) - min_cx
        c0y[i] = int(np.floor(miny / cell)) - min_cy
        c1y[i] = int(np.floor(maxy / cell)) - min_cy
    n_cells = n_cx * n_cy
    offsets = np.zeros(n_cells + 1, dtype=np.int64)
    for i in range(m):
        for cx in range(c0x[i], c1x[i] + 1):
            for cy in range(c0y[i], c1y[i] + 1):
                offsets[cx * n_cy + cy + 1] += 1
    for c in range(n_cells):
        offsets[c + 1] += offsets[c]
    total = int(offsets[n_cells])
    cursor = offsets[:-1].copy()
    cell_segs = np.empty(total, dtype=np.int64)
    for i in range(m):
        for cx in range(c0x[i], c1x[i] + 1):
            for cy in range(c0y[i], c1y[i] + 1):
                pos = cx * n_cy + cy
                cell_segs[cursor[pos]] = i
                cursor[pos] += 1
    eps = 1e-9
    for c in range(n_cells):
        start = offsets[c]
        end = offsets[c + 1]
        for ii in range(start, end - 1):
            lo = cell_segs[ii]
            for jj in range(ii + 1, end):
                hi = cell_segs[jj]
                if lo == hi:
                    continue
                li = seg_lane_idx[lo]
                lj = seg_lane_idx[hi]
                if li == lj:
                    continue
                if (
                    seg_minx[lo] > seg_maxx[hi] + eps
                    or seg_minx[hi] > seg_maxx[lo] + eps
                    or seg_miny[lo] > seg_maxy[hi] + eps
                    or seg_miny[hi] > seg_maxy[lo] + eps
                ):
                    continue
                a = lo
                b = hi
                if li > lj:
                    a = hi
                    b = lo
                    tmp = li
                    li = lj
                    lj = tmp
                flat = li * k_lanes + lj
                if out_mask[flat]:
                    continue
                p0x = s0[a, 0]
                p0y = s0[a, 1]
                rx = s1[a, 0] - p0x
                ry = s1[a, 1] - p0y
                q0x = s0[b, 0]
                q0y = s0[b, 1]
                sx = s1[b, 0] - q0x
                sy = s1[b, 1] - q0y
                qmpx = q0x - p0x
                qmpy = q0y - p0y
                denom = rx * sy - ry * sx
                hit = False
                t_hit = 0.0
                if abs(denom) > 1e-10:
                    t = (qmpx * sy - qmpy * sx) / denom
                    u = (qmpx * ry - qmpy * rx) / denom
                    if t >= -eps and t <= 1.0 + eps and u >= -eps and u <= 1.0 + eps:
                        hit = True
                        t_hit = t
                else:
                    rlen2 = rx * rx + ry * ry
                    if rlen2 < 1e-18:
                        rlen2 = 1e-18
                    t0 = (qmpx * rx + qmpy * ry) / rlen2
                    t1 = ((sx + qmpx) * rx + (sy + qmpy) * ry) / rlen2
                    lo_t = max(0.0, min(t0, t1))
                    hi_t = min(1.0, max(t0, t1))
                    if (hi_t - lo_t) * np.sqrt(rlen2) > 1.0:
                        hit = True
                        t_hit = 0.5 * (lo_t + hi_t)
                if not hit:
                    continue
                ix = p0x + t_hit * rx
                iy = p0y + t_hit * ry
                li_idx = li
                lj_idx = lj
                d1 = np.sqrt(
                    (ix - lane_start[li_idx, 0]) ** 2 + (iy - lane_start[li_idx, 1]) ** 2
                )
                d2 = np.sqrt(
                    (ix - lane_end[li_idx, 0]) ** 2 + (iy - lane_end[li_idx, 1]) ** 2
                )
                d3 = np.sqrt(
                    (ix - lane_start[lj_idx, 0]) ** 2 + (iy - lane_start[lj_idx, 1]) ** 2
                )
                d4 = np.sqrt(
                    (ix - lane_end[lj_idx, 0]) ** 2 + (iy - lane_end[lj_idx, 1]) ** 2
                )
                if min(min(d1, d2), min(d3, d4)) > endpoint_margin:
                    out_mask[flat] = True


@njit(cache=True, parallel=False, fastmath=False)
def lane_candidate_compact(
    dists,
    idxs,
    h_valid,
    sample_heading,
    sample_lane_idx,
    sample_bike,
    exclude_bike,
    use_gate,
    gate_rad,
    k_query,
    two_pi,
    pi,
    dense_lane_ids,
    out_active,
    out_mask,
    counts,
    exact_all,
):
    """Candidate lanes without materialising an all-lanes mask per time step."""
    t_len = dists.shape[0]
    n_q_max = dists.shape[1]
    k_lanes = dense_lane_ids.shape[0]
    n_samples = sample_heading.shape[0]
    seen = np.zeros(k_lanes, dtype=np.bool_)
    dense = 0
    for t in range(t_len):
        hv = h_valid[t]
        count = 0
        n_q = counts[t] if exact_all else n_q_max
        for q in range(n_q):
            d = dists[t, q]
            if not np.isfinite(d):
                continue
            idx = idxs[t, q]
            if idx < 0 or idx >= n_samples:
                continue
            keep = True
            if use_gate:
                sh = sample_heading[idx]
                if np.isfinite(sh):
                    diff = hv - sh
                    wrapped = (diff + pi) % two_pi - pi
                    if abs(wrapped) > gate_rad:
                        keep = False
            if not keep:
                continue
            count += 1
            li = sample_lane_idx[idx]
            if li >= 0 and not (exclude_bike and sample_bike[idx]):
                seen[li] = True
        if count >= k_query and not exact_all:
            dense = 1
    count_active = 0
    for li in range(k_lanes):
        if seen[li]:
            out_active[count_active] = li
            count_active += 1
    if count_active > 1:
        ids = np.empty(count_active, dtype=np.int64)
        for u in range(count_active):
            ids[u] = dense_lane_ids[out_active[u]]
        order = np.argsort(ids)
        tmp = np.empty(count_active, dtype=np.int64)
        for u in range(count_active):
            tmp[u] = out_active[u]
        for u in range(count_active):
            out_active[u] = tmp[order[u]]
    mapping = np.full(k_lanes, -1, dtype=np.int64)
    for u in range(count_active):
        mapping[out_active[u]] = u
    for t in range(t_len):
        hv = h_valid[t]
        n_q = counts[t] if exact_all else n_q_max
        for q in range(n_q):
            d = dists[t, q]
            if not np.isfinite(d):
                continue
            idx = idxs[t, q]
            if idx < 0 or idx >= n_samples:
                continue
            if use_gate:
                sh = sample_heading[idx]
                if np.isfinite(sh):
                    diff = hv - sh
                    wrapped = (diff + pi) % two_pi - pi
                    if abs(wrapped) > gate_rad:
                        continue
            li = sample_lane_idx[idx]
            if li < 0 or (exclude_bike and sample_bike[idx]):
                continue
            u = mapping[li]
            if u >= 0:
                out_mask[t, u] = True
    return dense, count_active


@njit(cache=True, parallel=False, fastmath=False)
def first_moving_heading(valid, xy, vel, heading, min_speed):
    """First finite heading at a moving step, or the first finite heading."""
    n = valid.shape[0]
    first_h = np.nan
    for t in range(n):
        if not valid[t]:
            continue
        if not (np.isfinite(xy[t, 0]) and np.isfinite(xy[t, 1])):
            continue
        h = heading[t]
        if not np.isfinite(h):
            continue
        if first_h != first_h:
            first_h = h
        vx = vel[t, 0]
        vy = vel[t, 1]
        speed = np.sqrt(vx * vx + vy * vy)
        if np.isfinite(speed) and speed >= min_speed:
            return float(h)
    return float(first_h)


@njit(cache=True, parallel=False, fastmath=False)
def polyline_polygon_intersects(points, verts, offsets, signs):
    """Whether a polyline touches or enters a polygon (including its boundary)."""
    n_pts = points.shape[0]
    n_rings = offsets.shape[0] - 1
    if n_pts == 0:
        return False
    if _point_in_polygon(verts, offsets, signs, points[0, 0], points[0, 1]):
        return True
    if n_pts == 1:
        px = points[0, 0]
        py = points[0, 1]
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 1:
                continue
            for idx in range(start, end):
                nxt = idx + 1
                if nxt == end:
                    nxt = start
                if (
                    _point_segment_distance(
                        px, py, verts[idx, 0], verts[idx, 1], verts[nxt, 0], verts[nxt, 1]
                    )
                    <= 1e-12
                ):
                    return True
        return False
    for i in range(n_pts - 1):
        ax = points[i, 0]
        ay = points[i, 1]
        bx = points[i + 1, 0]
        by = points[i + 1, 1]
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 1:
                continue
            for idx in range(start, end):
                nxt = idx + 1
                if nxt == end:
                    nxt = start
                if _segments_intersect(
                    ax, ay, bx, by, verts[idx, 0], verts[idx, 1], verts[nxt, 0], verts[nxt, 1]
                ):
                    return True
    return False


@njit(cache=True, parallel=False, fastmath=False)
def run_approach_heading(speeds, heading, steps, min_speed):
    """Heading at the first moving finite step, else the first finite heading."""
    n = steps.shape[0]
    first_h = np.nan
    for i in range(n):
        t = steps[i]
        h = heading[t]
        if not np.isfinite(h):
            continue
        if first_h != first_h:
            first_h = h
        sp = speeds[t]
        if np.isfinite(sp) and sp >= min_speed:
            return float(h)
    return float(first_h)


@njit(cache=True, parallel=False, fastmath=False)
def relative_progress_degrees(heading, steps, approach_heading, pi, two_pi, out):
    """Degrees of unwrapped heading relative to the approach heading."""
    n = steps.shape[0]
    if n == 0:
        return 0
    correction = 0.0
    prev = 0.0
    for i in range(n):
        t = steps[i]
        wrapped = heading[t] - approach_heading
        wrapped = (wrapped + pi) % two_pi - pi
        if i > 0:
            delta = wrapped - prev
            if delta > pi:
                correction -= two_pi
            elif delta < -pi:
                correction += two_pi
        out[i] = (wrapped + correction) * 57.29577951308232
        prev = wrapped
    return n

@njit(cache=True, parallel=False, fastmath=False)
def polyline_tangents_prepared(seg, seg_len, cum, total, s_values, out_x, out_y, out_valid):
    """Unit tangents at each arclength, matching geometry.polyline_tangent."""
    m = seg.shape[0]
    n = s_values.shape[0]
    for j in range(n):
        out_valid[j] = False
        if m < 1 or total <= 1e-9:
            continue
        s = s_values[j]
        if not np.isfinite(s):
            continue
        sc = s
        if sc < 0.0:
            sc = 0.0
        elif sc > total:
            sc = total
        k = np.searchsorted(cum, sc, side="right") - 1
        if k < 0:
            k = 0
        elif k > m - 1:
            k = m - 1
        while k < m - 1 and seg_len[k] <= 1e-9:
            k += 1
        sx = seg[k, 0]
        sy = seg[k, 1]
        norm = np.sqrt(sx * sx + sy * sy)
        if not np.isfinite(norm) or norm <= 1e-9:
            continue
        out_x[j] = sx / norm
        out_y[j] = sy / norm
        out_valid[j] = True


@njit(cache=True, parallel=False, fastmath=False)
def extended_locate_prepared_many(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    queries,
    out_s,
    out_d,
    out_heading,
    out_valid,
):
    """Batch straight-end locate with segment bounding-box pruning."""
    n = points.shape[0]
    m = queries.shape[0]
    n_seg = n - 1
    minx = np.empty(n_seg, dtype=np.float64)
    maxx = np.empty(n_seg, dtype=np.float64)
    miny = np.empty(n_seg, dtype=np.float64)
    maxy = np.empty(n_seg, dtype=np.float64)
    for k in range(n_seg):
        ax = points[k, 0]
        ay = points[k, 1]
        bx = points[k + 1, 0]
        by = points[k + 1, 1]
        if ax <= bx:
            minx[k] = ax
            maxx[k] = bx
        else:
            minx[k] = bx
            maxx[k] = ax
        if ay <= by:
            miny[k] = ay
            maxy[k] = by
        else:
            miny[k] = by
            maxy[k] = ay
    for i in range(m):
        qx = queries[i, 0]
        qy = queries[i, 1]
        best_d2 = np.inf
        best_k = 0
        best_t = 0.0
        best_len = 0.0
        for k in range(n_seg):
            if qx < minx[k]:
                dxb = minx[k] - qx
            elif qx > maxx[k]:
                dxb = qx - maxx[k]
            else:
                dxb = 0.0
            if qy < miny[k]:
                dyb = miny[k] - qy
            elif qy > maxy[k]:
                dyb = qy - maxy[k]
            else:
                dyb = 0.0
            if dxb * dxb + dyb * dyb > best_d2:
                continue
            px = points[k, 0]
            py = points[k, 1]
            sx = seg[k, 0]
            sy = seg[k, 1]
            l2 = sx * sx + sy * sy
            t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = qx - (px + t * sx)
            dy = qy - (py + t * sy)
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
                best_t = t
                best_len = seg_len[k]
        s, d, _px, _py, tx, ty = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        if np.isfinite(s) and np.isfinite(d):
            if not (np.isfinite(tx) and np.isfinite(ty)):
                out_s[i] = np.nan
                out_d[i] = np.nan
                out_heading[i] = np.nan
                out_valid[i] = False
            else:
                out_s[i] = s
                out_d[i] = d
                out_heading[i] = np.arctan2(ty, tx)
                out_valid[i] = True
            continue
        if not (np.isfinite(qx) and np.isfinite(qy)):
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        best_s = cum[best_k] + best_t * best_len
        if not np.isfinite(best_s):
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        si = best_s
        if si < 0.0:
            si = 0.0
        elif si > total:
            si = total
        tx, ty, tan_valid = polyline_tangent_prepared(
            seg, seg_len, cum, total, si
        )
        if not tan_valid:
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        heading = np.arctan2(ty, tx)
        px, py = polyline_sample_position_prepared(points, cum, total, si)
        dx = qx - px
        dy = qy - py
        along = dx * tx + dy * ty
        lateral = tx * dy - ty * dx
        if si <= 1e-9 and along < 0.0:
            out_s[i] = along
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True
        elif si >= total - 1e-9 and along > 0.0:
            out_s[i] = total + along
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True
        else:
            out_s[i] = si
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True


@njit(cache=True, parallel=False, fastmath=False)
def branch_distance_score(points, cum, total, upto, follow):
    """Mean distance from evenly spaced samples along a branch to ``follow``.

    Returns NaN when any sample-to-follow distance is non-finite.
    """
    n = int(np.ceil(upto / 2.0)) + 1
    if n < 2:
        n = 2
    m = follow.shape[0]
    if n <= 1 or m == 0:
        return np.nan
    step = upto / (n - 1)
    n_seg = points.shape[0] - 1
    if m > 1:
        fsx = np.empty(m - 1, dtype=np.float64)
        fsy = np.empty(m - 1, dtype=np.float64)
        fl2 = np.empty(m - 1, dtype=np.float64)
        fminx = np.empty(m - 1, dtype=np.float64)
        fmaxx = np.empty(m - 1, dtype=np.float64)
        fminy = np.empty(m - 1, dtype=np.float64)
        fmaxy = np.empty(m - 1, dtype=np.float64)
        for k in range(m - 1):
            ax = follow[k, 0]
            ay = follow[k, 1]
            bx = follow[k + 1, 0]
            by = follow[k + 1, 1]
            sx = bx - ax
            sy = by - ay
            fsx[k] = sx
            fsy[k] = sy
            fl2[k] = sx * sx + sy * sy
            if ax <= bx:
                fminx[k] = ax
                fmaxx[k] = bx
            else:
                fminx[k] = bx
                fmaxx[k] = ax
            if ay <= by:
                fminy[k] = ay
                fmaxy[k] = by
            else:
                fminy[k] = by
                fmaxy[k] = ay
    else:
        fsx = np.zeros(0, dtype=np.float64)
        fsy = np.zeros(0, dtype=np.float64)
        fl2 = np.zeros(0, dtype=np.float64)
        fminx = np.zeros(0, dtype=np.float64)
        fmaxx = np.zeros(0, dtype=np.float64)
        fminy = np.zeros(0, dtype=np.float64)
        fmaxy = np.zeros(0, dtype=np.float64)
    total_d = 0.0
    k_cur = 0
    prev_best = 0
    for j in range(n):
        s = upto if j == n - 1 else j * step
        if total <= 1e-9:
            px = points[0, 0]
            py = points[0, 1]
        else:
            sc = s
            if sc < 0.0:
                sc = 0.0
            elif sc > total:
                sc = total
            while k_cur < n_seg - 1 and cum[k_cur + 1] <= sc:
                k_cur += 1
            k = k_cur
            sx = points[k + 1, 0] - points[k, 0]
            sy = points[k + 1, 1] - points[k, 1]
            seg_len = cum[k + 1] - cum[k]
            local = sc - cum[k]
            scale = local / seg_len if seg_len > 1e-12 else 0.0
            px = points[k, 0] + scale * sx
            py = points[k, 1] + scale * sy
        if m == 1:
            dx = px - follow[0, 0]
            dy = py - follow[0, 1]
            d = np.sqrt(dx * dx + dy * dy)
        else:
            # Seed with the previous nearest segment so the bounding-box
            # screen has a tight upper bound for the rest of the polyline.
            k0 = prev_best
            ax = follow[k0, 0]
            ay = follow[k0, 1]
            sx = fsx[k0]
            sy = fsy[k0]
            t = ((px - ax) * sx + (py - ay) * sy) / max(fl2[k0], 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = px - (ax + t * sx)
            dy = py - (ay + t * sy)
            best_d2 = dx * dx + dy * dy
            best_k = k0
            for k in range(m - 1):
                if k == k0:
                    continue
                if px < fminx[k]:
                    dxb = fminx[k] - px
                elif px > fmaxx[k]:
                    dxb = px - fmaxx[k]
                else:
                    dxb = 0.0
                if py < fminy[k]:
                    dyb = fminy[k] - py
                elif py > fmaxy[k]:
                    dyb = py - fmaxy[k]
                else:
                    dyb = 0.0
                if dxb * dxb + dyb * dyb > best_d2:
                    continue
                ax = follow[k, 0]
                ay = follow[k, 1]
                sx = fsx[k]
                sy = fsy[k]
                t = ((px - ax) * sx + (py - ay) * sy) / max(fl2[k], 1e-18)
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx = px - (ax + t * sx)
                dy = py - (ay + t * sy)
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_k = k
            prev_best = best_k
            d = np.sqrt(best_d2)
        if not np.isfinite(d):
            return np.nan
        total_d += d
    return total_d / n

@njit(cache=True, parallel=False, fastmath=False)
def dp_segment_endpoints(costs, out):
    """Breakpoints of the penalised segment DP; returns the count written."""
    m = costs.shape[0]
    if m <= 1:
        if m == 1:
            out[0] = 0
            return 1
        return 0
    best = np.full(m, np.inf)
    back = np.zeros(m, dtype=np.int64)
    best[1] = costs[0, 1]
    for j in range(2, m):
        best_val = np.inf
        arg = -1
        saw_nan = False
        for i in range(1, j):
            cand = costs[i, j] + best[i]
            if np.isnan(cand):
                if not saw_nan:
                    best_val = cand
                    arg = i
                    saw_nan = True
            elif (not saw_nan) and cand < best_val:
                best_val = cand
                arg = i
        base_cost = costs[0, j]
        if base_cost <= best_val:
            best[j] = base_cost
        else:
            best[j] = best_val
            back[j] = arg
    if not np.isfinite(best[m - 1]):
        out[0] = 0
        out[1] = m - 1
        return 2
    count = 0
    cur = m - 1
    out[count] = cur
    count += 1
    while back[cur] > 0:
        cur = int(back[cur])
        out[count] = cur
        count += 1
    out[count] = 0
    count += 1
    i = 0
    j = count - 1
    while i < j:
        tmp = out[i]
        out[i] = out[j]
        out[j] = tmp
        i += 1
        j -= 1
    return count


@njit(cache=True, parallel=False, fastmath=False)
def continuous_spline_solve(
    y,
    active_mask,
    seg_a,
    seg_b,
    seg_stop,
    p_w,
    p_wy,
    p_wyy,
    p_wk,
    p_wkk,
    p_wky,
    z_out,
):
    """Solve the continuous-spline knot values and return the active SSE."""
    n_seg = seg_a.shape[0]
    n_knots = n_seg + 1
    fixed = np.zeros(n_knots, dtype=np.bool_)
    for r in range(n_seg):
        if seg_stop[r]:
            fixed[r] = True
            fixed[r + 1] = True
    free_map = np.full(n_knots, -1, dtype=np.int64)
    n_free = 0
    for q in range(n_knots):
        if not fixed[q]:
            free_map[q] = n_free
            n_free += 1
    for q in range(n_knots):
        z_out[q] = 0.0
    syy_total = float(p_wyy[y.shape[0]])
    if n_free == 0:
        return syy_total
    diag = np.zeros(n_free, dtype=np.float64)
    n_off = n_free - 1
    if n_off < 0:
        n_off = 0
    off = np.zeros(n_off, dtype=np.float64)
    rhs = np.zeros(n_free, dtype=np.float64)
    for r in range(n_seg):
        a = int(seg_a[r])
        b = int(seg_b[r])
        if bool(seg_stop[r]) or b <= a:
            continue
        f0 = int(free_map[r])
        f1 = int(free_map[r + 1])
        if f0 < 0 and f1 < 0:
            continue
        if b - a >= 2:
            lo = a + 1
            hi = b - 1
            n = float(p_w[hi + 1] - p_w[lo])
            if n > 0.0:
                s1 = float(p_wk[hi + 1] - p_wk[lo])
                s2 = float(p_wkk[hi + 1] - p_wkk[lo])
                sy = float(p_wy[hi + 1] - p_wy[lo])
                sty = float(p_wky[hi + 1] - p_wky[lo])
                d = float(b - a)
                inv = 1.0 / d
                inv2 = inv * inv
                c00 = (b * b * n - 2.0 * b * s1 + s2) * inv2
                c11 = (s2 - 2.0 * a * s1 + a * a * n) * inv2
                c01 = ((a + b) * s1 - s2 - a * b * n) * inv2
                r0 = (b * sy - sty) * inv
                r1 = (sty - a * sy) * inv
                if f0 >= 0:
                    diag[f0] += c00
                    rhs[f0] += r0
                if f1 >= 0:
                    diag[f1] += c11
                    rhs[f1] += r1
                if f0 >= 0 and f1 >= 0:
                    lo_f = f0 if f0 < f1 else f1
                    off[lo_f] += c01
    for q in range(n_knots):
        k = int(seg_a[0]) if q == 0 else int(seg_b[q - 1])
        fq = int(free_map[q])
        if fq >= 0 and bool(active_mask[k]):
            diag[fq] += 1.0
            rhs[fq] += float(y[k])
    b_diag = diag.copy()
    d = rhs.copy()
    for i in range(1, n_free):
        denom = b_diag[i - 1]
        w = off[i - 1] / denom if denom != 0.0 else 0.0
        b_diag[i] -= w * off[i - 1]
        d[i] -= w * d[i - 1]
    sol = np.zeros(n_free, dtype=np.float64)
    if b_diag[n_free - 1] != 0.0:
        sol[n_free - 1] = d[n_free - 1] / b_diag[n_free - 1]
    for i in range(n_free - 2, -1, -1):
        if b_diag[i] != 0.0:
            sol[i] = (d[i] - off[i] * sol[i + 1]) / b_diag[i]
        else:
            sol[i] = 0.0
    dot = 0.0
    for q in range(n_knots):
        fq = int(free_map[q])
        if fq >= 0:
            val = float(sol[fq])
            z_out[q] = val
            dot += val * float(rhs[fq])
    sse = syy_total - dot
    if sse < 0.0:
        sse = 0.0
    return sse


@njit(cache=True, parallel=False, fastmath=False)
def polyline_project_many_within(points, queries, lateral_tol, out_s, out_d):
    """Project points, but only report exact values for points within ``lateral_tol``.

    A query farther than ``lateral_tol`` from every segment gets ``inf``
    distance.  This matches ``polyline_project_many`` for every point whose
    distance is at most ``lateral_tol`` while skipping segment arithmetic far
    from the query.
    """
    n = points.shape[0]
    m = queries.shape[0]
    if n < 2:
        if n == 0:
            for j in range(m):
                out_s[j] = 0.0
                out_d[j] = np.inf
            return
        for j in range(m):
            dx = queries[j, 0] - points[0, 0]
            dy = queries[j, 1] - points[0, 1]
            out_s[j] = 0.0
            out_d[j] = np.sqrt(dx * dx + dy * dy)
        return
    l2 = np.empty(n - 1, dtype=np.float64)
    seg_len = np.empty(n - 1, dtype=np.float64)
    cum = np.empty(n, dtype=np.float64)
    segx = np.empty(n - 1, dtype=np.float64)
    segy = np.empty(n - 1, dtype=np.float64)
    minx = np.empty(n - 1, dtype=np.float64)
    maxx = np.empty(n - 1, dtype=np.float64)
    miny = np.empty(n - 1, dtype=np.float64)
    maxy = np.empty(n - 1, dtype=np.float64)
    cum[0] = 0.0
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        segx[k] = sx
        segy[k] = sy
        raw = sx * sx + sy * sy
        if raw < 1e-12:
            raw = 1e-12
        l2[k] = raw
        seg_len[k] = np.sqrt(raw)
        cum[k + 1] = cum[k] + seg_len[k]
        px = points[k, 0]
        py = points[k, 1]
        if sx >= 0.0:
            minx[k] = px
            maxx[k] = px + sx
        else:
            minx[k] = px + sx
            maxx[k] = px
        if sy >= 0.0:
            miny[k] = py
            maxy[k] = py + sy
        else:
            miny[k] = py + sy
            maxy[k] = py
    tol = float(lateral_tol)
    for j in range(m):
        qx = queries[j, 0]
        qy = queries[j, 1]
        best_d2 = np.inf
        best_idx = -1
        best_t = 0.0
        for k in range(n - 1):
            if qx < minx[k] - tol or qx > maxx[k] + tol or qy < miny[k] - tol or qy > maxy[k] + tol:
                continue
            px = points[k, 0]
            py = points[k, 1]
            t = ((qx - px) * segx[k] + (qy - py) * segy[k]) / l2[k]
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            gx = px + t * segx[k]
            gy = py + t * segy[k]
            dx = qx - gx
            dy = qy - gy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_idx = k
                best_t = t
        if best_idx < 0:
            out_s[j] = 0.0
            out_d[j] = np.inf
        else:
            out_s[j] = cum[best_idx] + best_t * seg_len[best_idx]
            out_d[j] = np.sqrt(best_d2)


@njit(cache=True, parallel=False, fastmath=False)
def polygon_boxes_area(
    verts, offsets, signs, centers, headings, half_l, half_w, out_area
):
    """Overlap area of oriented boxes with a polygon (no boundary distance)."""
    n_boxes = centers.shape[0]
    n_verts = verts.shape[0]
    n_rings = offsets.shape[0] - 1
    lx = np.empty(n_verts, dtype=np.float64)
    ly = np.empty(n_verts, dtype=np.float64)
    x0 = np.empty(16, dtype=np.float64)
    y0 = np.empty(16, dtype=np.float64)
    x1 = np.empty(16, dtype=np.float64)
    y1 = np.empty(16, dtype=np.float64)
    for b in range(n_boxes):
        cx = centers[b, 0]
        cy = centers[b, 1]
        h = headings[b]
        ux = np.cos(h)
        uy = np.sin(h)
        vx = -uy
        vy = ux
        total_area = 0.0
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 3:
                continue
            for idx in range(start, end):
                dx = verts[idx, 0] - cx
                dy = verts[idx, 1] - cy
                lx[idx] = dx * ux + dy * uy
                ly[idx] = dx * vx + dy * vy
            p0x = lx[start]
            p0y = ly[start]
            ring_signed = 0.0
            for idx in range(start + 1, end - 1):
                ax = p0x
                ay = p0y
                bx = lx[idx]
                by = ly[idx]
                cxp = lx[idx + 1]
                cyp = ly[idx + 1]
                if (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax) == 0.0:
                    continue
                ring_signed += _triangle_clip_area(
                    ax, ay, bx, by, cxp, cyp, -half_l, half_l, -half_w, half_w, x0, y0, x1, y1
                )
            ring_area = ring_signed
            if ring_area < 0.0:
                ring_area = -ring_area
            total_area += signs[k] * ring_area
        if total_area < 0.0:
            total_area = 0.0
        out_area[b] = total_area


@njit(cache=True, parallel=False, fastmath=False)
def polyline_total_length(points):
    """Arclength using the same accumulation order as ``polyline_prepare_core``."""
    n = points.shape[0]
    if n < 2:
        return 0.0
    total = 0.0
    for k in range(n - 1):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        total += np.sqrt(sx * sx + sy * sy)
    return total


@njit(cache=True, parallel=False, fastmath=False)
def polygon_boxes_geometry_limited(
    verts, offsets, signs, centers, headings, half_l, half_w, cutoffs, out_area, out_dist
):
    """Like ``polygon_box_geometry`` but skips boxes farther than their cutoff.

    For a box whose bounding box is farther than ``cutoffs[b]`` from the
    polygon bounding box, the true distance is larger than the cutoff; it is
    reported as ``cutoff + 1`` and the area is zero.  Boxes within the cutoff
    get the exact area and boundary distance.
    """
    n_boxes = centers.shape[0]
    n_verts = verts.shape[0]
    n_rings = offsets.shape[0] - 1
    if n_verts > 0:
        poly_minx = verts[0, 0]
        poly_maxx = verts[0, 0]
        poly_miny = verts[0, 1]
        poly_maxy = verts[0, 1]
        for i in range(1, n_verts):
            if verts[i, 0] < poly_minx:
                poly_minx = verts[i, 0]
            if verts[i, 0] > poly_maxx:
                poly_maxx = verts[i, 0]
            if verts[i, 1] < poly_miny:
                poly_miny = verts[i, 1]
            if verts[i, 1] > poly_maxy:
                poly_maxy = verts[i, 1]
    else:
        poly_minx = poly_maxx = poly_miny = poly_maxy = 0.0
    lx = np.empty(n_verts, dtype=np.float64)
    ly = np.empty(n_verts, dtype=np.float64)
    x0 = np.empty(16, dtype=np.float64)
    y0 = np.empty(16, dtype=np.float64)
    x1 = np.empty(16, dtype=np.float64)
    y1 = np.empty(16, dtype=np.float64)
    box_x = np.empty(4, dtype=np.float64)
    box_y = np.empty(4, dtype=np.float64)
    for b in range(n_boxes):
        cx = centers[b, 0]
        cy = centers[b, 1]
        h = headings[b]
        ux = np.cos(h)
        uy = np.sin(h)
        vx = -uy
        vy = ux
        for c in range(4):
            su = half_l if c in (0, 3) else -half_l
            sv = half_w if c in (0, 1) else -half_w
            box_x[c] = cx + su * ux + sv * vx
            box_y[c] = cy + su * uy + sv * vy
        box_minx = box_x[0]
        box_maxx = box_x[0]
        box_miny = box_y[0]
        box_maxy = box_y[0]
        for c in range(1, 4):
            if box_x[c] < box_minx:
                box_minx = box_x[c]
            if box_x[c] > box_maxx:
                box_maxx = box_x[c]
            if box_y[c] < box_miny:
                box_miny = box_y[c]
            if box_y[c] > box_maxy:
                box_maxy = box_y[c]
        gapx = 0.0
        if box_maxx < poly_minx:
            gapx = poly_minx - box_maxx
        elif box_minx > poly_maxx:
            gapx = box_minx - poly_maxx
        gapy = 0.0
        if box_maxy < poly_miny:
            gapy = poly_miny - box_maxy
        elif box_miny > poly_maxy:
            gapy = box_miny - poly_maxy
        cutoff = cutoffs[b]
        if gapx * gapx + gapy * gapy > cutoff * cutoff:
            out_area[b] = 0.0
            out_dist[b] = cutoff + 1.0
            continue
        disjoint = gapx > 0.0 or gapy > 0.0
        total_area = 0.0
        any_vertex_in_box = False
        if not disjoint:
            for k in range(n_rings):
                start = offsets[k]
                end = offsets[k + 1]
                if end - start < 3:
                    continue
                for idx in range(start, end):
                    dx = verts[idx, 0] - cx
                    dy = verts[idx, 1] - cy
                    px_l = dx * ux + dy * uy
                    py_l = dx * vx + dy * vy
                    lx[idx] = px_l
                    ly[idx] = py_l
                    if -half_l <= px_l <= half_l and -half_w <= py_l <= half_w:
                        any_vertex_in_box = True
                p0x = lx[start]
                p0y = ly[start]
                ring_signed = 0.0
                for idx in range(start + 1, end - 1):
                    ax = p0x
                    ay = p0y
                    bx = lx[idx]
                    by = ly[idx]
                    cxp = lx[idx + 1]
                    cyp = ly[idx + 1]
                    if (bx - ax) * (cyp - ay) - (by - ay) * (cxp - ax) == 0.0:
                        continue
                    ring_signed += _triangle_clip_area(
                        ax, ay, bx, by, cxp, cyp, -half_l, half_l, -half_w, half_w, x0, y0, x1, y1
                    )
                ring_area = ring_signed
                if ring_area < 0.0:
                    ring_area = -ring_area
                total_area += signs[k] * ring_area
            if total_area < 0.0:
                total_area = 0.0
        out_area[b] = total_area
        if not disjoint and (
            any_vertex_in_box or _point_in_polygon(verts, offsets, signs, box_x[0], box_y[0])
        ):
            out_dist[b] = 0.0
            continue
        best = np.inf
        for k in range(n_rings):
            start = offsets[k]
            end = offsets[k + 1]
            if end - start < 1:
                continue
            for idx in range(start, end):
                nxt = idx + 1
                if nxt == end:
                    nxt = start
                px = verts[idx, 0]
                py = verts[idx, 1]
                qx = verts[nxt, 0]
                qy = verts[nxt, 1]
                for e in range(4):
                    e2 = e + 1
                    if e2 == 4:
                        e2 = 0
                    d = _segment_segment_distance(
                        box_x[e], box_y[e], box_x[e2], box_y[e2], px, py, qx, qy
                    )
                    if d < best:
                        best = d
        if best <= 0.0:
            best = 0.0
        out_dist[b] = best


@njit(cache=True, parallel=False, fastmath=False)
def leader_geometric_masks(
    xy_c,
    dirs_c,
    dir_ok_c,
    ok_c,
    xy_a,
    dirs_a,
    dir_ok_a,
    speed_a,
    min_ahead,
    max_gap,
    max_headway,
    lateral_m,
    tight_m,
    same_dir_rad,
    straight_out,
    tight_out,
):
    """Per-candidate/step straight-follow masks for ``_leader_masks``."""
    n_cand = xy_c.shape[0]
    n_steps = xy_c.shape[1]
    for ci in range(n_cand):
        for t in range(n_steps):
            straight_out[ci, t] = False
            rx = xy_c[ci, t, 0] - xy_a[t, 0]
            ry = xy_c[ci, t, 1] - xy_a[t, 1]
            ax = dirs_a[t, 0]
            ay = dirs_a[t, 1]
            lat = abs(ax * ry - ay * rx)
            tight = lat <= tight_m
            tight_out[ci, t] = tight
            if not ok_c[ci, t]:
                continue
            lon = rx * ax + ry * ay
            if not (dir_ok_a[t] and dir_ok_c[ci, t]):
                continue
            dot = ax * dirs_c[ci, t, 0] + ay * dirs_c[ci, t, 1]
            if dot > 1.0:
                dot = 1.0
            elif dot < -1.0:
                dot = -1.0
            angle = np.arccos(dot)
            if not (angle < same_dir_rad):
                continue
            if lon <= 0.0 or lat > lateral_m:
                continue
            if lon <= max_gap:
                straight_out[ci, t] = True
                continue
            sp = speed_a[t]
            headway = lon / sp if sp > 0.5 else lon
            if headway <= max_headway:
                straight_out[ci, t] = True


@njit(cache=True, parallel=False, fastmath=False)
def polyline_distances_multi(flat_points, offsets, lane_indices, qx, qy, out):
    """Distance from one point to each selected sub-polyline in a flat array."""
    for j in range(lane_indices.shape[0]):
        lane_i = lane_indices[j]
        start = offsets[lane_i]
        end = offsets[lane_i + 1]
        n = end - start
        if n == 0:
            out[j] = np.inf
            continue
        if n == 1:
            dx = qx - flat_points[start, 0]
            dy = qy - flat_points[start, 1]
            out[j] = np.sqrt(dx * dx + dy * dy)
            continue
        best_d2 = np.inf
        for k in range(start, end - 1):
            px = flat_points[k, 0]
            py = flat_points[k, 1]
            sx = flat_points[k + 1, 0] - px
            sy = flat_points[k + 1, 1] - py
            l2 = sx * sx + sy * sy
            t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            gx = px + t * sx
            gy = py + t * sy
            dx = qx - gx
            dy = qy - gy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
        out[j] = np.sqrt(best_d2)


@njit(cache=True, parallel=False, fastmath=False)
def lane_index_prepare_flat(
    points,
    offsets,
    seg,
    seg_len,
    cum,
    next_good,
    seg_off,
    first_idx,
    last_idx,
    total,
    valid,
):
    """Prepare per-lane segment tables in flat arrays for candidate checks."""
    n_lanes = offsets.shape[0] - 1
    so = 0
    for i in range(n_lanes):
        start = offsets[i]
        end = offsets[i + 1]
        n = end - start
        seg_off[i] = so
        first_idx[i] = 0
        last_idx[i] = 0
        total[i] = 0.0
        valid[i] = False
        if n >= 2:
            cum[start] = 0.0
            for k in range(n - 1):
                sx = points[start + k + 1, 0] - points[start + k, 0]
                sy = points[start + k + 1, 1] - points[start + k, 1]
                seg[so + k, 0] = sx
                seg[so + k, 1] = sy
                length = np.sqrt(sx * sx + sy * sy)
                seg_len[so + k] = length
                cum[start + k + 1] = cum[start + k] + length
            total_i = cum[start + n - 1]
            total[i] = total_i
            n_seg = n - 1
            all_good = True
            for k in range(n_seg):
                if seg_len[so + k] <= 1e-9:
                    all_good = False
                    break
            if all_good:
                for k in range(n_seg):
                    next_good[so + k] = k
                first_idx[i] = 0
                last_idx[i] = n_seg - 1
                valid[i] = np.isfinite(total_i) and total_i > 1e-9
            else:
                last_good = 0
                any_good = False
                for k in range(n_seg - 1, -1, -1):
                    if seg_len[so + k] > 1e-9:
                        last_good = k
                        any_good = True
                    next_good[so + k] = last_good
                if any_good:
                    first_good = 0
                    for k in range(n_seg):
                        if seg_len[so + k] > 1e-9:
                            first_good = k
                            break
                    last_good_idx = 0
                    for k in range(n_seg - 1, -1, -1):
                        if seg_len[so + k] > 1e-9:
                            last_good_idx = k
                            break
                    first_idx[i] = first_good
                    last_idx[i] = last_good_idx
                    valid[i] = np.isfinite(total_i) and total_i > 1e-9
        so += n - 1 if n >= 2 else 0
    seg_off[n_lanes] = so


@njit(cache=True, parallel=False, fastmath=False)
def _searchsorted_right_slice(arr, start, n, value):
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[start + mid] <= value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, parallel=False, fastmath=False)
def beside_candidates_many_flat(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    seg_off,
    offsets,
    first_idx,
    last_idx,
    total,
    valid,
    lane_indices,
    bx,
    by,
    btx,
    bty,
    side_sign,
    same_dir_rad,
    min_sep,
    max_sep,
    out_sep,
):
    """Batch ``prepared_beside_candidate`` over selected flat lane indices."""
    for j in range(lane_indices.shape[0]):
        lane_i = lane_indices[j]
        out_sep[j] = -1.0
        if not valid[lane_i]:
            continue
        p0 = offsets[lane_i]
        s0 = seg_off[lane_i]
        n = offsets[lane_i + 1] - p0
        n_seg = seg_off[lane_i + 1] - s0
        total_i = total[lane_i]
        best_d2 = np.inf
        best_k = 0
        best_t = 0.0
        best_len = 0.0
        for k in range(n_seg):
            px = points[p0 + k, 0]
            py = points[p0 + k, 1]
            sx = points[p0 + k + 1, 0] - px
            sy = points[p0 + k + 1, 1] - py
            l2 = sx * sx + sy * sy
            seg_len_k = np.sqrt(l2)
            t = ((bx - px) * sx + (by - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = bx - (px + t * sx)
            dy = by - (py + t * sy)
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_k = k
                best_t = t
                best_len = seg_len_k
        s_val = cum[p0 + best_k] + best_t * best_len
        s_clip = s_val
        if s_clip < 0.0:
            s_clip = 0.0
        elif s_clip > total_i:
            s_clip = total_i
        k = _searchsorted_right_slice(cum, p0, n, s_clip) - 1
        if k < 0:
            k = 0
        elif k > n_seg - 1:
            k = n_seg - 1
        sx = points[p0 + k + 1, 0] - points[p0 + k, 0]
        sy = points[p0 + k + 1, 1] - points[p0 + k, 1]
        cum_len = cum[p0 + k + 1] - cum[p0 + k]
        local = s_clip - cum[p0 + k]
        scale = local / cum_len if cum_len > 1e-12 else 0.0
        px = points[p0 + k, 0] + scale * sx
        py = points[p0 + k, 1] + scale * sy
        seg_ids = _searchsorted_right_slice(cum, p0, n, s_clip) - 1
        if seg_ids < 0:
            seg_ids = 0
        elif seg_ids > n_seg - 1:
            seg_ids = n_seg - 1
        chosen = next_good[s0 + seg_ids]
        tx = seg[s0 + chosen, 0] / seg_len[s0 + chosen]
        ty = seg[s0 + chosen, 1] / seg_len[s0 + chosen]
        fi = first_idx[lane_i]
        li = last_idx[lane_i]
        first_tx = seg[s0 + fi, 0] / seg_len[s0 + fi]
        first_ty = seg[s0 + fi, 1] / seg_len[s0 + fi]
        first_px = points[p0 + fi, 0]
        first_py = points[p0 + fi, 1]
        last_tx = seg[s0 + li, 0] / seg_len[s0 + li]
        last_ty = seg[s0 + li, 1] / seg_len[s0 + li]
        last_px = points[p0 + li + 1, 0]
        last_py = points[p0 + li + 1, 1]
        ahead_start = (bx - first_px) * first_tx + (by - first_py) * first_ty
        ahead_end = (bx - last_px) * last_tx + (by - last_py) * last_ty
        s_c = s_val
        d_c = tx * (by - py) - ty * (bx - px)
        if not (np.isfinite(s_c) and np.isfinite(d_c)):
            continue
        if s_c <= 1e-9 and ahead_start < -1e-7:
            continue
        if s_c >= total_i - 1e-9 and ahead_end > 1e-7:
            continue
        if not (np.isfinite(s_c) and np.isfinite(d_c)):
            continue
        sc = s_c
        if sc < 0.0:
            sc = 0.0
        elif sc > total_i:
            sc = total_i
        m = n_seg
        if m < 1 or total_i <= 1e-9:
            continue
        tk = _searchsorted_right_slice(cum, p0, n, sc) - 1
        if tk < 0:
            tk = 0
        elif tk > m - 1:
            tk = m - 1
        while tk < m - 1 and seg_len[s0 + tk] <= 1e-9:
            tk += 1
        tsx = seg[s0 + tk, 0]
        tsy = seg[s0 + tk, 1]
        norm = np.sqrt(tsx * tsx + tsy * tsy)
        if not np.isfinite(norm) or norm <= 1e-9:
            continue
        tcx = tsx / norm
        tcy = tsy / norm
        dot = btx * tcx + bty * tcy
        if dot <= 0.0:
            continue
        cos_angle = dot
        if cos_angle < -1.0:
            cos_angle = -1.0
        elif cos_angle > 1.0:
            cos_angle = 1.0
        if np.arccos(cos_angle) > same_dir_rad:
            continue
        lateral = (px - bx) * (-bty) + (py - by) * btx
        if side_sign * lateral <= 0.0:
            continue
        separation = abs(lateral)
        if separation < min_sep or separation > max_sep:
            continue
        out_sep[j] = separation


@njit(cache=True, parallel=False, fastmath=False)
def boundary_fraction_kernel(
    xy,
    heading,
    t_out,
    t_in,
    verts,
    offsets,
    signs,
    half_l,
    half_w,
    area_eps,
    entering,
):
    """Binary search for the body-box boundary crossing between two steps."""
    pi = np.pi
    two_pi = 2.0 * np.pi
    xy0x = xy[t_out, 0]
    xy0y = xy[t_out, 1]
    xy1x = xy[t_in, 0]
    xy1y = xy[t_in, 1]
    h0 = heading[t_out]
    h1 = heading[t_in]
    pose_ok = (
        np.isfinite(xy0x)
        and np.isfinite(xy0y)
        and np.isfinite(xy1x)
        and np.isfinite(xy1y)
        and np.isfinite(h0)
        and np.isfinite(h1)
    )
    delta = (h1 - h0 + pi) % two_pi - pi
    centers = np.empty((1, 2), dtype=np.float64)
    headings = np.empty(1, dtype=np.float64)
    out_area = np.empty(1, dtype=np.float64)
    lo = 0.0
    hi = 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        hit = False
        if pose_ok:
            px = xy0x * (1.0 - mid) + xy1x * mid
            py = xy0y * (1.0 - mid) + xy1y * mid
            hh = h0 + mid * delta
            centers[0, 0] = px
            centers[0, 1] = py
            headings[0] = hh
            polygon_boxes_area(
                verts,
                offsets,
                signs,
                centers,
                headings,
                half_l,
                half_w,
                out_area,
            )
            hit = out_area[0] > area_eps
        if entering:
            if hit:
                hi = mid
            else:
                lo = mid
        elif hit:
            lo = mid
        else:
            hi = mid
    if entering:
        return 0.5 * (lo + hi)
    return lo


@njit(cache=True, parallel=False, fastmath=False)
def lane_index_candidates(minx, maxx, miny, maxy, qx, qy, pad, out):
    """Indices of lane bounding boxes containing ``(qx, qy)`` within ``pad``."""
    count = 0
    for i in range(minx.shape[0]):
        if (
            qx >= minx[i] - pad
            and qx <= maxx[i] + pad
            and qy >= miny[i] - pad
            and qy <= maxy[i] + pad
        ):
            out[count] = i
            count += 1
    return count


@njit(cache=True, parallel=False, fastmath=False)
def min_ttc_kernel(
    valid_s,
    valid_o,
    xy_s,
    xy_o,
    vel_s,
    vel_o,
    heading_s,
    heading_o,
    lo,
    hi,
    hl_s,
    hw_s,
    hl_o,
    hw_o,
    horizon,
):
    """Minimum oriented-box TTC over a step range; NaN when none."""
    best = np.inf
    any_hit = False
    n_steps = valid_s.shape[0]
    start = lo if lo > 0 else 0
    stop = hi if hi < n_steps - 1 else n_steps - 1
    if start > stop:
        return np.nan
    for t in range(start, stop + 1):
        if not (valid_s[t] and valid_o[t]):
            continue
        psx = xy_s[t, 0]
        psy = xy_s[t, 1]
        pox = xy_o[t, 0]
        poy = xy_o[t, 1]
        hs = heading_s[t]
        ho = heading_o[t]
        if not (
            np.isfinite(psx)
            and np.isfinite(psy)
            and np.isfinite(pox)
            and np.isfinite(poy)
            and np.isfinite(hs)
            and np.isfinite(ho)
        ):
            continue
        vsx = vel_s[t, 0]
        vsy = vel_s[t, 1]
        vox = vel_o[t, 0]
        voy = vel_o[t, 1]
        dx = pox - psx
        dy = poy - psy
        vrx = vox - vsx
        vry = voy - vsy
        cs = np.cos(hs)
        ss = np.sin(hs)
        co = np.cos(ho)
        so = np.sin(ho)
        usx = cs
        usy = ss
        vlsx = -ss
        vlsy = cs
        uox = co
        uoy = so
        vlox = -so
        vloy = co
        tau_lo = 0.0
        tau_hi = horizon
        hit = True
        # Four separating axes: subject forward/lateral, opponent forward/lateral.
        for axis in range(4):
            if axis == 0:
                ax = usx
                ay = usy
            elif axis == 1:
                ax = vlsx
                ay = vlsy
            elif axis == 2:
                ax = uox
                ay = uoy
            else:
                ax = vlox
                ay = vloy
            du = abs(ax * usx + ay * usy)
            dv = abs(ax * vlsx + ay * vlsy)
            duo = abs(ax * uox + ay * uoy)
            dvo = abs(ax * vlox + ay * vloy)
            r = du * hl_s + dv * hw_s + duo * hl_o + dvo * hw_o
            da = ax * dx + ay * dy
            va = ax * vrx + ay * vry
            if abs(va) <= 1e-09:
                if abs(da) > r + 1e-09:
                    hit = False
                    break
                continue
            t1 = (-r - da) / va
            t2 = (r - da) / va
            if t1 > t2:
                lo_t = t2
                hi_t = t1
            else:
                lo_t = t1
                hi_t = t2
            if lo_t > tau_lo:
                tau_lo = lo_t
            if hi_t < tau_hi:
                tau_hi = hi_t
            if tau_lo > tau_hi + 1e-09:
                hit = False
                break
        if not hit or tau_lo > tau_hi + 1e-09 or tau_hi < -1e-09:
            continue
        tau = tau_lo if tau_lo > 0.0 else 0.0
        if tau < best:
            best = tau
            any_hit = True
    return best if any_hit else np.nan


@njit(cache=True, parallel=False, fastmath=False)
def segment_cost_matrix_kernel(
    p_w,
    p_wy,
    p_wyy,
    p_wk,
    p_wkk,
    p_wky,
    p_ign,
    penalty,
    outlier_cost,
    max_slope,
    costs,
):
    """Fill the penalised segment-cost matrix (upper triangle)."""
    m = costs.shape[0]
    for i in range(m):
        for j in range(m):
            costs[i, j] = np.inf
    for i in range(m):
        for j in range(i + 1, m):
            sw = p_w[j + 1] - p_w[i]
            swy = p_wy[j + 1] - p_wy[i]
            swyy = p_wyy[j + 1] - p_wyy[i]
            swk = p_wk[j + 1] - p_wk[i]
            swkk = p_wkk[j + 1] - p_wkk[i]
            swky = p_wky[j + 1] - p_wky[i]
            sign = p_ign[j + 1] - p_ign[i]
            safe_w = sw if sw > 0.0 else 1.0
            centered_y = swyy - swy * swy / safe_w
            cov = swky - swk * swy / safe_w
            var = swkk - swk * swk / safe_w
            has_slope = sw >= 2.0 and var > 0.0
            safe_var = var if has_slope else 1.0
            slope = cov / safe_var if has_slope else 0.0
            sse = centered_y - cov * slope if sw >= 2.0 else 0.0
            bad_slope = has_slope and abs(slope) > max_slope + 1e-9
            if bad_slope:
                costs[i, j] = np.inf
            else:
                base = sse if sse > 0.0 else 0.0
                costs[i, j] = base + outlier_cost * sign + penalty


@njit(cache=True, parallel=False, fastmath=False)
def continuous_spline_objective_kernel(
    y,
    active_mask,
    seg_a,
    seg_b,
    seg_stop,
    p_w,
    p_wy,
    p_wyy,
    p_wk,
    p_wkk,
    p_wky,
    penalty,
    outlier_cost,
    max_accel,
    dt,
    ignored_count,
):
    """Continuous-spline solve and local-search objective in one kernel."""
    n_seg = seg_a.shape[0]
    z = np.zeros(n_seg + 1, dtype=np.float64)
    sse = continuous_spline_solve(
        y, active_mask, seg_a, seg_b, seg_stop, p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, z
    )
    violation = 0.0
    for r in range(n_seg):
        a = seg_a[r]
        b = seg_b[r]
        if (not seg_stop[r]) and b > a:
            accel = (z[r + 1] - z[r]) / ((b - a) * dt)
            excess = abs(accel) - max_accel
            if excess > 0.0:
                violation += excess * excess
    return sse + outlier_cost * ignored_count + penalty * n_seg + 1.0e4 * violation


@njit(cache=True, parallel=False, fastmath=False)
def free_motion_profile_kernel(
    s_grid,
    kappa,
    pts,
    cum,
    pos,
    pos_valid,
    v0,
    target,
    a_lat,
    a_dec,
    a_acc,
    dx,
    horizon_s,
    dt,
    curve_tol,
    s_out,
    v_out,
    curve_out,
):
    """Free-motion profile and sampled speeds along a route."""
    n_out = s_out.shape[0]
    n_pts = pts.shape[0]
    total_route = cum[n_pts - 1] if n_pts > 0 else 0.0
    s_start = 0.0
    if pos_valid and n_pts >= 2:
        px = pos[0]
        py = pos[1]
        dx0 = pts[0, 0] - px
        dy0 = pts[0, 1] - py
        if dx0 * dx0 + dy0 * dy0 > 1e-12:
            best_d2 = np.inf
            best_j = 0
            best_t = 0.0
            best_l2 = 0.0
            for k in range(n_pts - 1):
                sx = pts[k + 1, 0] - pts[k, 0]
                sy = pts[k + 1, 1] - pts[k, 1]
                l2 = sx * sx + sy * sy
                denom = l2 if l2 > 1e-18 else 1e-18
                t = ((px - pts[k, 0]) * sx + (py - pts[k, 1]) * sy) / denom
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                cx = pts[k, 0] + t * sx
                cy = pts[k, 1] + t * sy
                ex = px - cx
                ey = py - cy
                d2 = ex * ex + ey * ey
                if d2 < best_d2:
                    best_d2 = d2
                    best_j = k
                    best_t = t
                    best_l2 = l2
            s_start = cum[best_j] + best_t * np.sqrt(best_l2)
    remaining = total_route - s_start
    if remaining < 0.0:
        remaining = 0.0
    max_dist = max(v0, target) * horizon_s + 2.0
    lookahead = target * target / (2.0 * a_dec) + 2.0 if a_dec > 0.0 else 0.0
    grid_end = max(max_dist, min(remaining, max_dist + lookahead))
    n_grid = int(np.ceil(grid_end / dx)) + 1
    if n_grid < 3:
        n_grid = 3
    x = np.empty(n_grid, dtype=np.float64)
    for i in range(n_grid):
        x[i] = i * dx
    grid_end = x[n_grid - 1]
    s_lo = s_grid[0]
    s_hi = s_grid[s_grid.shape[0] - 1]
    cap = np.empty(n_grid, dtype=np.float64)
    for i in range(n_grid):
        q = s_start + x[i]
        if q < s_lo:
            q = s_lo
        elif q > s_hi:
            q = s_hi
        k = 0.0
        if s_grid.shape[0] >= 2:
            k = np.interp(q, s_grid, kappa)
        cap_world = np.sqrt(a_lat / k) if k > 0.0 else np.inf
        if remaining < grid_end and s_start + x[i] > total_route:
            cap_world = np.inf
        cap[i] = cap_world if cap_world < target else target
    v_ceiling = np.empty(n_grid, dtype=np.float64)
    suffix = np.inf
    for i in range(n_grid - 1, -1, -1):
        w = cap[i] * cap[i] + 2.0 * a_dec * x[i]
        if w < suffix:
            suffix = w
        v_ceiling[i] = np.sqrt(max(suffix - 2.0 * a_dec * x[i], 0.0))
    v_profile = np.empty(n_grid, dtype=np.float64)
    prev = v0
    v_profile[0] = prev
    for i in range(1, n_grid):
        ceiling = v_ceiling[i]
        if prev > ceiling:
            sq = prev * prev - 2.0 * a_dec * dx
            decel_speed = np.sqrt(sq) if sq > 0.0 else 0.0
            prev = decel_speed if decel_speed > ceiling else ceiling
        else:
            sq = prev * prev + 2.0 * a_acc * dx
            accel_speed = np.sqrt(sq)
            prev = accel_speed if accel_speed < ceiling else ceiling
        v_profile[i] = prev
    t_nodes = np.empty(n_grid, dtype=np.float64)
    t_nodes[0] = 0.0
    for i in range(n_grid - 1):
        speed_sum = v_profile[i] + v_profile[i + 1]
        dt_seg = 2.0 * dx / speed_sum if speed_sum > 1e-12 else 1e12
        t_nodes[i + 1] = t_nodes[i] + dt_seg
    straight_sq = np.empty(n_grid, dtype=np.float64)
    v0_sq = v0 * v0
    target_sq = target * target
    for i in range(n_grid):
        val = v0_sq + 2.0 * a_acc * x[i]
        straight_sq[i] = target_sq if target_sq < val else val
    for j in range(n_out):
        time = j * dt
        seg = _searchsorted_right_slice(t_nodes, 0, n_grid, time) - 1
        if seg < 0:
            seg = 0
        elif seg > n_grid - 2:
            seg = n_grid - 2
        local_t = time - t_nodes[seg]
        v_lo = v_profile[seg]
        v_hi = v_profile[seg + 1]
        accel_seg = (v_hi * v_hi - v_lo * v_lo) / (2.0 * dx)
        s_val = x[seg] + v_lo * local_t + 0.5 * accel_seg * local_t * local_t
        v_val = v_lo + accel_seg * local_t
        s_out[j] = s_val
        v_out[j] = v_val
        v_free = np.sqrt(np.interp(s_val, x, straight_sq))
        curve_out[j] = v_val < v_free - curve_tol


@njit(cache=True, parallel=False, fastmath=False)
def leader_directions_kernel(vel, heading, dirs_out, dir_ok_out):
    """Unit travel directions for leader screening (velocity else heading)."""
    n_rows = vel.shape[0]
    n_steps = vel.shape[1]
    for i in range(n_rows):
        for t in range(n_steps):
            vx = vel[i, t, 0]
            vy = vel[i, t, 1]
            h = heading[i, t]
            vel_finite = np.isfinite(vx) and np.isfinite(vy)
            heading_finite = np.isfinite(h)
            use_vel = False
            norm = 0.0
            if vel_finite:
                norm = np.sqrt(vx * vx + vy * vy)
                use_vel = norm >= 0.3
            if use_vel:
                dirs_out[i, t, 0] = vx / norm
                dirs_out[i, t, 1] = vy / norm
                dir_ok_out[i, t] = True
            elif heading_finite:
                dirs_out[i, t, 0] = np.cos(h)
                dirs_out[i, t, 1] = np.sin(h)
                dir_ok_out[i, t] = True
            else:
                dirs_out[i, t, 0] = 0.0
                dirs_out[i, t, 1] = 0.0
                dir_ok_out[i, t] = False


@njit(cache=True, parallel=False, fastmath=False)
def beside_pick_candidate(
    seps, cand_indices, lane_ids, base_ids, listed_ids, tie_tol
):
    """Pick the beside neighbour lane by separation, listing rank and lane id."""
    n = seps.shape[0]
    n_base = base_ids.shape[0]
    best_sep = np.inf
    for j in range(n):
        sep = seps[j]
        if sep < 0.0:
            continue
        lid = lane_ids[cand_indices[j]]
        in_base = False
        for k in range(n_base):
            if base_ids[k] == lid:
                in_base = True
                break
        if in_base:
            continue
        if sep < best_sep:
            best_sep = sep
    if not np.isfinite(best_sep):
        return -1
    limit = best_sep + tie_tol
    chosen_lid = -1
    chosen_sep = np.inf
    chosen_rank = 2
    n_listed = listed_ids.shape[0]
    for j in range(n):
        sep = seps[j]
        if sep < 0.0 or sep > limit:
            continue
        lid = lane_ids[cand_indices[j]]
        in_base = False
        for k in range(n_base):
            if base_ids[k] == lid:
                in_base = True
                break
        if in_base:
            continue
        rank = 1
        for k in range(n_listed):
            if listed_ids[k] == lid:
                rank = 0
                break
        if (
            sep < chosen_sep
            or (sep == chosen_sep and rank < chosen_rank)
            or (
                sep == chosen_sep
                and rank == chosen_rank
                and lid < chosen_lid
            )
        ):
            chosen_sep = sep
            chosen_rank = rank
            chosen_lid = lid
    return chosen_lid


@njit(cache=True, parallel=False, fastmath=False)
def continuous_spline_fit_kernel(
    y,
    active_mask,
    seg_a,
    seg_b,
    seg_stop,
    p_w,
    p_wy,
    p_wyy,
    p_wk,
    p_wkk,
    p_wky,
    z,
    pred,
):
    """Continuous-spline solve plus sampled prediction over all steps."""
    n_seg = seg_a.shape[0]
    sse = continuous_spline_solve(
        y, active_mask, seg_a, seg_b, seg_stop, p_w, p_wy, p_wyy, p_wk, p_wkk, p_wky, z
    )
    n = y.shape[0]
    seg_idx = 0
    for t in range(n):
        while seg_idx + 1 < n_seg and t > seg_b[seg_idx]:
            seg_idx += 1
        a = seg_a[seg_idx]
        b = seg_b[seg_idx]
        if b <= a:
            pred[t] = z[seg_idx]
        else:
            frac = (t - a) / float(b - a)
            pred[t] = z[seg_idx] * (1.0 - frac) + z[seg_idx + 1] * frac
    return sse


@njit(cache=True, parallel=False, fastmath=False)
def _sample_point_on_cum(points, cum, total, s):
    n = points.shape[0]
    if n < 2:
        if n > 0:
            return points[0, 0], points[0, 1]
        return np.nan, np.nan
    if total <= 1e-9:
        return points[0, 0], points[0, 1]
    if s < 0.0:
        s = 0.0
    elif s > total:
        s = total
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if cum[mid] <= s:
            lo = mid + 1
        else:
            hi = mid
    k = lo - 1
    if k < 0:
        k = 0
    if k > n - 2:
        k = n - 2
    sx = points[k + 1, 0] - points[k, 0]
    sy = points[k + 1, 1] - points[k, 1]
    seg_len = cum[k + 1] - cum[k]
    local = s - cum[k]
    scale = local / seg_len if seg_len > 1e-12 else 0.0
    return points[k, 0] + scale * sx, points[k, 1] + scale * sy


@njit(cache=True, parallel=False, fastmath=False)
def route_region_span_kernel(
    route_pts,
    ss,
    verts,
    offsets,
    signs,
    half_l,
    half_w,
    area_eps,
    out_span,
):
    """First and last sampled route positions whose body box overlaps a polygon."""
    n = route_pts.shape[0]
    cum = np.empty(n, dtype=np.float64)
    cum[0] = 0.0
    for k in range(n - 1):
        sx = route_pts[k + 1, 0] - route_pts[k, 0]
        sy = route_pts[k + 1, 1] - route_pts[k, 1]
        cum[k + 1] = cum[k] + np.sqrt(sx * sx + sy * sy)
    total = cum[n - 1]
    n_verts = verts.shape[0]
    if n_verts > 0:
        minx = verts[0, 0]
        maxx = verts[0, 0]
        miny = verts[0, 1]
        maxy = verts[0, 1]
        for i in range(1, n_verts):
            if verts[i, 0] < minx:
                minx = verts[i, 0]
            if verts[i, 0] > maxx:
                maxx = verts[i, 0]
            if verts[i, 1] < miny:
                miny = verts[i, 1]
            if verts[i, 1] > maxy:
                maxy = verts[i, 1]
    else:
        minx = maxx = miny = maxy = 0.0
    radius = np.hypot(0.5 * half_l * 2.0, 0.5 * half_w * 2.0) + 1e-6
    centers = np.empty((1, 2), dtype=np.float64)
    headings = np.empty(1, dtype=np.float64)
    out_area = np.empty(1, dtype=np.float64)
    first_s = np.nan
    last_s = np.nan
    for j in range(ss.shape[0]):
        s = ss[j]
        px, py = _sample_point_on_cum(route_pts, cum, total, s)
        p2x, p2y = _sample_point_on_cum(route_pts, cum, total, min(total, s + 0.15))
        p1x, p1y = _sample_point_on_cum(route_pts, cum, total, max(0.0, s - 0.15))
        dx = p2x - p1x
        dy = p2y - p1y
        norm = np.sqrt(dx * dx + dy * dy)
        if norm <= 1e-09:
            continue
        if (
            px < minx - radius
            or px > maxx + radius
            or py < miny - radius
            or py > maxy + radius
        ):
            continue
        centers[0, 0] = px
        centers[0, 1] = py
        headings[0] = np.arctan2(dy, dx)
        polygon_boxes_area(
            verts,
            offsets,
            signs,
            centers,
            headings,
            half_l,
            half_w,
            out_area,
        )
        if out_area[0] > area_eps:
            if not np.isfinite(first_s):
                first_s = s
            last_s = s
    out_span[0] = first_s
    out_span[1] = last_s


@njit(cache=True, parallel=False, fastmath=False)
def condition_mask_kernel(
    valid,
    inside,
    dist,
    fitted_speed,
    xy,
    vel,
    has_end,
    end,
    has_start_obs,
    start_obs,
    cx,
    cy,
    subject_near_m,
    max_eta,
    eta_min_speed,
    dt,
    is_subject,
    out,
):
    """Per-step region condition mask (inside, near, ETA or starting soon)."""
    n = valid.shape[0]
    for t in range(n):
        out[t] = False
        if not valid[t]:
            continue
        tf = float(t)
        not_after = True
        if has_end and tf > end + 1e-9:
            not_after = False
        result = inside[t]
        if (
            not_after
            and is_subject
            and dist[t] <= subject_near_m + 1e-9
        ):
            result = True
        if not_after:
            x = xy[t, 0]
            y = xy[t, 1]
            vx = vel[t, 0]
            vy = vel[t, 1]
            finite = (
                np.isfinite(x)
                and np.isfinite(y)
                and np.isfinite(vx)
                and np.isfinite(vy)
            )
            fitted = fitted_speed[t]
            speed = fitted if np.isfinite(fitted) else 0.0
            toward = (cx - x) * vx + (cy - y) * vy > 0.0
            if (
                finite
                and speed > eta_min_speed
                and toward
                and np.isfinite(dist[t])
                and dist[t] / (speed if speed > 0.0 else 1.0) <= max_eta + 1e-9
            ):
                result = True
        if (
            has_start_obs
            and not_after
            and start_obs >= tf - 1e-9
            and (start_obs - tf) * dt <= max_eta + 1e-9
        ):
            result = True
        out[t] = result


@njit(cache=True, parallel=False, fastmath=False)
def queue_blocked_ahead(
    valid,
    xy,
    heading,
    types,
    subject,
    step,
    stopx,
    stopy,
    fx,
    fy,
    d_subject,
    lateral_max,
    past_line,
    gap,
    heading_cos,
    vehicle_type,
):
    """Whether another vehicle blocks a subject from being queue head."""
    n = types.shape[0]
    leftx = -fy
    lefty = fx
    for i in range(n):
        if i == subject or int(types[i]) != vehicle_type:
            continue
        if not valid[i, step]:
            continue
        x = float(xy[i, step, 0])
        y = float(xy[i, step, 1])
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        relx = x - stopx
        rely = y - stopy
        lateral = abs(relx * leftx + rely * lefty)
        if lateral > lateral_max:
            continue
        h = float(heading[i, step])
        if not np.isfinite(h):
            continue
        cos = np.cos(h) * fx + np.sin(h) * fy
        if cos < heading_cos:
            continue
        d_other = -(relx * fx + rely * fy)
        if d_other >= -past_line and d_other < d_subject - gap:
            return True
    return False


@njit(cache=True, parallel=False, fastmath=False)
def mask_true_runs(mask, starts, ends):
    """Fill inclusive (start, end) runs of True values; returns the count."""
    n = mask.shape[0]
    count = 0
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        a = i
        i += 1
        while i < n and mask[i]:
            i += 1
        starts[count] = a
        ends[count] = i - 1
        count += 1
    return count


# ---------------------------------------------------------------------------
# Segment bounding-volume hierarchy for repeated batch locate queries


@njit(cache=True, parallel=False, fastmath=False)
def build_segment_bvh(points, bbox, leaf):
    """Build a heap-indexed segment AABB tree with spatial median splits.

    Children partition segments along the longer bbox axis, so spatially
    local segments stay in the same subtree even where a polyline loops.
    ``bbox`` has shape (4*n_seg + 4, 4): minx, miny, maxx, maxy; ``leaf``
    holds the original segment index for leaves.
    """
    n_seg = points.shape[0] - 1
    order = np.empty(n_seg, dtype=np.int64)
    for k in range(n_seg):
        order[k] = k
    st_node = np.empty(128, dtype=np.int64)
    st_lo = np.empty(128, dtype=np.int64)
    st_hi = np.empty(128, dtype=np.int64)
    st_node[0] = 0
    st_lo[0] = 0
    st_hi[0] = n_seg
    top = 1
    while top > 0:
        top -= 1
        node = st_node[top]
        lo = st_lo[top]
        hi = st_hi[top]
        seg0 = order[lo]
        x0 = points[seg0, 0]
        y0 = points[seg0, 1]
        x1 = x0
        y1 = y0
        if points[seg0 + 1, 0] < x0:
            x0 = points[seg0 + 1, 0]
        elif points[seg0 + 1, 0] > x1:
            x1 = points[seg0 + 1, 0]
        if points[seg0 + 1, 1] < y0:
            y0 = points[seg0 + 1, 1]
        elif points[seg0 + 1, 1] > y1:
            y1 = points[seg0 + 1, 1]
        cmin = points[seg0, 0] + points[seg0 + 1, 0]
        cmax = cmin
        for j in range(lo + 1, hi):
            k = order[j]
            ax = points[k, 0]
            ay = points[k, 1]
            bx = points[k + 1, 0]
            by = points[k + 1, 1]
            if ax < x0:
                x0 = ax
            if ax > x1:
                x1 = ax
            if bx < x0:
                x0 = bx
            if bx > x1:
                x1 = bx
            if ay < y0:
                y0 = ay
            if ay > y1:
                y1 = ay
            if by < y0:
                y0 = by
            if by > y1:
                y1 = by
            cx = ax + bx
            if cx < cmin:
                cmin = cx
            if cx > cmax:
                cmax = cx
        bbox[node, 0] = x0
        bbox[node, 1] = y0
        bbox[node, 2] = x1
        bbox[node, 3] = y1
        if hi - lo == 1:
            leaf[node] = seg0
            continue
        leaf[node] = -1
        axis = 0 if (x1 - x0) >= (y1 - y0) else 1
        # Insertion sort this node's segments by midpoint on the split axis.
        for j in range(lo + 1, hi):
            key = order[j]
            key_c = points[key, axis] + points[key + 1, axis]
            i = j - 1
            while i >= lo:
                other = order[i]
                oc = points[other, axis] + points[other + 1, axis]
                if oc <= key_c:
                    break
                order[i + 1] = other
                i -= 1
            order[i + 1] = key
        mid = lo + (hi - lo) // 2
        left = 2 * node + 1
        right = left + 1
        st_node[top] = left
        st_lo[top] = lo
        st_hi[top] = mid
        top += 1
        st_node[top] = right
        st_lo[top] = mid
        st_hi[top] = hi
        top += 1


@njit(cache=True, parallel=False, fastmath=False)
def _bbox_dist2(bbox, node, qx, qy):
    if qx < bbox[node, 0]:
        dx = bbox[node, 0] - qx
    elif qx > bbox[node, 2]:
        dx = qx - bbox[node, 2]
    else:
        dx = 0.0
    if qy < bbox[node, 1]:
        dy = bbox[node, 1] - qy
    elif qy > bbox[node, 3]:
        dy = qy - bbox[node, 3]
    else:
        dy = 0.0
    return dx * dx + dy * dy


@njit(cache=True, parallel=False, fastmath=False)
def _locate_best_bvh(points, seg, seg_len, bbox, leaf, qx, qy, stack, dstack):
    """Closest segment on the BVH, preserving the linear scan's tie order."""
    best_d2 = np.inf
    best_k = 0
    best_t = 0.0
    best_len = 0.0
    stack[0] = 0
    dstack[0] = _bbox_dist2(bbox, 0, qx, qy)
    top = 1
    while top > 0:
        top -= 1
        node = stack[top]
        nd = dstack[top]
        if nd > best_d2:
            continue
        k = leaf[node]
        if k >= 0:
            px = points[k, 0]
            py = points[k, 1]
            sx = seg[k, 0]
            sy = seg[k, 1]
            l2 = sx * sx + sy * sy
            t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = qx - (px + t * sx)
            dy = qy - (py + t * sy)
            d2 = dx * dx + dy * dy
            if d2 < best_d2 or (d2 == best_d2 and k < best_k):
                best_d2 = d2
                best_k = k
                best_t = t
                best_len = seg_len[k]
            continue
        left = 2 * node + 1
        right = left + 1
        dl = _bbox_dist2(bbox, left, qx, qy)
        dr = _bbox_dist2(bbox, right, qx, qy)
        # Push the farther child first so the nearer one is explored first.
        if dl <= dr:
            if dr <= best_d2:
                stack[top] = right
                dstack[top] = dr
                top += 1
            if dl <= best_d2:
                stack[top] = left
                dstack[top] = dl
                top += 1
        else:
            if dl <= best_d2:
                stack[top] = left
                dstack[top] = dl
                top += 1
            if dr <= best_d2:
                stack[top] = right
                dstack[top] = dr
                top += 1
    return best_k, best_t, best_len


@njit(cache=True, parallel=False, fastmath=False)
def polyline_locate_many_sd_bvh(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    bbox,
    leaf,
    queries,
    out_s,
    out_d,
):
    """Prepared batch locate using a segment AABB tree (exact tie order)."""
    m = queries.shape[0]
    stack = np.empty(128, dtype=np.int64)
    dstack = np.empty(128, dtype=np.float64)
    for j in range(m):
        qx = queries[j, 0]
        qy = queries[j, 1]
        best_k, best_t, best_len = _locate_best_bvh(
            points, seg, seg_len, bbox, leaf, qx, qy, stack, dstack
        )
        sd_s, sd_d, _px, _py, _tx, _ty = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        out_s[j] = sd_s
        out_d[j] = sd_d


@njit(cache=True, parallel=False, fastmath=False)
def extended_locate_prepared_many_bvh(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    bbox,
    leaf,
    queries,
    out_s,
    out_d,
    out_heading,
    out_valid,
):
    """Batch straight-end locate using a segment AABB tree."""
    m = queries.shape[0]
    stack = np.empty(128, dtype=np.int64)
    dstack = np.empty(128, dtype=np.float64)
    for i in range(m):
        qx = queries[i, 0]
        qy = queries[i, 1]
        best_k, best_t, best_len = _locate_best_bvh(
            points, seg, seg_len, bbox, leaf, qx, qy, stack, dstack
        )
        s, d, _px, _py, tx, ty = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        if np.isfinite(s) and np.isfinite(d):
            if not (np.isfinite(tx) and np.isfinite(ty)):
                out_s[i] = np.nan
                out_d[i] = np.nan
                out_heading[i] = np.nan
                out_valid[i] = False
            else:
                out_s[i] = s
                out_d[i] = d
                out_heading[i] = np.arctan2(ty, tx)
                out_valid[i] = True
            continue
        if not (np.isfinite(qx) and np.isfinite(qy)):
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        best_s = cum[best_k] + best_t * best_len
        if not np.isfinite(best_s):
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        si = best_s
        if si < 0.0:
            si = 0.0
        elif si > total:
            si = total
        tx2, ty2, tan_valid = polyline_tangent_prepared(
            seg, seg_len, cum, total, si
        )
        if not tan_valid:
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        heading = np.arctan2(ty2, tx2)
        px, py = polyline_sample_position_prepared(points, cum, total, si)
        dx = qx - px
        dy = qy - py
        along = dx * tx2 + dy * ty2
        lateral = tx2 * dy - ty2 * dx
        if si <= 1e-9 and along < 0.0:
            out_s[i] = along
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True
        elif si >= total - 1e-9 and along > 0.0:
            out_s[i] = total + along
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True
        else:
            out_s[i] = si
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True


@njit(cache=True, parallel=False, fastmath=False)
def lane_match_compact(
    dists,
    idxs,
    h_valid,
    sample_heading,
    sample_lane_idx,
    sample_bike,
    exclude_bike,
    use_gate,
    gate_rad,
    k_query,
    two_pi,
    pi,
    dense_lane_ids,
    pts_valid,
    obs_delta,
    seg_s0,
    seg_vec,
    seg_l2,
    seg_unit,
    seg_cum_start,
    seg_len,
    seg_heading,
    lane_seg_start,
    lane_seg_count,
    lane_own_turn,
    succ_indptr,
    succ_indices,
    pred_indptr,
    pred_indices,
    adj_indptr,
    adj_indices,
    log_same,
    log_succ,
    log_pred,
    log_adj,
    log_succ_adj,
    log_adj_succ,
    log_off_enter,
    log_off_stay,
    log_off_exit,
    log_disconnected,
    off_lane_loglike,
    floor,
    radius,
    sigma_d_turn,
    sigma_d_straight,
    sigma_h_turn,
    sigma_h_straight,
    turn_lane_angle,
    turn_sign_penalty,
    turn_sign_min_lane,
    turn_sign_min_obs,
    valid_times,
    n_steps,
    out_active,
    out_dense_mask,
    neighbor_counts,
    exact_all,
    out_lane_ids,
    out_s,
    out_d,
    out_herr,
):
    """Fused candidate compaction, emissions, transition and Viterbi decoding.

    Returns 1 on success, -2 when there are no candidate lanes, -3 when a
    shot used all ``k_query`` neighbours (caller repeats with ball query), and
    -4 when an active lane has no usable segments (caller uses the Python
    fallback for point/degenerate lanes).
    """
    dense_rows, u_count = lane_candidate_compact(
        dists,
        idxs,
        h_valid,
        sample_heading,
        sample_lane_idx,
        sample_bike,
        exclude_bike,
        use_gate,
        gate_rad,
        k_query,
        two_pi,
        pi,
        dense_lane_ids,
        out_active,
        out_dense_mask,
        neighbor_counts,
        exact_all,
    )
    if dense_rows != 0:
        return -3
    if u_count == 0:
        return -2
    for u in range(u_count):
        if lane_seg_count[out_active[u]] <= 0:
            return -4
    t_count = pts_valid.shape[0]
    emit_all = np.full((u_count + 1, t_count), -1e9, dtype=np.float64)
    s_all = np.full((u_count, t_count), np.nan, dtype=np.float64)
    d_all = np.full((u_count, t_count), np.nan, dtype=np.float64)
    herr_all = np.full((u_count, t_count), np.nan, dtype=np.float64)
    lane_match_emissions(
        pts_valid,
        h_valid,
        out_dense_mask[:, :u_count],
        out_active[:u_count],
        seg_s0,
        seg_vec,
        seg_l2,
        seg_unit,
        seg_cum_start,
        seg_len,
        seg_heading,
        lane_seg_start,
        lane_seg_count,
        lane_own_turn,
        obs_delta,
        radius,
        sigma_d_turn,
        sigma_d_straight,
        sigma_h_turn,
        sigma_h_straight,
        turn_lane_angle,
        turn_sign_penalty,
        turn_sign_min_lane,
        turn_sign_min_obs,
        pi,
        two_pi,
        emit_all[:u_count],
        s_all,
        d_all,
        herr_all,
    )
    trans = np.empty((u_count + 1, u_count + 1), dtype=np.float64)
    lane_transition_matrix(
        out_active[:u_count],
        succ_indptr,
        succ_indices,
        pred_indptr,
        pred_indices,
        adj_indptr,
        adj_indices,
        log_same,
        log_succ,
        log_pred,
        log_adj,
        log_succ_adj,
        log_adj_succ,
        log_off_enter,
        log_off_stay,
        log_off_exit,
        log_disconnected,
        trans,
    )
    for t in range(t_count):
        emit_all[u_count, t] = off_lane_loglike
    run_starts = np.empty(t_count, dtype=np.int64)
    run_ends = np.empty(t_count, dtype=np.int64)
    n_runs = 1
    run_starts[0] = 0
    for i in range(1, t_count):
        if valid_times[i] != valid_times[i - 1] + 1:
            run_ends[n_runs - 1] = i
            run_starts[n_runs] = i
            n_runs += 1
    run_ends[n_runs - 1] = t_count
    chosen = np.empty(t_count, dtype=np.int64)
    viterbi_runs(
        emit_all,
        trans,
        run_starts[:n_runs],
        run_ends[:n_runs],
        u_count,
        floor,
        chosen,
    )
    for i in range(t_count):
        st = chosen[i]
        if st >= 0:
            t = valid_times[i]
            out_lane_ids[t] = dense_lane_ids[out_active[st]]
            out_s[t] = s_all[st, i]
            out_d[t] = d_all[st, i]
            out_herr[t] = herr_all[st, i]
    return 1


@njit(cache=True, parallel=False, fastmath=False)
def prepare_polyline_core_full(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    assume_finite,
    need_bounds,
    need_headings,
):
    """Build prepared-polyline segment tables and scalar metadata in one pass."""
    n = points.shape[0]
    finite = True
    if not assume_finite:
        for i in range(n):
            if not (np.isfinite(points[i, 0]) and np.isfinite(points[i, 1])):
                finite = False
                break
    all_good = True
    has_good = False
    first_idx = 0
    last_idx = 0
    cum[0] = 0.0
    n_seg = n - 1
    for k in range(n_seg):
        sx = points[k + 1, 0] - points[k, 0]
        sy = points[k + 1, 1] - points[k, 1]
        seg[k, 0] = sx
        seg[k, 1] = sy
        length = np.sqrt(sx * sx + sy * sy)
        seg_len[k] = length
        cum[k + 1] = cum[k] + length
        if length > 1e-9:
            if not has_good:
                first_idx = k
                has_good = True
            last_idx = k
        else:
            all_good = False
    total = cum[n - 1]
    if all_good:
        for k in range(n_seg):
            next_good[k] = k
        first_idx = 0
        last_idx = n_seg - 1
    elif has_good:
        ng = last_idx
        for k in range(n_seg - 1, -1, -1):
            if seg_len[k] > 1e-9:
                ng = k
            next_good[k] = ng
    else:
        for k in range(n_seg):
            next_good[k] = 0
        first_idx = 0
        last_idx = 0
    locate_valid = finite and np.isfinite(total) and total > 1e-9 and has_good
    nan = np.nan
    minx = nan
    miny = nan
    maxx = nan
    maxy = nan
    if need_bounds and finite:
        x0 = points[0, 0]
        y0 = points[0, 1]
        x1 = x0
        y1 = y0
        for i in range(1, n):
            px = points[i, 0]
            py = points[i, 1]
            if px < x0:
                x0 = px
            if px > x1:
                x1 = px
            if py < y0:
                y0 = py
            if py > y1:
                y1 = py
        minx = x0
        miny = y0
        maxx = x1
        maxy = y1
    heading_start = nan
    heading_end = nan
    heading_start_rev = nan
    heading_end_rev = nan
    if need_headings and locate_valid and n_seg > 0:
        f0x = seg[first_idx, 0]
        f0y = seg[first_idx, 1]
        l0x = seg[last_idx, 0]
        l0y = seg[last_idx, 1]
        heading_start = np.arctan2(f0y, f0x)
        heading_end = np.arctan2(l0y, l0x)
        heading_start_rev = np.arctan2(-l0y, -l0x)
        heading_end_rev = np.arctan2(-f0y, -f0x)
    return (
        finite,
        total,
        first_idx,
        last_idx,
        all_good,
        locate_valid,
        minx,
        miny,
        maxx,
        maxy,
        heading_start,
        heading_end,
        heading_start_rev,
        heading_end_rev,
    )


@njit(cache=True, parallel=False, fastmath=False)
def route_points_clean(arr, out_idx, out_pts):
    """Count distinct consecutive points; fill kept indices/points into buffers.

    Returns 0 when every point is kept (caller can reuse its array), -1 when
    the input has non-finite values or fewer than two distinct points, else
    the number of kept points.
    """
    n = arr.shape[0]
    if n < 2:
        return -1
    for i in range(n):
        if not (np.isfinite(arr[i, 0]) and np.isfinite(arr[i, 1])):
            return -1
    count = 1
    out_idx[0] = 0
    out_pts[0, 0] = arr[0, 0]
    out_pts[0, 1] = arr[0, 1]
    for i in range(1, n):
        dx = arr[i, 0] - arr[i - 1, 0]
        dy = arr[i, 1] - arr[i - 1, 1]
        if np.sqrt(dx * dx + dy * dy) > 1e-9:
            out_idx[count] = i
            out_pts[count, 0] = arr[i, 0]
            out_pts[count, 1] = arr[i, 1]
            count += 1
    if count == n:
        return 0
    if count < 2:
        return -1
    return count


@njit(cache=True, parallel=False, fastmath=False)
def _beside_candidate_flat_one(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    seg_off,
    offsets,
    first_idx,
    last_idx,
    total,
    valid,
    lane_i,
    bx,
    by,
    btx,
    bty,
    side_sign,
    same_dir_rad,
    min_sep,
    max_sep,
):
    """Separation of one flat-index candidate lane at a base pose, or -1."""
    if not valid[lane_i]:
        return -1.0
    p0 = offsets[lane_i]
    s0 = seg_off[lane_i]
    n = offsets[lane_i + 1] - p0
    n_seg = seg_off[lane_i + 1] - s0
    total_i = total[lane_i]
    best_d2 = np.inf
    best_k = 0
    best_t = 0.0
    best_len = 0.0
    for k in range(n_seg):
        px = points[p0 + k, 0]
        py = points[p0 + k, 1]
        sx = points[p0 + k + 1, 0] - px
        sy = points[p0 + k + 1, 1] - py
        l2 = sx * sx + sy * sy
        seg_len_k = np.sqrt(l2)
        t = ((bx - px) * sx + (by - py) * sy) / max(l2, 1e-18)
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        dx = bx - (px + t * sx)
        dy = by - (py + t * sy)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_k = k
            best_t = t
            best_len = seg_len_k
    s_val = cum[p0 + best_k] + best_t * best_len
    s_clip = s_val
    if s_clip < 0.0:
        s_clip = 0.0
    elif s_clip > total_i:
        s_clip = total_i
    k = _searchsorted_right_slice(cum, p0, n, s_clip) - 1
    if k < 0:
        k = 0
    elif k > n_seg - 1:
        k = n_seg - 1
    sx = points[p0 + k + 1, 0] - points[p0 + k, 0]
    sy = points[p0 + k + 1, 1] - points[p0 + k, 1]
    cum_len = cum[p0 + k + 1] - cum[p0 + k]
    local = s_clip - cum[p0 + k]
    scale = local / cum_len if cum_len > 1e-12 else 0.0
    px = points[p0 + k, 0] + scale * sx
    py = points[p0 + k, 1] + scale * sy
    seg_ids = _searchsorted_right_slice(cum, p0, n, s_clip) - 1
    if seg_ids < 0:
        seg_ids = 0
    elif seg_ids > n_seg - 1:
        seg_ids = n_seg - 1
    chosen = next_good[s0 + seg_ids]
    tx = seg[s0 + chosen, 0] / seg_len[s0 + chosen]
    ty = seg[s0 + chosen, 1] / seg_len[s0 + chosen]
    fi = first_idx[lane_i]
    li = last_idx[lane_i]
    first_tx = seg[s0 + fi, 0] / seg_len[s0 + fi]
    first_ty = seg[s0 + fi, 1] / seg_len[s0 + fi]
    first_px = points[p0 + fi, 0]
    first_py = points[p0 + fi, 1]
    last_tx = seg[s0 + li, 0] / seg_len[s0 + li]
    last_ty = seg[s0 + li, 1] / seg_len[s0 + li]
    last_px = points[p0 + li + 1, 0]
    last_py = points[p0 + li + 1, 1]
    ahead_start = (bx - first_px) * first_tx + (by - first_py) * first_ty
    ahead_end = (bx - last_px) * last_tx + (by - last_py) * last_ty
    s_c = s_val
    d_c = tx * (by - py) - ty * (bx - px)
    if not (np.isfinite(s_c) and np.isfinite(d_c)):
        return -1.0
    if s_c <= 1e-9 and ahead_start < -1e-7:
        return -1.0
    if s_c >= total_i - 1e-9 and ahead_end > 1e-7:
        return -1.0
    sc = s_c
    if sc < 0.0:
        sc = 0.0
    elif sc > total_i:
        sc = total_i
    m = n_seg
    if m < 1 or total_i <= 1e-9:
        return -1.0
    tk = _searchsorted_right_slice(cum, p0, n, sc) - 1
    if tk < 0:
        tk = 0
    elif tk > m - 1:
        tk = m - 1
    while tk < m - 1 and seg_len[s0 + tk] <= 1e-9:
        tk += 1
    tsx = seg[s0 + tk, 0]
    tsy = seg[s0 + tk, 1]
    norm = np.sqrt(tsx * tsx + tsy * tsy)
    if not np.isfinite(norm) or norm <= 1e-9:
        return -1.0
    tcx = tsx / norm
    tcy = tsy / norm
    dot = btx * tcx + bty * tcy
    if dot <= 0.0:
        return -1.0
    cos_angle = dot
    if cos_angle < -1.0:
        cos_angle = -1.0
    elif cos_angle > 1.0:
        cos_angle = 1.0
    if np.arccos(cos_angle) > same_dir_rad:
        return -1.0
    lateral = (px - bx) * (-bty) + (py - by) * btx
    if side_sign * lateral <= 0.0:
        return -1.0
    separation = abs(lateral)
    if separation < min_sep or separation > max_sep:
        return -1.0
    return separation


@njit(cache=True, parallel=False, fastmath=False)
def beside_find_at_point(
    base_s_pts,
    base_s_seg,
    base_s_len,
    base_s_cum,
    s_base,
    minx,
    maxx,
    miny,
    maxy,
    points,
    offsets,
    seg,
    seg_len,
    cum,
    next_good,
    seg_off,
    first_idx,
    last_idx,
    total,
    valid,
    lane_ids,
    base_ids,
    listed_ids,
    side_sign,
    same_dir_rad,
    min_sep,
    max_sep,
    tie_tol,
    pad,
    cand_buf,
    sep_buf,
):
    """Pick the beside lane for one base pose in a single compiled call."""
    bx, by, btx, bty, bvalid = polyline_sample_prepared(
        base_s_pts, base_s_seg, base_s_len, base_s_cum, s_base
    )
    if not bvalid or not (
        np.isfinite(bx) and np.isfinite(by) and np.isfinite(btx) and np.isfinite(bty)
    ):
        return -1
    n_lanes = minx.shape[0]
    n_base = base_ids.shape[0]
    count = 0
    best_sep = np.inf
    for lane_i in range(n_lanes):
        if (
            bx < minx[lane_i] - pad
            or bx > maxx[lane_i] + pad
            or by < miny[lane_i] - pad
            or by > maxy[lane_i] + pad
        ):
            continue
        sep = _beside_candidate_flat_one(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            seg_off,
            offsets,
            first_idx,
            last_idx,
            total,
            valid,
            lane_i,
            bx,
            by,
            btx,
            bty,
            side_sign,
            same_dir_rad,
            min_sep,
            max_sep,
        )
        if sep < 0.0:
            continue
        lid = lane_ids[lane_i]
        in_base = False
        for k in range(n_base):
            if base_ids[k] == lid:
                in_base = True
                break
        if in_base:
            continue
        cand_buf[count] = lid
        sep_buf[count] = sep
        count += 1
        if sep < best_sep:
            best_sep = sep
    if not np.isfinite(best_sep):
        return -1
    limit = best_sep + tie_tol
    chosen_lid = -1
    chosen_sep = np.inf
    chosen_rank = 2
    n_listed = listed_ids.shape[0]
    for j in range(count):
        sep = sep_buf[j]
        if sep > limit:
            continue
        lid = cand_buf[j]
        rank = 1
        for k in range(n_listed):
            if listed_ids[k] == lid:
                rank = 0
                break
        if (
            sep < chosen_sep
            or (sep == chosen_sep and rank < chosen_rank)
            or (sep == chosen_sep and rank == chosen_rank and lid < chosen_lid)
        ):
            chosen_sep = sep
            chosen_rank = rank
            chosen_lid = lid
    return chosen_lid


@njit(cache=True, parallel=False, fastmath=False)
def heading_stretch_degrees(heading, steps, pi, two_pi):
    """Maximum range of unwrapped heading inside each contiguous step run."""
    n = steps.shape[0]
    if n < 2:
        return 0.0
    rad_to_deg = 180.0 / pi
    max_stretch = 0.0
    start = 0
    for i in range(1, n + 1):
        if i < n and steps[i] == steps[i - 1] + 1:
            continue
        if i - start >= 2:
            prev = heading[steps[start]]
            mn = prev
            mx = prev
            acc = 0.0
            for j in range(start + 1, i):
                cur = heading[steps[j]]
                d = cur - prev
                ddmod = (d + pi) % two_pi - pi
                if ddmod == -pi and d > 0.0:
                    ddmod = pi
                acc += ddmod - d
                val = cur + acc
                if val < mn:
                    mn = val
                if val > mx:
                    mx = val
                prev = cur
            stretch = (mx - mn) * rad_to_deg
            if stretch > max_stretch:
                max_stretch = stretch
        start = i
    return max_stretch


@njit(cache=True, parallel=False, fastmath=False)
def lane_grid_query(
    samples,
    offsets,
    cell_indices,
    minx,
    miny,
    cell,
    nx,
    ny,
    queries,
    radius,
    max_k,
    out_dists,
    out_idxs,
    out_counts,
):
    """Sample neighbours within ``radius`` using a uniform cell grid.

    Writes only the actual ``count`` entries per row into the first
    ``out_counts[t]`` columns. Returns 1 if some query has more than ``max_k``
    neighbours (caller falls back to the exact KD-tree query), else 0.
    """
    r2 = radius * radius
    m = queries.shape[0]
    for t in range(m):
        qx = queries[t, 0]
        qy = queries[t, 1]
        if not (np.isfinite(qx) and np.isfinite(qy)):
            out_counts[t] = 0
            continue
        cx0 = int(np.floor((qx - radius - minx) / cell))
        cx1 = int(np.floor((qx + radius - minx) / cell))
        cy0 = int(np.floor((qy - radius - miny) / cell))
        cy1 = int(np.floor((qy + radius - miny) / cell))
        if cx1 < 0 or cx0 > nx - 1 or cy1 < 0 or cy0 > ny - 1:
            out_counts[t] = 0
            continue
        if cx0 < 0:
            cx0 = 0
        if cy0 < 0:
            cy0 = 0
        if cx1 > nx - 1:
            cx1 = nx - 1
        if cy1 > ny - 1:
            cy1 = ny - 1
        count = 0
        for cy in range(cy0, cy1 + 1):
            base = nx * cy
            for cx in range(cx0, cx1 + 1):
                ci = base + cx
                for p in range(offsets[ci], offsets[ci + 1]):
                    idx = cell_indices[p]
                    dx = qx - samples[idx, 0]
                    dy = qy - samples[idx, 1]
                    d2 = dx * dx + dy * dy
                    if d2 <= r2:
                        if count >= max_k:
                            return 1
                        out_dists[t, count] = np.sqrt(d2)
                        out_idxs[t, count] = idx
                        count += 1
        out_counts[t] = count
    return 0


@njit(cache=True, parallel=False, fastmath=False)
def heading_change_rad(heading, valid, lo, hi, pi, two_pi):
    """(net, excursion) unwrapped heading change over finite valid steps."""
    count = 0
    first = 0.0
    prev = 0.0
    last = 0.0
    acc = 0.0
    excursion = 0.0
    for t in range(lo, hi + 1):
        if not valid[t]:
            continue
        cur = heading[t]
        if not np.isfinite(cur):
            continue
        if count == 0:
            first = cur
            prev = cur
            last = cur
            count = 1
            continue
        d = cur - prev
        ddmod = (d + pi) % two_pi - pi
        if ddmod == -pi and d > 0.0:
            ddmod = pi
        acc += ddmod - d
        val = cur + acc
        dev = abs(val - first)
        if dev > excursion:
            excursion = dev
        last = val
        prev = cur
        count += 1
    if count < 2:
        return 0.0
    net = abs(last - first)
    return net if net > excursion else excursion


@njit(cache=True, parallel=False, fastmath=False)
def junction_crossing_times(
    mask,
    xy,
    heading,
    half,
    stop_line,
    has_stop,
    approach_heading,
    conn_end,
    has_conn,
    exit_heading,
):
    """(t_enter, t_exit) with -1 for None, matching _first_crossing semantics."""
    n = mask.shape[0]
    t_enter = -1
    if has_stop:
        fwx = np.cos(approach_heading)
        fwy = np.sin(approach_heading)
        state = 0  # 0=no values, 1=previous values all <0, 2=rejected first>=0
        for t in range(n):
            if not mask[t]:
                continue
            h = heading[t]
            if not np.isfinite(h):
                continue
            ch = np.cos(h)
            sh = np.sin(h)
            fx = xy[t, 0] + half * ch
            fy = xy[t, 1] + half * sh
            val = (fx - stop_line[0]) * fwx + (fy - stop_line[1]) * fwy
            if state == 0:
                if val >= 0.0:
                    state = 2
                    break
                state = 1
            elif val >= 0.0:
                t_enter = t
                break
    t_exit = -1
    if has_conn:
        fwx = np.cos(exit_heading)
        fwy = np.sin(exit_heading)
        state = 0
        for t in range(n):
            if not mask[t]:
                continue
            h = heading[t]
            if not np.isfinite(h):
                continue
            ch = np.cos(h)
            sh = np.sin(h)
            rx = xy[t, 0] - half * ch
            ry = xy[t, 1] - half * sh
            val = (rx - conn_end[0]) * fwx + (ry - conn_end[1]) * fwy
            if state == 0:
                if val >= 0.0:
                    state = 2
                    break
                state = 1
            elif val >= 0.0:
                t_exit = t
                break
    return t_enter, t_exit


@njit(cache=True, parallel=False, fastmath=False)
def observed_run_points(mask, xy):
    """Longest true run of ``mask`` and its deduped points."""
    n = mask.shape[0]
    best_a = -1
    best_b = -1
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        a = i
        i += 1
        while i < n and mask[i]:
            i += 1
        b = i - 1
        if best_a < 0 or (b - a) > (best_b - best_a) or (
            (b - a) == (best_b - best_a) and b > best_b
        ):
            best_a = a
            best_b = b
    if best_a < 0:
        return best_a, best_b, np.zeros((0, 2), dtype=np.float64)
    count = 1
    for k in range(best_a + 1, best_b + 1):
        dx = xy[k, 0] - xy[k - 1, 0]
        dy = xy[k, 1] - xy[k - 1, 1]
        if np.sqrt(dx * dx + dy * dy) > 1e-9:
            count += 1
    out = np.empty((count, 2), dtype=np.float64)
    out[0, 0] = xy[best_a, 0]
    out[0, 1] = xy[best_a, 1]
    pos = 1
    for k in range(best_a + 1, best_b + 1):
        dx = xy[k, 0] - xy[k - 1, 0]
        dy = xy[k, 1] - xy[k - 1, 1]
        if np.sqrt(dx * dx + dy * dy) > 1e-9:
            out[pos, 0] = xy[k, 0]
            out[pos, 1] = xy[k, 1]
            pos += 1
    return best_a, best_b, out



@njit(cache=True, parallel=False, fastmath=False)
def follow_slice_indices(points, cum, jx, jy, direction, max_dist, out_pts):
    """Ordered slice of ``points`` leaving a junction in ``direction``.

    Matches ``_follow_slice``: projects the junction onto the polyline and
    keeps vertices beyond it in travel order, beginning at the junction.
    """
    n = points.shape[0]
    if n < 2:
        return 0, 0.0
    best_d = np.inf
    best_s = 0.0
    c = 0.0
    for k in range(n - 1):
        px = points[k, 0]
        py = points[k, 1]
        sx = points[k + 1, 0] - px
        sy = points[k + 1, 1] - py
        l2 = sx * sx + sy * sy
        seg_len = np.sqrt(l2)
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = ((jx - px) * sx + (jy - py) * sy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        proj_x = px + t * sx
        proj_y = py + t * sy
        dx = jx - proj_x
        dy = jy - proj_y
        d = np.sqrt(dx * dx + dy * dy)
        if d < best_d:
            best_d = d
            best_s = c + t * seg_len
        c += seg_len
    if not np.isfinite(best_d) or best_d > max_dist:
        return 0, 0.0
    out_pts[0, 0] = jx
    out_pts[0, 1] = jy
    count = 1
    total_len = 0.0
    prev_x = jx
    prev_y = jy
    if direction > 0:
        thresh = best_s + 1e-6
        for k in range(n):
            if cum[k] > thresh:
                px = points[k, 0]
                py = points[k, 1]
                out_pts[count, 0] = px
                out_pts[count, 1] = py
                dx = px - prev_x
                dy = py - prev_y
                total_len += np.sqrt(dx * dx + dy * dy)
                prev_x = px
                prev_y = py
                count += 1
    else:
        thresh = best_s - 1e-6
        for k in range(n - 1, -1, -1):
            if cum[k] < thresh:
                px = points[k, 0]
                py = points[k, 1]
                out_pts[count, 0] = px
                out_pts[count, 1] = py
                dx = px - prev_x
                dy = py - prev_y
                total_len += np.sqrt(dx * dx + dy * dy)
                prev_x = px
                prev_y = py
                count += 1
    return count, total_len


@njit(cache=True, parallel=False, fastmath=False)
def extend_along_kernel(
    obs,
    heading,
    lane,
    length_m,
    step_m,
    keep_every,
    approach_m,
    response_m,
    kappa_max,
    chord_m,
    max_lateral,
    max_heading_rad,
):
    """Route continuation onto a lane; returns (kind, array).

    ``kind`` 1 = successful lane following, 0 = caller should use straight_on
    (off-lane/large-angle). Matching Python ``extend_along`` preprocessing.
    """
    n_obs = obs.shape[0]
    n_lane = lane.shape[0]
    clean_n = 0
    clean = np.empty((n_lane, 2), dtype=np.float64)
    for k in range(n_lane):
        px = lane[k, 0]
        py = lane[k, 1]
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        if clean_n == 0:
            clean[0, 0] = px
            clean[0, 1] = py
            clean_n = 1
            continue
        lx = clean[clean_n - 1, 0]
        ly = clean[clean_n - 1, 1]
        dx = px - lx
        dy = py - ly
        if np.sqrt(dx * dx + dy * dy) > 1e-6:
            clean[clean_n, 0] = px
            clean[clean_n, 1] = py
            clean_n += 1
    if clean_n < 2:
        return 0, np.empty((0, 2), dtype=np.float64)
    lanes = clean[:clean_n]
    cum = np.empty(clean_n, dtype=np.float64)
    cum[0] = 0.0
    for k in range(clean_n - 1):
        dx = lanes[k + 1, 0] - lanes[k, 0]
        dy = lanes[k + 1, 1] - lanes[k, 1]
        cum[k + 1] = cum[k] + np.sqrt(dx * dx + dy * dy)
    s, distance = polyline_project(lanes, obs[n_obs - 1])
    angle = heading - lane_heading_at(lanes, cum, s, chord_m)
    if distance > max_lateral or np.cos(angle) < np.cos(max_heading_rad):
        return 0, np.empty((0, 2), dtype=np.float64)
    n = max(1, int(np.ceil(length_m / (step_m * keep_every)))) * keep_every
    driven = steer_along(
        lanes,
        cum,
        s,
        obs[n_obs - 1, 0],
        obs[n_obs - 1, 1],
        float(heading),
        n,
        length_m / n,
        approach_m,
        response_m,
        kappa_max,
        chord_m,
    )
    tail_n = (n + keep_every - 1) // keep_every
    out = np.empty((n_obs + tail_n, 2), dtype=np.float64)
    for k in range(n_obs):
        out[k, 0] = obs[k, 0]
        out[k, 1] = obs[k, 1]
    pos = n_obs
    idx = keep_every - 1
    while idx < n:
        out[pos, 0] = driven[idx, 0]
        out[pos, 1] = driven[idx, 1]
        pos += 1
        idx += keep_every
    return 1, out[:pos]



@njit(cache=True, parallel=False, fastmath=False)
def points_within_radius_mask(
    points,
    samples,
    offsets,
    cell_indices,
    minx,
    miny,
    cell,
    nx,
    ny,
    radius,
    out_mask,
):
    """Whether each point is within ``radius`` of any sample (grid query)."""
    r2 = radius * radius
    m = points.shape[0]
    for t in range(m):
        qx = points[t, 0]
        qy = points[t, 1]
        out_mask[t] = False
        if not (np.isfinite(qx) and np.isfinite(qy)):
            continue
        cx0 = int(np.floor((qx - radius - minx) / cell))
        cx1 = int(np.floor((qx + radius - minx) / cell))
        cy0 = int(np.floor((qy - radius - miny) / cell))
        cy1 = int(np.floor((qy + radius - miny) / cell))
        if cx1 < 0 or cx0 > nx - 1 or cy1 < 0 or cy0 > ny - 1:
            continue
        if cx0 < 0:
            cx0 = 0
        if cy0 < 0:
            cy0 = 0
        if cx1 > nx - 1:
            cx1 = nx - 1
        if cy1 > ny - 1:
            cy1 = ny - 1
        hit = False
        for cy in range(cy0, cy1 + 1):
            if hit:
                break
            base = nx * cy
            for cx in range(cx0, cx1 + 1):
                if hit:
                    break
                ci = base + cx
                for p in range(offsets[ci], offsets[ci + 1]):
                    idx = cell_indices[p]
                    dx = qx - samples[idx, 0]
                    dy = qy - samples[idx, 1]
                    if dx * dx + dy * dy <= r2:
                        hit = True
                        break
        out_mask[t] = hit


@njit(cache=True, parallel=False, fastmath=False)
def relative_heading_prepared_bvh(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    bbox,
    leaf,
    xy,
    heading,
    finite,
    max_lateral,
    window,
    out,
):
    """BVH-accelerated :func:`relative_heading_prepared`."""
    n = heading.shape[0]
    nan = np.nan
    for j in range(n):
        out[j] = nan
    two_pi = 2.0 * np.pi
    pi = np.pi
    if points.shape[0] < 2 or seg.shape[0] < 1:
        return
    stack = np.empty(128, dtype=np.int64)
    dstack = np.empty(128, dtype=np.float64)
    for t in range(n):
        if not finite[t]:
            continue
        qx = xy[t, 0]
        qy = xy[t, 1]
        best_k, best_t, best_len = _locate_best_bvh(
            points, seg, seg_len, bbox, leaf, qx, qy, stack, dstack
        )
        s, d, _px, _py, tx_l, ty_l = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        if not (np.isfinite(s) and np.isfinite(d)):
            continue
        if abs(d) > max_lateral + 1e-9:
            continue
        path_h = np.arctan2(ty_l, tx_l)
        if not np.isfinite(path_h):
            continue
        rel = heading[t] - path_h
        out[t] = pi - ((pi - rel) % two_pi)
    if window > 1:
        half = window // 2
        i = 0
        while i < n:
            if not np.isfinite(out[i]):
                i += 1
                continue
            j = i
            while j < n and np.isfinite(out[j]):
                j += 1
            m = j - i
            if m >= 2:
                seg_vals = np.empty(m, dtype=np.float64)
                seg_vals[0] = out[i]
                correction = 0.0
                for k in range(1, m):
                    raw = out[i + k]
                    d = raw - out[i + k - 1]
                    ddmod = ((d + pi) % two_pi) - pi
                    if ddmod == -pi and d > 0.0:
                        ddmod = pi
                    ph = ddmod - d
                    if abs(d) < pi:
                        ph = 0.0
                    correction += ph
                    seg_vals[k] = raw + correction
                csum = np.empty(m + 1, dtype=np.float64)
                csum[0] = 0.0
                for k in range(m):
                    csum[k + 1] = csum[k] + seg_vals[k]
                for pos in range(m):
                    lo = pos - half
                    if lo < 0:
                        lo = 0
                    hi = pos + half + 1
                    if hi > m:
                        hi = m
                    out[i + pos] = (csum[hi] - csum[lo]) / (hi - lo)
            i = j
    for t in range(n):
        v = out[t]
        if np.isfinite(v):
            out[t] = pi - ((pi - v) % two_pi)


@njit(cache=True, parallel=False, fastmath=False)
def _block_boxes(points, block_size, bminx, bmaxx, bminy, bmaxy):
    """Fill per-block segment extents for consecutive segment blocks."""
    n_seg = points.shape[0] - 1
    n_blocks = bminx.shape[0]
    for b in range(n_blocks):
        bminx[b] = np.inf
        bmaxx[b] = -np.inf
        bminy[b] = np.inf
        bmaxy[b] = -np.inf
    for k in range(n_seg):
        b = k // block_size
        ax = points[k, 0]
        ay = points[k, 1]
        bx = points[k + 1, 0]
        by = points[k + 1, 1]
        if ax < bx:
            mnx = ax
            mxx = bx
        else:
            mnx = bx
            mxx = ax
        if ay < by:
            mny = ay
            mxy = by
        else:
            mny = by
            mxy = ay
        if mnx < bminx[b]:
            bminx[b] = mnx
        if mxx > bmaxx[b]:
            bmaxx[b] = mxx
        if mny < bminy[b]:
            bminy[b] = mny
        if mxy > bmaxy[b]:
            bmaxy[b] = mxy


@njit(cache=True, parallel=False, fastmath=False)
def _locate_best_blocks(
    points,
    seg,
    seg_len,
    bminx,
    bmaxx,
    bminy,
    bmaxy,
    block_size,
    seed,
    qx,
    qy,
):
    """Closest segment using a previous block seed and AABB lower bounds.

    Any segment outside a block whose AABB is farther than the best distance
    so far cannot improve it; scanning that block first and then checking the
    remaining AABBs visits each relevant segment while keeping the smallest
    segment index on ties.
    """
    n_seg = points.shape[0] - 1
    n_blocks = bminx.shape[0]
    best_d2 = np.inf
    best_k = 0
    best_t = 0.0
    best_len = 0.0
    lo = seed * block_size
    hi = lo + block_size
    if hi > n_seg:
        hi = n_seg
    for k in range(lo, hi):
        px = points[k, 0]
        py = points[k, 1]
        sx = seg[k, 0]
        sy = seg[k, 1]
        l2 = sx * sx + sy * sy
        t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        dx = qx - (px + t * sx)
        dy = qy - (py + t * sy)
        d2 = dx * dx + dy * dy
        if d2 < best_d2 or (d2 == best_d2 and k < best_k):
            best_d2 = d2
            best_k = k
            best_t = t
            best_len = seg_len[k]
    for b in range(n_blocks):
        if b == seed:
            continue
        if qx < bminx[b]:
            dx = bminx[b] - qx
        elif qx > bmaxx[b]:
            dx = qx - bmaxx[b]
        else:
            dx = 0.0
        if qy < bminy[b]:
            dy = bminy[b] - qy
        elif qy > bmaxy[b]:
            dy = qy - bmaxy[b]
        else:
            dy = 0.0
        if dx * dx + dy * dy > best_d2:
            continue
        lo = b * block_size
        hi = lo + block_size
        if hi > n_seg:
            hi = n_seg
        for k in range(lo, hi):
            px = points[k, 0]
            py = points[k, 1]
            sx = seg[k, 0]
            sy = seg[k, 1]
            l2 = sx * sx + sy * sy
            t = ((qx - px) * sx + (qy - py) * sy) / max(l2, 1e-18)
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = qx - (px + t * sx)
            dy = qy - (py + t * sy)
            d2 = dx * dx + dy * dy
            if d2 < best_d2 or (d2 == best_d2 and k < best_k):
                best_d2 = d2
                best_k = k
                best_t = t
                best_len = seg_len[k]
    return best_k, best_t, best_len, best_k // block_size

@njit(cache=True, parallel=False, fastmath=False)
def polyline_locate_many_sd_blocks(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    queries,
    out_s,
    out_d,
):
    """Prepared batch locate using consecutive segment blocks."""
    n_seg = points.shape[0] - 1
    block_size = 8
    n_blocks = (n_seg + block_size - 1) // block_size
    bminx = np.empty(n_blocks, dtype=np.float64)
    bmaxx = np.empty(n_blocks, dtype=np.float64)
    bminy = np.empty(n_blocks, dtype=np.float64)
    bmaxy = np.empty(n_blocks, dtype=np.float64)
    _block_boxes(points, block_size, bminx, bmaxx, bminy, bmaxy)
    m = queries.shape[0]
    seed = 0
    for j in range(m):
        qx = queries[j, 0]
        qy = queries[j, 1]
        best_k, best_t, best_len, seed = _locate_best_blocks(
            points,
            seg,
            seg_len,
            bminx,
            bmaxx,
            bminy,
            bmaxy,
            block_size,
            seed,
            qx,
            qy,
        )
        sd_s, sd_d, _px, _py, _tx, _ty = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        out_s[j] = sd_s
        out_d[j] = sd_d


@njit(cache=True, parallel=False, fastmath=False)
def extended_locate_prepared_many_blocks(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    queries,
    out_s,
    out_d,
    out_heading,
    out_valid,
):
    """Batch straight-end locate using consecutive segment blocks."""
    n_seg = points.shape[0] - 1
    block_size = 8
    n_blocks = (n_seg + block_size - 1) // block_size
    bminx = np.empty(n_blocks, dtype=np.float64)
    bmaxx = np.empty(n_blocks, dtype=np.float64)
    bminy = np.empty(n_blocks, dtype=np.float64)
    bmaxy = np.empty(n_blocks, dtype=np.float64)
    _block_boxes(points, block_size, bminx, bmaxx, bminy, bmaxy)
    m = queries.shape[0]
    seed = 0
    for i in range(m):
        qx = queries[i, 0]
        qy = queries[i, 1]
        best_k, best_t, best_len, seed = _locate_best_blocks(
            points,
            seg,
            seg_len,
            bminx,
            bmaxx,
            bminy,
            bmaxy,
            block_size,
            seed,
            qx,
            qy,
        )
        s, d, _px, _py, tx, ty = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        if np.isfinite(s) and np.isfinite(d):
            if not (np.isfinite(tx) and np.isfinite(ty)):
                out_s[i] = np.nan
                out_d[i] = np.nan
                out_heading[i] = np.nan
                out_valid[i] = False
            else:
                out_s[i] = s
                out_d[i] = d
                out_heading[i] = np.arctan2(ty, tx)
                out_valid[i] = True
            continue
        if not (np.isfinite(qx) and np.isfinite(qy)):
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        best_s = cum[best_k] + best_t * best_len
        if not np.isfinite(best_s):
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        si = best_s
        if si < 0.0:
            si = 0.0
        elif si > total:
            si = total
        tx2, ty2, tan_valid = polyline_tangent_prepared(
            seg, seg_len, cum, total, si
        )
        if not tan_valid:
            out_s[i] = np.nan
            out_d[i] = np.nan
            out_heading[i] = np.nan
            out_valid[i] = False
            continue
        heading = np.arctan2(ty2, tx2)
        px, py = polyline_sample_position_prepared(points, cum, total, si)
        dx = qx - px
        dy = qy - py
        along = dx * tx2 + dy * ty2
        lateral = tx2 * dy - ty2 * dx
        if si <= 1e-9 and along < 0.0:
            out_s[i] = along
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True
        elif si >= total - 1e-9 and along > 0.0:
            out_s[i] = total + along
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True
        else:
            out_s[i] = si
            out_d[i] = lateral
            out_heading[i] = heading
            out_valid[i] = True


@njit(cache=True, parallel=False, fastmath=False)
def relative_heading_prepared_blocks(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    xy,
    heading,
    finite,
    max_lateral,
    window,
    out,
):
    """Block-accelerated :func:`relative_heading_prepared`."""
    n = heading.shape[0]
    nan = np.nan
    for j in range(n):
        out[j] = nan
    two_pi = 2.0 * np.pi
    pi = np.pi
    if points.shape[0] < 2 or seg.shape[0] < 1:
        return
    n_seg = points.shape[0] - 1
    block_size = 8
    n_blocks = (n_seg + block_size - 1) // block_size
    bminx = np.empty(n_blocks, dtype=np.float64)
    bmaxx = np.empty(n_blocks, dtype=np.float64)
    bminy = np.empty(n_blocks, dtype=np.float64)
    bmaxy = np.empty(n_blocks, dtype=np.float64)
    _block_boxes(points, block_size, bminx, bmaxx, bminy, bmaxy)
    seed = 0
    for t in range(n):
        if not finite[t]:
            continue
        qx = xy[t, 0]
        qy = xy[t, 1]
        best_k, best_t, best_len, seed = _locate_best_blocks(
            points,
            seg,
            seg_len,
            bminx,
            bmaxx,
            bminy,
            bmaxy,
            block_size,
            seed,
            qx,
            qy,
        )
        s, d, _px, _py, tx_l, ty_l = _locate_finish(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            best_k,
            best_t,
            best_len,
            qx,
            qy,
        )
        if not (np.isfinite(s) and np.isfinite(d)):
            continue
        if abs(d) > max_lateral + 1e-9:
            continue
        path_h = np.arctan2(ty_l, tx_l)
        if not np.isfinite(path_h):
            continue
        rel = heading[t] - path_h
        out[t] = pi - ((pi - rel) % two_pi)
    if window > 1:
        half = window // 2
        i = 0
        while i < n:
            if not np.isfinite(out[i]):
                i += 1
                continue
            j = i
            while j < n and np.isfinite(out[j]):
                j += 1
            m = j - i
            if m >= 2:
                seg_vals = np.empty(m, dtype=np.float64)
                seg_vals[0] = out[i]
                correction = 0.0
                for k in range(1, m):
                    raw = out[i + k]
                    d = raw - out[i + k - 1]
                    ddmod = ((d + pi) % two_pi) - pi
                    if ddmod == -pi and d > 0.0:
                        ddmod = pi
                    ph = ddmod - d
                    if abs(d) < pi:
                        ph = 0.0
                    correction += ph
                    seg_vals[k] = raw + correction
                csum = np.empty(m + 1, dtype=np.float64)
                csum[0] = 0.0
                for k in range(m):
                    csum[k + 1] = csum[k] + seg_vals[k]
                for pos in range(m):
                    lo = pos - half
                    if lo < 0:
                        lo = 0
                    hi = pos + half + 1
                    if hi > m:
                        hi = m
                    out[i + pos] = (csum[hi] - csum[lo]) / (hi - lo)
            i = j
    for t in range(n):
        v = out[t]
        if np.isfinite(v):
            out[t] = pi - ((pi - v) % two_pi)


@njit(cache=True, parallel=True, fastmath=False)
def extended_locate_prepared_many_blocks_parallel(
    points,
    seg,
    seg_len,
    cum,
    next_good,
    first_idx,
    last_idx,
    total,
    queries,
    out_s,
    out_d,
    out_heading,
    out_valid,
    chunk,
):
    """Parallel version of the straight-end batch locate over query chunks."""
    m = queries.shape[0]
    n_tasks = (m + chunk - 1) // chunk
    for task in prange(n_tasks):
        lo = task * chunk
        hi = lo + chunk
        if hi > m:
            hi = m
        extended_locate_prepared_many_blocks(
            points,
            seg,
            seg_len,
            cum,
            next_good,
            first_idx,
            last_idx,
            total,
            queries[lo:hi],
            out_s[lo:hi],
            out_d[lo:hi],
            out_heading[lo:hi],
            out_valid[lo:hi],
        )


@njit(cache=True, parallel=True, fastmath=False)
def polyline_project_many_within_parallel(
    points, queries, lateral_tol, out_s, out_d, chunk
):
    """Parallel version of the tolerance-limited batch polyline projection."""
    m = queries.shape[0]
    n_tasks = (m + chunk - 1) // chunk
    for task in prange(n_tasks):
        lo = task * chunk
        hi = lo + chunk
        if hi > m:
            hi = m
        polyline_project_many_within(
            points,
            queries[lo:hi],
            lateral_tol,
            out_s[lo:hi],
            out_d[lo:hi],
        )


@njit(cache=True, parallel=True, fastmath=False)
def polygon_boxes_geometry_limited_parallel(
    vertices,
    offsets,
    signs,
    centers,
    headings,
    half_l,
    half_w,
    cutoffs,
    chunk,
    out_area,
    out_dist,
):
    """Parallel chunked :func:`polygon_boxes_geometry_limited`."""
    n_boxes = centers.shape[0]
    n_tasks = (n_boxes + chunk - 1) // chunk
    for task in prange(n_tasks):
        lo = task * chunk
        hi = lo + chunk
        if hi > n_boxes:
            hi = n_boxes
        m = hi - lo
        area_chunk = np.empty(m, dtype=np.float64)
        dist_chunk = np.empty(m, dtype=np.float64)
        polygon_boxes_geometry_limited(
            vertices,
            offsets,
            signs,
            centers[lo:hi],
            headings[lo:hi],
            half_l,
            half_w,
            cutoffs[lo:hi],
            area_chunk,
            dist_chunk,
        )
        out_area[lo:hi] = area_chunk
        out_dist[lo:hi] = dist_chunk


@njit(cache=True, parallel=False, fastmath=False)
def all_finite_points(arr):
    """Whether every coordinate of a 2-D point array is finite."""
    for i in range(arr.shape[0]):  # noqa: SIM110 - scalar loop in Numba
        if not (np.isfinite(arr[i, 0]) and np.isfinite(arr[i, 1])):
            return False
    return True


@njit(cache=True, parallel=False, fastmath=False)
def match_prepare_inputs(
    valid_row,
    xy_row,
    heading_row,
    win_steps,
    pi,
    two_pi,
    out_times,
    out_pts,
    out_h,
    out_obs,
):
    """Pack valid match rows into reusable float64 scratch buffers.

    Returns ``(count, all_headings_finite)``.  When headings are finite and
    ``win_steps > 0``, also fills the observed heading-delta series exactly as
    :func:`observed_heading_delta`.
    """
    n = valid_row.shape[0]
    count = 0
    all_finite = True
    for t in range(n):
        if valid_row[t]:
            h = heading_row[t]
            if not np.isfinite(h):
                all_finite = False
            out_times[count] = t
            out_pts[count, 0] = xy_row[t, 0]
            out_pts[count, 1] = xy_row[t, 1]
            out_h[count] = h
            count += 1
    if count >= 2 and all_finite and win_steps > 0:
        hu = np.empty(count, dtype=np.float64)
        hu[0] = out_h[0]
        correction = 0.0
        for i in range(1, count):
            d = out_h[i] - out_h[i - 1]
            x = d + pi
            q = np.floor(x / two_pi)
            ddmod = x - q * two_pi - pi
            if ddmod == -pi and d > 0.0:
                ddmod = pi
            ph = ddmod - d
            if abs(d) < pi:
                ph = 0.0
            correction += ph
            hu[i] = out_h[i] + correction
        for i in range(count):
            target = out_times[i] - win_steps
            lo = 0
            hi = count
            while lo < hi:
                mid = (lo + hi) // 2
                if out_times[mid] < target:
                    lo = mid + 1
                else:
                    hi = mid
            idx_lo = lo
            target = out_times[i] + win_steps
            lo = 0
            hi = count
            while lo < hi:
                mid = (lo + hi) // 2
                if out_times[mid] <= target:
                    lo = mid + 1
                else:
                    hi = mid
            idx_hi = lo - 1
            if idx_lo > count - 1:
                idx_lo = count - 1
            if idx_hi < 0:
                idx_hi = 0
            if idx_hi > count - 1:
                idx_hi = count - 1
            out_obs[i] = hu[idx_hi] - hu[idx_lo]
    return count, all_finite
