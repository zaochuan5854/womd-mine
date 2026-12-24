"""Compiled numeric loops over plain arrays (see docs/performance.md).

Nothing here knows about scenarios, lanes or thresholds. Callers go through
``geometry`` and ``kinematics``, which check inputs and name the question.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# ---------------------------------------------------------------------------
# Polyline projection and sampling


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
def steer_along(points, cum, s, x, y, heading, n_steps, step, approach, response, kappa_max, chord):
    """Positions of a vehicle steered along ``points`` for ``n_steps`` of ``step`` metres.

    ``points`` must have no zero-length segments and ``cum`` is its arclength;
    ``s`` is where the vehicle at (``x``, ``y``) stands along it.
    """
    out = np.empty((n_steps, 2))
    for k in range(n_steps):
        # The foot on the lane only moves forward, so a bend never pulls it back.
        for _ in range(3):
            cx, cy = _lane_point_at(points, cum, s)
            lane = lane_heading_at(points, cum, s, chord)
            ahead = (x - cx) * np.cos(lane) + (y - cy) * np.sin(lane)
            s += min(max(ahead, 0.0), 2.0 * step)
        cx, cy = _lane_point_at(points, cum, s)
        lane = lane_heading_at(points, cum, s, chord)
        offset = (y - cy) * np.cos(lane) - (x - cx) * np.sin(lane)
        wanted = lane_heading_at(points, cum, s + response, chord) - np.arctan(offset / approach)
        error = (wanted - heading + np.pi) % (2.0 * np.pi) - np.pi
        kappa = min(max(error / response, -kappa_max), kappa_max)
        middle = heading + 0.5 * kappa * step
        x += step * np.cos(middle)
        y += step * np.sin(middle)
        heading += kappa * step
        out[k, 0] = x
        out[k, 1] = y
    return out
