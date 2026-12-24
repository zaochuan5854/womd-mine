from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from womomine import geometry, kernels, kinematics
from womomine.evidence import passage
from womomine.evidence.types import EvidenceConfig
from womomine.geometry import box_polygon

# ---------------------------------------------------------------------------
# Reference Python implementations (the former arithmetic)


def ref_polyline_project(points: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    goal = np.asarray(target, dtype=np.float64).reshape(2)
    if pts.shape[0] == 0:
        return 0.0, math.inf
    if pts.shape[0] == 1:
        return 0.0, float(np.linalg.norm(pts[0] - goal))
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    best_s = 0.0
    best_d = np.inf
    for k in range(len(seg)):
        l2 = float(seg_len[k] * seg_len[k])
        if l2 <= 1e-18:
            t = 0.0
        else:
            t = float((goal - pts[k]) @ seg[k]) / l2
            t = min(1.0, max(0.0, t))
        proj = pts[k] + t * seg[k]
        d = float(np.linalg.norm(goal - proj))
        if d < best_d:
            best_d = d
            best_s = float(cum[k] + t * seg_len[k])
    return best_s, best_d


def ref_arclengths(points: np.ndarray, targets: np.ndarray):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    goals = np.asarray(targets, dtype=np.float64).reshape(-1, 2)
    if goals.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    if pts.shape[0] == 0:
        return np.zeros(goals.shape[0]), np.full(goals.shape[0], np.inf)
    if pts.shape[0] == 1:
        return np.zeros(goals.shape[0]), np.linalg.norm(goals - pts[0], axis=1)
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    seg_len2 = seg_len * seg_len
    delta = goals[:, None, :] - pts[None, :-1, :]
    t = np.sum(delta * seg[None, :, :], axis=2) / np.maximum(seg_len2[None, :], 1e-18)
    t = np.clip(t, 0.0, 1.0)
    proj = pts[None, :-1, :] + t[:, :, None] * seg[None, :, :]
    diff = goals[:, None, :] - proj
    d2 = np.sum(diff * diff, axis=2)
    rows = np.arange(goals.shape[0])
    k = np.argmin(d2, axis=1)
    return cum[k] + t[rows, k] * seg_len[k], np.sqrt(d2[rows, k])


def ref_distances(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    targets = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    pts = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    if targets.shape[0] == 0:
        return np.zeros(0)
    if pts.shape[0] == 0:
        return np.full(targets.shape[0], np.inf)
    if pts.shape[0] == 1:
        return np.linalg.norm(targets - pts[0], axis=1)
    seg = np.diff(pts, axis=0)
    l2 = np.sum(seg * seg, axis=1)
    delta = targets[:, None, :] - pts[None, :-1, :]
    t = np.clip(np.sum(delta * seg[None, :, :], axis=2) / np.maximum(l2[None, :], 1e-18), 0, 1)
    proj = pts[None, :-1, :] + t[:, :, None] * seg[None, :, :]
    diff = targets[:, None, :] - proj
    return np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))


def ref_sample_positions(points: np.ndarray, s_values) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    ss = np.asarray(s_values, dtype=np.float64).reshape(-1)
    if pts.shape[0] < 2:
        return np.repeat(pts[:1], ss.shape[0], axis=0)
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.repeat(pts[:1], ss.shape[0], axis=0)
    s_clipped = np.clip(ss, 0.0, total)
    k = np.searchsorted(cum, s_clipped, side="right") - 1
    k = np.clip(k, 0, len(seg) - 1)
    local = s_clipped - cum[k]
    scale = np.where(seg_len[k] > 1e-12, local / np.maximum(seg_len[k], 1e-12), 0.0)
    return pts[k] + scale[:, None] * seg[k]


def ref_project_many(points: np.ndarray, queries: np.ndarray):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    query = np.asarray(queries, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] == 0:
        return (
            np.zeros(query.shape[0]),
            np.full(query.shape[0], np.inf),
            np.zeros(query.shape[0], dtype=np.int64),
        )
    if points.shape[0] < 2:
        return (
            np.zeros(query.shape[0]),
            np.linalg.norm(query - points[0], axis=1),
            np.zeros(query.shape[0], dtype=np.int64),
        )
    a = points[:-1]
    seg = points[1:] - a
    l2 = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12)
    seg_len = np.sqrt(l2)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    qx = query[:, 0, None]
    qy = query[:, 1, None]
    ax = a[None, :, 0]
    ay = a[None, :, 1]
    sx = seg[None, :, 0]
    sy = seg[None, :, 1]
    dx = qx - ax
    dy = qy - ay
    t = np.clip((dx * sx + dy * sy) / l2[None, :], 0.0, 1.0)
    gx = ax + t * sx
    gy = ay + t * sy
    ex = qx - gx
    ey = qy - gy
    dist2 = ex * ex + ey * ey
    idx = np.argmin(dist2, axis=1)
    rows = np.arange(query.shape[0])
    return cum[idx] + t[rows, idx] * seg_len[idx], np.sqrt(dist2[rows, idx]), idx.astype(np.int64)


def box_corners(center, heading, length, width):
    c = np.asarray(center, dtype=np.float64)
    u = np.array([math.cos(heading), math.sin(heading)])
    v = np.array([-math.sin(heading), math.cos(heading)])
    hl, hw = 0.5 * length, 0.5 * width
    return np.array(
        [c + u * hl + v * hw, c - u * hl + v * hw, c - u * hl - v * hw, c + u * hl - v * hw]
    )


def box_at(center, heading, length, width) -> Polygon:
    return Polygon(box_corners(center, heading, length, width))


def rings_of(poly: Polygon):
    ring = geometry.prepare_polygon(poly)
    assert ring is not None
    return ring


# ---------------------------------------------------------------------------
# Polyline kernels


def test_polyline_project_matches_reference_random_and_boundary():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(2, 8))
        pts = rng.normal(size=(n, 2))
        # Insert duplicate vertices to exercise zero-length segments.
        if n > 2 and rng.random() < 0.5:
            pts[1] = pts[0]
        target = rng.normal(size=2)
        got = geometry.polyline_project(pts, target)
        exp = ref_polyline_project(pts, target)
        np.testing.assert_allclose(got, exp, rtol=0, atol=1e-10)
    # Single point, empty, zero-length, NaN points/target.
    one = np.array([[2.0, 3.0]])
    assert geometry.polyline_project(one, np.array([5.0, 7.0])) == (0.0, 5.0)
    assert geometry.polyline_project(np.zeros((0, 2)), np.array([1.0, 1.0])) == (0.0, math.inf)
    zero = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    np.testing.assert_allclose(
        geometry.polyline_project(zero, np.array([1.5, 2.0])),
        ref_polyline_project(zero, np.array([1.5, 2.0])),
        atol=1e-10,
    )
    nan_pts = np.array([[0.0, 0.0], [1.0, 0.0], [np.nan, 1.0]])
    assert geometry.polyline_project(nan_pts, np.array([0.5, 0.5])) == ref_polyline_project(
        nan_pts, np.array([0.5, 0.5])
    )
    nan_target = np.array([np.nan, 0.5])
    got = geometry.polyline_project(np.array([[0.0, 0.0], [1.0, 0.0]]), nan_target)
    exp = ref_polyline_project(np.array([[0.0, 0.0], [1.0, 0.0]]), nan_target)
    assert got[0] == exp[0]
    assert math.isinf(got[1]) and math.isinf(exp[1])


def test_polyline_arclengths_and_distances_match_reference_including_nan():
    rng = np.random.default_rng(11)
    for _ in range(30):
        n = int(rng.integers(2, 7))
        pts = rng.normal(size=(n, 2))
        if n > 2:
            pts[1] = pts[0]
        goals = rng.normal(size=(12, 2))
        s, d = geometry.polyline_arclengths(pts, goals)
        rs, rd = ref_arclengths(pts, goals)
        np.testing.assert_allclose(s, rs, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d, rd, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            geometry.polyline_distances(goals, pts),
            ref_distances(goals, pts),
            atol=1e-10,
            rtol=0,
        )
    # Boundary shapes: empty, single point, zero length, NaN.
    for pts in (
        np.zeros((0, 2)),
        np.array([[1.0, 2.0]]),
        np.array([[1.0, 1.0], [1.0, 1.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0], [np.nan, 1.0]]),
    ):
        goals = np.array([[0.5, 0.5], [np.nan, 0.2]])
        s, d = geometry.polyline_arclengths(pts, goals)
        rs, rd = ref_arclengths(pts, goals)
        np.testing.assert_allclose(s, rs, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(d, rd, atol=1e-12, equal_nan=True)
    empty_targets = np.zeros((0, 2))
    s, d = geometry.polyline_arclengths(np.array([[0.0, 0.0], [1.0, 0.0]]), empty_targets)
    assert s.shape == (0,) and d.shape == (0,)


def test_polyline_sampling_and_many_projection_match_reference():
    rng = np.random.default_rng(13)
    for _ in range(30):
        n = int(rng.integers(2, 7))
        pts = rng.normal(size=(n, 2))
        if n > 2:
            pts[1] = pts[0]
        total = geometry.polyline_length(pts)
        ss = np.concatenate(
            [
                np.array([-1.0, 0.0, total * 0.5, total, total + 2.0]),
                rng.uniform(-1, total + 1, size=5),
            ]
        )
        got = geometry.polyline_sample_positions(pts, ss)
        exp = ref_sample_positions(pts, ss)
        np.testing.assert_allclose(got, exp, atol=1e-10, rtol=0)
        q = rng.normal(size=(8, 2))
        s, d, idx = geometry.project_polyline_many(pts, q)
        rs, rd, ridx = ref_project_many(pts, q)
        np.testing.assert_allclose(s, rs, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d, rd, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(idx, ridx)
    # Boundary: single point, zero-length polyline, NaN queries.
    one = np.array([[2.0, 2.0]])
    np.testing.assert_allclose(
        geometry.polyline_sample_positions(one, [0.0, 5.0]), ref_sample_positions(one, [0.0, 5.0])
    )
    q = np.array([[1.0, 2.0], [np.nan, 2.0]])
    for pts in (one, np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[0.0, 0.0], [np.nan, 0.0]])):
        got = geometry.project_polyline_many(pts, q)
        exp = ref_project_many(pts, q)
        for a, b in zip(got, exp, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-10, equal_nan=True)
    assert geometry.point_polyline_distance(np.array([0.0, 1.0]), np.zeros((0, 2))) == math.inf
    assert geometry.point_polyline_distance(
        np.array([0.0, 1.0]), np.array([[0.0, 0.0], [1.0, 0.0]])
    ) == pytest.approx(1.0)


def test_point_polyline_distance_matches_former_formula():
    rng = np.random.default_rng(17)
    for _ in range(30):
        pts = rng.normal(size=(int(rng.integers(2, 8)), 2))
        if rng.random() < 0.5:
            pts[1] = pts[0]
        p = rng.normal(size=2)
        if len(pts) == 1:
            exp = float(np.linalg.norm(p - pts[0]))
        else:
            a = pts[:-1]
            b = pts[1:]
            seg = b - a
            l2 = np.sum(seg * seg, axis=1)
            t = np.clip(np.sum((p[None, :] - a) * seg, axis=1) / np.maximum(l2, 1e-18), 0, 1)
            closest = a + t[:, None] * seg
            exp = float(np.min(np.linalg.norm(closest - p[None, :], axis=1)))
        assert geometry.point_polyline_distance(p, pts) == pytest.approx(exp, abs=1e-10)


# ---------------------------------------------------------------------------
# Polygon / box geometry


def test_polygon_box_geometry_matches_shapely_random_shapes():
    rng = np.random.default_rng(23)
    for _it in range(120):
        n = int(rng.integers(3, 11))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(0.6, 4.5, n)
        poly = Polygon(np.c_[rad * np.cos(ang), rad * np.sin(ang)])
        if not poly.is_valid:
            continue
        if rng.random() < 0.3:
            c = poly.centroid
            hole = Polygon(
                [
                    [c.x - 0.25, c.y - 0.25],
                    [c.x + 0.25, c.y - 0.25],
                    [c.x + 0.25, c.y + 0.25],
                    [c.x - 0.25, c.y + 0.25],
                ]
            )
            poly = poly.difference(hole)
            if poly.geom_type != "Polygon":
                continue
        rings = rings_of(poly)
        centers = rng.uniform(-6, 6, size=(8, 2))
        headings = rng.uniform(-np.pi, np.pi, size=8)
        lengths = rng.uniform(0.5, 5.0, size=8)
        widths = rng.uniform(0.4, 2.2, size=8)
        for i in range(8):
            area, dist = geometry.polygon_box_geometry(
                rings, centers[i], headings[i], 0.5 * lengths[i], 0.5 * widths[i]
            )
            box = box_at(centers[i], headings[i], lengths[i], widths[i])
            exp_area = box.intersection(poly).area
            exp_dist = box.distance(poly)
            assert area == pytest.approx(exp_area, abs=1e-7, rel=1e-7)
            assert dist == pytest.approx(exp_dist, abs=1e-6, rel=1e-9)


def test_polygon_box_geometry_boundary_cases():
    # Concave U shape; boxes inside, outside, touching, tiny overlap, covering.
    u = Polygon([(0, 0), (6, 0), (6, 6), (4.5, 6), (4.5, 1.5), (1.5, 1.5), (1.5, 6), (0, 6)])
    rings = rings_of(u)
    cases = [
        ((0.75, 0.75), 0.0, 1.0, 1.0),  # fully inside
        ((10.0, 10.0), 0.3, 1.5, 0.8),  # fully outside
        ((3.0, 6.0), 0.0, 1.0, 1.0),  # touching only (edge)
        ((3.0, 6.00001), 0.0, 1.0, 1.0),  # tiny overlap area ~1e-5
        ((3.0, 3.0), 0.0, 8.0, 8.0),  # covers the shape
        ((4.5, 4.0), 0.0, 1.0, 1.0),  # exactly inside the notch gap
    ]
    for center, heading, length, width in cases:
        area, dist = geometry.polygon_box_geometry(
            rings, center, heading, 0.5 * length, 0.5 * width
        )
        box = box_at(center, heading, length, width)
        assert area == pytest.approx(box.intersection(u).area, abs=1e-7)
        assert dist == pytest.approx(box.distance(u), abs=1e-6)
    # Hole: box fully in hole has zero area and distance to the hole boundary.
    frame = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], holes=[[(3, 3), (7, 3), (7, 7), (3, 7)]])
    ring2 = rings_of(frame)
    for center, heading, length, width in (
        ((5.0, 5.0), 0.0, 1.0, 1.0),
        ((1.0, 1.0), 0.2, 1.0, 1.0),
        ((3.0, 5.0), 0.0, 1.0, 1.0),
    ):
        area, dist = geometry.polygon_box_geometry(
            ring2, center, heading, 0.5 * length, 0.5 * width
        )
        box = box_at(center, heading, length, width)
        assert area == pytest.approx(box.intersection(frame).area, abs=1e-7)
        assert dist == pytest.approx(box.distance(frame), abs=1e-6)
    # Self-intersecting input is rejected by prepare_polygon (caller falls back).
    bowtie = Polygon([(0, 0), (2, 2), (0, 2), (2, 0)])
    assert not bowtie.is_valid
    assert geometry.prepare_polygon(bowtie) is None
    assert geometry.prepare_polygon(np.array([[0, 0], [np.nan, 1], [1, 1]])) is None
    # Batch form equals single calls.
    centers = np.array([c[0] for c in cases])
    headings = np.array([c[1] for c in cases])
    areas = np.empty(len(cases))
    dists = np.empty(len(cases))
    lengths = np.array([c[2] for c in cases])
    widths = np.array([c[3] for c in cases])
    for i in range(len(cases)):
        areas[i], dists[i] = geometry.polygon_box_geometry(
            rings, centers[i], headings[i], 0.5 * lengths[i], 0.5 * widths[i]
        )
    # All same-size boxes in batch.
    b_centers = np.array([(0.75, 0.75), (10.0, 10.0), (3.0, 6.0), (3.0, 3.0)])
    b_areas, b_dists = geometry.polygon_boxes_geometry(rings, b_centers, np.zeros(4), 0.5, 0.5)
    for i, (c, h) in enumerate(zip(b_centers, np.zeros(4), strict=True)):
        area, dist = geometry.polygon_box_geometry(rings, c, h, 0.5, 0.5)
        assert b_areas[i] == pytest.approx(area)
        assert b_dists[i] == pytest.approx(dist)


def test_points_polygon_distances_match_shapely():
    rng = np.random.default_rng(29)
    poly = Polygon([(0, 0), (8, 0), (8, 8), (0, 8)], holes=[[(2, 2), (6, 2), (6, 6), (2, 6)]])
    rings = rings_of(poly)
    points = rng.uniform(-3, 11, size=(80, 2))
    points = np.vstack([points, [[4.0, 4.0], [2.0, 4.0], [0.0, 0.0]]])
    got = geometry.points_polygon_distances(rings, points)
    from shapely.geometry import Point

    exp = np.array([Point(p).distance(poly) for p in points])
    np.testing.assert_allclose(got, exp, atol=1e-7, rtol=0)


# ---------------------------------------------------------------------------
# Kinematics reference


def test_interpolation_kernel_matches_reference_loop():
    rng = np.random.default_rng(31)
    n = 5
    valid = rng.random((n, 91)) < 0.25
    valid[:, 0] = False
    xy = rng.normal(size=(n, 91, 2)).astype(np.float32)
    heading = rng.uniform(-np.pi, np.pi, size=(n, 91)).astype(np.float32)
    vel = rng.normal(size=(n, 91, 2)).astype(np.float32)
    obs = valid.copy()
    obs[1, 10:16] = False
    obs[1, 10] = True
    obs[1, 15] = True
    obs[1, 40:43] = False
    obs[1, 40] = True
    obs[1, 42] = True

    class A:
        pass

    a = A()
    a.valid = obs
    a.xy = xy.copy()
    a.xy[~obs] = np.nan
    a.heading = heading.copy()
    a.heading[~obs] = np.nan
    a.vel = vel.copy()
    a.vel[~obs] = np.nan
    res = kinematics.interpolate_agents(a, max_gap_s=0.5)
    # Reference behavior at the manually constructed gaps.
    gap = np.arange(11, 15)
    frac = (gap - 10) / 5.0
    np.testing.assert_allclose(
        res.xy[1, gap],
        xy[1, 10][None] * (1 - frac[:, None]) + xy[1, 15][None] * frac[:, None],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        res.vel[1, gap],
        vel[1, 10][None] * (1 - frac[:, None]) + vel[1, 15][None] * frac[:, None],
        atol=1e-5,
    )
    h0, h1 = float(heading[1, 10]), float(heading[1, 15])
    delta = ((h1 - h0 + np.pi) % (2 * np.pi)) - np.pi
    np.testing.assert_allclose(res.heading[1, gap], h0 + frac * delta, atol=1e-4)
    assert res.interpolated[1, 11:15].all()
    assert res.interpolated[1, 41].all()
    assert not res.valid[1, 1] or bool(obs[1, 1])


def test_acceleration_kernel_matches_reference_numpy():
    rng = np.random.default_rng(37)
    vel = np.cumsum(rng.normal(size=(3, 91, 2)), axis=1).astype(np.float32)
    valid = rng.random((3, 91)) > 0.1
    acc = kinematics.longitudinal_acceleration(vel, valid, window_s=0.5)
    # Reference numpy loop.
    sp = kinematics.speed(vel, valid).astype(np.float64)
    out = np.full((3, 91), np.nan)
    half = 0.5 * 0.5 / 0.1
    for t in range(91):
        lo, hi = int(np.floor(t - half)), int(np.ceil(t - half))
        lo2, hi2 = int(np.floor(t + half)), int(np.ceil(t + half))
        if lo < 0 or hi >= 91 or lo2 < 0 or hi2 >= 91:
            continue
        before = (
            sp[:, lo]
            if lo == hi
            else sp[:, lo] * (1 - (t - half - lo)) + sp[:, hi] * (t - half - lo)
        )
        after = (
            sp[:, lo2]
            if lo2 == hi2
            else sp[:, lo2] * (1 - (t + half - lo2)) + sp[:, hi2] * (t + half - lo2)
        )
        out[:, t] = (after - before) / 0.5
    np.testing.assert_allclose(acc, out, atol=1e-5, equal_nan=True)


# ---------------------------------------------------------------------------
# Passage route scan and cache safety


def test_route_boxes_overlap_bbox_pruning_matches_unpruned_shapely():
    cfg = EvidenceConfig()
    rng = np.random.default_rng(41)
    for _ in range(15):
        route = np.cumsum(rng.normal(scale=1.5, size=(12, 2)), axis=0)
        # Include a sharp turn and some duplicate points.
        route[5] = route[4]
        region = Polygon(
            [
                [3.0, 3.0],
                [5.0, 3.0],
                [5.0, 6.0],
                [3.0, 6.0],
            ]
        )
        length, width = 4.5, 1.9
        total = geometry.polyline_length(route)
        s0 = float(rng.uniform(0.0, total * 0.4))
        got = passage._route_boxes_overlap(route, s0, total, region, length, width, cfg)
        # Original implementation.
        line = LineString(route)
        lo = max(0.0, min(s0, total))
        hi = min(total, max(s0, total))
        exp = []
        if hi - lo > 1e-9:
            n = max(2, int(np.ceil((hi - lo) / cfg.route_sample_m)) + 1)
            for s in np.linspace(lo, hi, n):
                p = line.interpolate(float(s))
                p2 = line.interpolate(min(total, float(s) + 0.15))
                p1 = line.interpolate(max(0.0, float(s) - 0.15))
                d = np.array([p2.x - p1.x, p2.y - p1.y])
                if np.linalg.norm(d) <= 1e-9:
                    continue
                h = float(np.arctan2(d[1], d[0]))
                hit = (
                    passage.overlap_area(
                        box_polygon(np.array([p.x, p.y]), h, length, width), region, cfg
                    )
                    > cfg.area_eps_m2
                )
                exp.append((float(s), hit))
        assert len(got) == len(exp)
        for (sg, hg), (se, he) in zip(got, exp, strict=True):
            assert sg == pytest.approx(se, abs=1e-9)
            assert hg == he


def test_swept_path_cache_does_not_keep_scene_arrays_alive():
    import gc
    import weakref

    pts = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 1.0]], dtype=np.float64)
    ref = weakref.ref(pts)
    poly = geometry.swept_path(pts, 2.0, 0.9, 4)
    assert poly is not None
    assert geometry.swept_path(pts, 2.0, 0.9, 4) is poly
    del pts
    gc.collect()
    assert ref() is None
    # Content from a dead scene cannot be hit through a reused address/id.
    new_pts = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    poly2 = geometry.swept_path(new_pts, 2.0, 0.9, 4)
    assert poly2 is not None and poly2 is not poly


def test_route_points_cache_does_not_retain_raw_arrays():
    import gc
    import weakref

    raw = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    ref = weakref.ref(raw)
    cleaned = geometry.route_points(raw)
    assert cleaned is not None and cleaned.shape == (3, 2)
    assert geometry.route_points(raw) is cleaned
    assert geometry.route_points(cleaned) is cleaned
    del raw
    gc.collect()
    assert ref() is None


# ---------------------------------------------------------------------------
# Shared optimisation kernels (reference equivalents on random inputs)


def test_polyline_dedupe_matches_former_python_loop():
    from womomine import geometry as geo

    rng = np.random.default_rng(101)

    def ref(points, tol=1e-6):
        arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if arr.shape[0] == 0:
            return arr
        keep = [0]
        for i in range(1, arr.shape[0]):
            if not np.isfinite(arr[i]).all():
                continue
            if float(np.linalg.norm(arr[i] - arr[keep[-1]])) > tol:
                keep.append(i)
        return arr[keep]

    for _ in range(25):
        pts = np.cumsum(rng.normal(scale=0.4, size=(30, 2)), axis=0)
        # Exact duplicates, points inside the tolerance, and a non-finite row.
        pts[5] = pts[4]
        pts[8] = pts[7] + 2e-7
        pts[12] = np.nan
        np.testing.assert_allclose(geo.polyline_dedupe(pts), ref(pts), atol=0, rtol=0)
    assert geo.polyline_dedupe(np.zeros((0, 2))).shape == (0, 2)


def test_observed_heading_delta_matches_numpy_unwrap_reference():
    rng = np.random.default_rng(103)
    for _ in range(30):
        n = int(rng.integers(2, 30))
        valid_times = np.sort(rng.choice(np.arange(91), size=n, replace=False)).astype(np.int64)
        h = np.cumsum(rng.normal(scale=0.8, size=n))
        h += rng.uniform(-4.0, 4.0)
        win = int(rng.integers(1, 40))
        out = np.empty(n, dtype=np.float64)
        kernels.observed_heading_delta(
            h, valid_times, win, float(np.pi), float(2.0 * np.pi), out
        )
        hu = np.unwrap(h)
        lo = np.clip(np.searchsorted(valid_times, valid_times - win, side="left"), 0, n - 1)
        hi = np.clip(np.searchsorted(valid_times, valid_times + win, side="right") - 1, 0, n - 1)
        np.testing.assert_allclose(out, hu[hi] - hu[lo], atol=1e-12, rtol=0)


def test_viterbi_runs_matches_python_reference():
    from womomine import kernels as kern

    rng = np.random.default_rng(107)

    def ref(emit, trans, run_starts, run_ends, off_index, floor):
        S, T = emit.shape
        out = np.full(T, -1, dtype=np.int64)
        for r0, r1 in zip(run_starts, run_ends, strict=True):
            run_len = r1 - r0
            if run_len <= 0:
                continue
            emit_run = emit[:, r0:r1].T.tolist()
            state_lists = []
            for k in range(run_len):
                em = emit_run[k]
                cur = [s for s in range(off_index) if em[s] > floor]
                cur.append(off_index)
                state_lists.append(cur)
            dp = [emit_run[0][s] for s in state_lists[0]]
            prev_states = state_lists[0]
            backs = []
            for k in range(1, run_len):
                cur_states = state_lists[k]
                em = emit_run[k]
                new_dp = []
                bp = []
                for cs in cur_states:
                    best = -1e300
                    bi = 0
                    for i, ps in enumerate(prev_states):
                        val = dp[i] + float(trans[ps, cs])
                        if val > best:
                            best = val
                            bi = i
                    new_dp.append(best + em[cs])
                    bp.append(bi)
                dp = new_dp
                backs.append(bp)
                prev_states = cur_states
            cur_idx = max(range(len(dp)), key=dp.__getitem__)
            chosen = [0] * run_len
            chosen[-1] = cur_idx
            for k in range(run_len - 2, -1, -1):
                cur_idx = backs[k][cur_idx]
                chosen[k] = cur_idx
            for k in range(run_len):
                state = state_lists[k][chosen[k]]
                if state != off_index:
                    out[r0 + k] = state
        return out

    for _ in range(12):
        U = int(rng.integers(1, 7))
        S = U + 1
        T = int(rng.integers(2, 25))
        emit = rng.normal(size=(S, T))
        emit[:U] -= rng.uniform(0.0, 3.0, size=(U, 1))
        trans = rng.normal(scale=0.6, size=(S, S))
        n_runs = int(rng.integers(1, min(4, T) + 1))
        cuts = sorted(rng.choice(np.arange(1, T), size=n_runs - 1, replace=False).tolist())
        starts = np.asarray([0, *cuts], dtype=np.int64)
        ends = np.asarray([*cuts, T], dtype=np.int64)
        floor = float(np.quantile(emit, 0.25))
        out = np.empty(T, dtype=np.int64)
        kern.viterbi_runs(emit, trans, starts, ends, U, floor, out)
        expected = ref(emit, trans, starts, ends, U, floor)
        np.testing.assert_array_equal(out, expected)


def test_lane_candidate_mask_matches_tuple_mask_reference():
    from womomine import kernels as kern

    rng = np.random.default_rng(109)

    def ref(dists, idxs, h_valid, sample_heading, sample_lane_idx, sample_bike,
            exclude_bike, use_gate, gate_rad, k_query):
        T, K = dists.shape
        N = int(sample_lane_idx.max()) + 1 if sample_lane_idx.size else 0
        n_samples = len(sample_heading)
        finite = np.isfinite(dists).copy()
        if use_gate:
            safe_idx = np.minimum(idxs, n_samples - 1)
            sample_h = sample_heading[safe_idx]
            wrapped = (h_valid[:, None] - sample_h + np.pi) % (2 * np.pi) - np.pi
            finite &= (~np.isfinite(sample_h)) | (np.abs(wrapped) <= gate_rad)
        dense = bool(np.any(finite.sum(axis=1) >= k_query))
        mask = np.zeros((T, N), dtype=bool)
        rows, cols = np.nonzero(finite)
        for t, q in zip(rows.tolist(), cols.tolist(), strict=True):
            si = int(idxs[t, q])
            li = int(sample_lane_idx[si])
            if li >= 0 and not (exclude_bike and bool(sample_bike[si])):
                mask[t, li] = True
        return dense, mask

    T, K, N = 7, 8, 5
    sample_heading = rng.normal(scale=2.0, size=30)
    sample_heading[4] = np.nan
    sample_lane_idx = rng.integers(0, N, size=30).astype(np.int64)
    sample_bike = rng.random(30) < 0.3
    h_valid = rng.normal(scale=2.0, size=T)
    for use_gate in (False, True):
        for exclude_bike in (False, True):
            for dense_case in (False, True):
                dists = rng.uniform(0.0, 5.0, size=(T, K))
                idxs = rng.integers(0, 30, size=(T, K)).astype(np.int64)
                dists[rng.random((T, K)) < 0.35] = np.inf
                idxs[~np.isfinite(dists)] = 30
                k_query = 3 if dense_case else 8
                out = np.empty((T, N), dtype=np.bool_)
                dense_flag = kern.lane_candidate_mask(
                    dists,
                    idxs,
                    h_valid,
                    sample_heading,
                    sample_lane_idx,
                    sample_bike,
                    exclude_bike,
                    use_gate,
                    1.2,
                    k_query,
                    float(2.0 * np.pi),
                    float(np.pi),
                    out,
                )
                exp_dense, exp_mask = ref(
                    dists,
                    idxs,
                    h_valid,
                    sample_heading,
                    sample_lane_idx,
                    sample_bike,
                    exclude_bike,
                    use_gate,
                    1.2,
                    k_query,
                )
                assert bool(dense_flag) == exp_dense
                if not dense_flag:
                    np.testing.assert_array_equal(out, exp_mask)
