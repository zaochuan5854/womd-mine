"""Synthetic checks for joining an observed path to a chosen lane."""

from __future__ import annotations

import numpy as np

from womomine.route_extension import (
    MAX_CURVATURE,
    MAX_HEADING_DIFF_RAD,
    MAX_LATERAL_OFFSET_M,
    extend_along,
)


def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def _max_curvature(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    seg = np.diff(points, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    headings = np.arctan2(seg[:, 1], seg[:, 0])
    best = 0.0
    for i in range(1, len(seg)):
        if lengths[i - 1] <= 1e-9 or lengths[i] <= 1e-9:
            continue
        angle = abs(float(_wrap(headings[i] - headings[i - 1])))
        best = max(best, angle / (0.5 * float(lengths[i - 1] + lengths[i])))
    return best


def _project_s(points: np.ndarray, xy: np.ndarray) -> np.ndarray:
    seg = np.diff(points, axis=0)
    l2 = np.einsum("ij,ij->i", seg, seg)
    cum = np.concatenate(([0.0], np.cumsum(np.sqrt(l2))))
    out = []
    for p in xy:
        delta = p[None, :] - points[:-1]
        t = np.clip(np.einsum("ij,ij->i", delta, seg) / np.maximum(l2, 1e-15), 0.0, 1.0)
        closest = points[:-1] + t[:, None] * seg
        d2 = np.einsum("ij,ij->i", p[None, :] - closest, p[None, :] - closest)
        j = int(np.argmin(d2))
        out.append(float(cum[j] + t[j] * np.sqrt(max(l2[j], 0.0))))
    return np.asarray(out)


def _assert_extension_ok(
    observed: np.ndarray, out: np.ndarray, centreline: np.ndarray | None = None
) -> np.ndarray:
    assert out.ndim == 2 and out.shape[1] == 2
    np.testing.assert_array_equal(out[: len(observed)], observed)
    ext = out[len(observed) - 1 :]
    assert len(ext) >= 2
    assert np.all(np.isfinite(ext))
    assert _max_curvature(ext) <= MAX_CURVATURE + 1e-3
    if centreline is not None:
        s = _project_s(centreline, ext)
        assert np.all(np.diff(s) >= -0.15)
    return ext


def _arc(radius: float, angle: float = np.pi / 2.0, n: int = 60) -> np.ndarray:
    th = np.linspace(0.0, angle, n)
    return np.stack([radius * np.sin(th), radius * (1.0 - np.cos(th))], axis=1)


def test_straight_lane_with_lateral_offset_and_heading_change():
    centre = np.array([[0.0, 0.0], [40.0, 0.0]])
    for offset, heading in [(0.0, 0.0), (1.0, 0.0), (0.0, 0.4), (1.0, -0.4), (-1.4, 0.25)]:
        observed = np.array([[0.0, 0.0], [2.0, offset]])
        out = extend_along(observed, heading, centre, 20.0)
        ext = _assert_extension_ok(observed, out, centre)
        first = ext[1] - ext[0]
        assert abs(float(_wrap(np.arctan2(first[1], first[0]) - heading))) < 0.1
        assert abs(_polyline_length(ext) - 20.0) < 0.1
        # Back on the centreline and parallel to it, but only gradually.
        ext = extend_along(observed, heading, centre, 60.0)
        assert abs(ext[-1, 1]) < 0.03
        assert abs(ext[-1, 1] - ext[-2, 1]) < 0.01


def test_mid_turn_continuous_forward_and_curved():
    centre = _arc(10.0)
    i = 25
    tangent = np.array(
        [np.cos(np.linspace(0, np.pi / 2, 60)[i]), np.sin(np.linspace(0, np.pi / 2, 60)[i])]
    )
    normal = np.array([-tangent[1], tangent[0]])
    for offset in (0.0, 1.2, -1.2):
        p = centre[i] + offset * normal
        observed = np.array([p - 0.5 * tangent, p])
        out = extend_along(observed, float(np.linspace(0, np.pi / 2, 60)[i]), centre, 20.0)
        ext = _assert_extension_ok(observed, out, centre)
        assert _polyline_length(ext) >= 19.0
        # After 20 m the path has approached the lane.
        assert np.linalg.norm(ext[-1] - centre[-1]) < 12.0


def test_lane_that_ends_goes_on_straight():
    for centre, observed in [
        (np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[7.0, 0.0], [9.0, 1.0]])),
        (np.array([[1.0, 0.0], [3.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 1.0]])),
    ]:
        out = extend_along(observed, 0.0, centre, 15.0)
        ext = _assert_extension_ok(observed, out)
        assert abs(_polyline_length(ext) - 15.0) < 0.6
        # Beyond its end the lane counts as going straight on.
        longer = extend_along(observed, 0.0, np.array([centre[0], [60.0, 0.0]]), 15.0)
        np.testing.assert_allclose(out, longer, atol=1e-6)


def test_irregular_spacing_and_stopped_last_points():
    centre = np.array([[0.0, 0.0], [30.0, 0.0]])
    observed = np.array([[0.0, 0.0], [0.4, 0.0], [3.2, 0.0], [3.2, 0.0], [3.2, 0.0]])
    out = extend_along(observed, 0.2, centre, 15.0)
    ext = _assert_extension_ok(observed, out)
    first = ext[1] - ext[0]
    assert abs(float(_wrap(np.arctan2(first[1], first[0]) - 0.2))) < 0.05
    assert abs(ext[-1, 1]) < 0.5


def test_opposite_and_far_paths_go_straight_on():
    observed = np.array([[0.0, 0.0], [2.0, 0.0]])
    centre = np.array([[0.0, 0.0], [20.0, 0.0]])
    far = np.array([[0.0, 0.0], [2.0, MAX_LATERAL_OFFSET_M + 1.0]])
    for obs, heading in [(observed, np.pi), (observed, MAX_HEADING_DIFF_RAD + 0.1), (far, 0.0)]:
        out = extend_along(obs, heading, centre, 15.0)
        ext = _assert_extension_ok(obs, out)
        end = obs[-1] + 15.0 * np.array([np.cos(heading), np.sin(heading)])
        np.testing.assert_allclose(ext[-1], end, atol=1e-9)


def test_large_angle_to_the_lane_does_not_swing_out():
    centre = np.array([[0.0, 0.0], [80.0, 0.0]])
    observed = np.array([[5.0, -1.0], [5.0, 0.0]])
    out = extend_along(observed, np.deg2rad(75.0), centre, 60.0)
    ext = _assert_extension_ok(observed, out, centre)
    assert abs(_polyline_length(ext) - 60.0) < 0.5
    assert np.abs(ext[:, 1]).max() < 5.0
    assert abs(ext[-1, 1]) < 0.3


def test_kink_and_offset_beyond_curvature_radius_do_not_fold():
    # 90-degree kink with a lateral offset before the corner.
    kink = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]])
    p0 = np.array([16.0, 1.0])
    observed = np.array([p0 - 0.5 * np.array([1.0, 0.0]), p0])
    out = extend_along(observed, 0.0, kink, 15.0)
    ext = _assert_extension_ok(observed, out)
    assert _polyline_length(ext) > 10.0
    # Overshoots the corner by no more than the vehicle's own turn needs.
    assert ext[:, 0].max() < 22.0

    # Offset deeper than the radius of a tight inside curve.
    arc = _arc(4.0, n=40)
    i = 15
    th = np.linspace(0.0, np.pi / 2.0, 40)[i]
    tangent = np.array([np.cos(th), np.sin(th)])
    normal = np.array([-tangent[1], tangent[0]])
    q0 = arc[i] + 5.5 * normal
    obs2 = np.array([q0 - 0.5 * tangent, q0])
    out2 = extend_along(obs2, float(th), arc, 15.0)
    ext2 = _assert_extension_ok(obs2, out2)
    assert _polyline_length(ext2) > 10.0
    # Every added point progresses in the vehicle's own initial direction or
    # around the turn; nothing jumps backwards over the start.
    steps = np.diff(ext2, axis=0)
    assert np.all(np.einsum("ij,ij->i", steps, steps) > 0.0)


def test_only_vehicles_and_cyclists_along_a_lane_follow_it():
    from womomine.lanes import _travels_along
    from womomine.types import AgentType

    class Graph:
        def project(self, lane_id, xy):
            return 0.0, 0.0

        def point_at(self, lane_id, s):
            return np.zeros(2), 0.0

    here = np.zeros(2)
    assert _travels_along(Graph(), 1, here, 0.3, AgentType.CYCLIST)
    assert not _travels_along(Graph(), 1, here, 1.2, AgentType.CYCLIST)
    assert not _travels_along(Graph(), 1, here, 0.0, AgentType.PEDESTRIAN)
