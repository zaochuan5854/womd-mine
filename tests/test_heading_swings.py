import numpy as np

from womdmine import synth
from womdmine.context import ScenarioContext
from womdmine.heading_swings import HeadingSwing, heading_swings, relative_heading
from womdmine.lane_paths import lane_path


def _ctx(scn):
    return ScenarioContext(scn, load_signals=False)


def test_relative_heading_is_zero_on_curved_lane_keeping():
    scn = synth.lane_change_with_trailing_vehicle()
    ctx = _ctx(scn)
    path = lane_path(ctx, 2, follow=ctx.interp.xy[1], back_m=60, ahead_m=60)
    # Agent 1 follows the right lane centre; its relative heading stays near 0.
    angle = relative_heading(ctx, 1, path)
    finite = angle[np.isfinite(angle)]
    assert finite.size > 20
    assert np.max(np.abs(finite)) < 0.03
    assert heading_swings(ctx, 1, path) == ()


def test_s_shape_grows_and_returns_parallel():
    scn = synth.lane_change_with_trailing_vehicle()
    ctx = _ctx(scn)
    path = lane_path(ctx, 2, follow=ctx.interp.xy[0], back_m=60, ahead_m=60)
    swings = heading_swings(ctx, 0, path)
    assert len(swings) == 1
    sw = swings[0]
    assert isinstance(sw, HeadingSwing)
    assert sw.side == "left"
    assert sw.grew is True
    assert sw.start_rad < 0.03
    assert sw.peak_rad > 0.2
    assert sw.end_rad < 0.03
    assert sw.own_turn_rad > 0.05
    assert sw.start_observed is True
    assert sw.end_observed is True


def test_decay_only_after_turn_is_not_a_new_swing():
    # A right turn connector ends angled towards the exit lane; the vehicle
    # then straightens (decays to parallel) without turning further.
    scn = synth.left_turn_passes_first()
    ctx = _ctx(scn)
    # Follow agent 1 through the left turn; the path through the connector and
    # outgoing lane is one continuous path, so the relative angle is zero.
    track = ctx.lane_track(1)
    lane = next(lid for lid, _, _ in track.sequence if lid >= 0)
    path = lane_path(ctx, lane, follow=ctx.interp.xy[1], back_m=120, ahead_m=120)
    for sw in heading_swings(ctx, 1, path):
        assert sw.grew is False


def test_two_same_side_swings_are_separate_when_angle_dips():
    # Three parallel east-bound lanes at y = -3.5, 0, +3.5.
    from womdmine.types import Lane, LaneNeighbor, LaneType, MapData

    xs = np.array([-30.0, 0.0, 30.0])
    ys = {1: 3.5, 2: 0.0, 3: -3.5}
    lanes = {}
    for lid, y in ys.items():
        left = [LaneNeighbor(2 if lid == 3 else 1, 0, 2, 0, 2)] if lid > 1 else []
        right = [LaneNeighbor(3 if lid == 1 else 2, 0, 2, 0, 2)] if lid < 3 else []
        lanes[lid] = Lane(
            lid,
            LaneType.SURFACE_STREET,
            11.0,
            False,
            np.stack([xs, np.full_like(xs, y)], axis=1).astype(np.float32),
            [],
            [],
            left,
            right,
        )
    m = MapData(lanes=lanes, stop_signs=[], crosswalks={}, driveways={}, road_edges=[], road_lines=[])
    # Right lane -> middle lane -> left lane, parallel between the two changes.
    px = np.linspace(-25.0, -10.0, 31)
    pre = np.stack([px, np.full_like(px, -3.5)], axis=1)
    t1x = np.linspace(-10.0, 0.0, 41)
    t1 = np.stack([t1x, -3.5 + 3.5 * synth._smoothstep((t1x + 10.0) / 10.0)], axis=1)
    midx = np.linspace(0.0, 10.0, 31)[1:]
    mid = np.stack([midx, np.zeros_like(midx)], axis=1)
    t2x = np.linspace(10.0, 20.0, 41)[1:]
    t2 = np.stack([t2x, 3.5 * synth._smoothstep((t2x - 10.0) / 10.0)], axis=1)
    postx = np.linspace(20.0, 30.0, 21)[1:]
    post = np.stack([postx, np.full_like(postx, 3.5)], axis=1)
    route = np.concatenate([pre, t1[1:], mid, t2, post], axis=0)
    b = synth.SceneBuilder(m, scenario_id="two_same_side")
    b.add_agent(route, 8.0, 0.0)
    scn = b.build()
    ctx = _ctx(scn)
    path = lane_path(ctx, 3, follow=ctx.interp.xy[0], back_m=60, ahead_m=60)
    swings = [s for s in heading_swings(ctx, 0, path) if s.side == "left" and s.grew]
    assert len(swings) == 2
    assert swings[0].t_end <= swings[1].t_start + 1
