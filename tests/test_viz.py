from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.text import Text

from womomine import synth, viz

FORBIDDEN_EN = [
    "yielded",
    "went_first",
    "aborted",
    "unresolved",
    "yield_evidence",
    "outcome",
    "event_id",
    "signal_control",
    "protected",
    "permissive",
    "ambiguous",
    "also_matches",
    "d1_tag",
    "event",
    "yield",
]
FORBIDDEN_IDS = ["a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "c1", "c2", "c3", "d1"]
FORBIDDEN_JA = ["譲", "検出", "イベント", "先に通", "優先"]


def assert_no_conclusion_words(text: str) -> None:
    low = text.lower()
    for word in FORBIDDEN_EN:
        assert not re.search(rf"(?<![a-z0-9_]){re.escape(word)}(?![a-z0-9_])", low), word
    for token in FORBIDDEN_IDS:
        assert not re.search(rf"(?<![a-z0-9_]){token}(?![a-z0-9_])", low), token
    for word in FORBIDDEN_JA:
        assert word not in text, word


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def figure_texts(fig) -> list[str]:
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def signal_scenario() -> object:
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="signals_scene")
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0, track_id=10)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(5.0), 0.0, track_id=11)
    states = np.full(91, 6, dtype=np.int8)
    states[10:20] = -1
    states[20:30] = 0
    states[30:] = 4
    b.set_signal(1, states, stop_point=[-5.0, -synth.OFFSET])
    return b.build()


def invalid_scenario() -> object:
    b = synth.SceneBuilder(synth.build_cross_intersection_map(), scenario_id="invalid_gap")
    valid0 = np.ones(91, dtype=bool)
    valid0[10:20] = False
    valid1 = np.ones(91, dtype=bool)
    valid1[18] = False
    b.add_agent(
        synth.route(0, "straight"), synth.constant_speed(6.0), 0.0, track_id=1, valid=valid0
    )
    b.add_agent(
        synth.route(1, "straight"), synth.constant_speed(5.0), 0.0, track_id=2, valid=valid1
    )
    return b.build()


def test_subject_frame_transforms_rotation_and_left_right():
    center = np.array([10.0, -5.0])
    # Heading east (0 rad): forward is +v (up), subject's left is -u (left).
    pts = np.array(
        [
            center + [1.0, 0.0],  # ahead
            center + [0.0, 1.0],  # subject's left (north)
            center + [0.0, -1.0],  # subject's right (south)
        ]
    )
    panel = viz.world_to_panel_frame(pts, center, 0.0)
    np.testing.assert_allclose(panel[0], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(panel[1], [-1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(panel[2], [1.0, 0.0], atol=1e-12)

    # Heading north (pi/2): forward is +v, left (west) is -u, right (east) is +u.
    pts_n = np.array(
        [
            center + [0.0, 1.0],
            center + [-1.0, 0.0],
            center + [1.0, 0.0],
        ]
    )
    panel_n = viz.world_to_panel_frame(pts_n, center, np.pi / 2.0)
    np.testing.assert_allclose(panel_n[0], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(panel_n[1], [-1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(panel_n[2], [1.0, 0.0], atol=1e-12)

    # Inverse round-trip and orientation-preserving rotation (det +1).
    rng = np.random.default_rng(0)
    for heading in (0.0, 0.7, np.pi / 2.0, -2.1):
        pts = rng.normal(size=(5, 2)) * 20.0 + center
        back = viz.panel_to_world_frame(
            viz.world_to_panel_frame(pts, center, heading), center, heading
        )
        np.testing.assert_allclose(back, pts, atol=1e-10)

    # Description frame: +x = initial forward, +y = left (CCW).
    center_d = np.array([10.0, -5.0])
    desc = viz.world_to_describe_frame(
        np.array([center_d + [0.0, 2.0], center_d + [-2.0, 0.0]]), center_d, np.pi / 2.0
    )
    np.testing.assert_allclose(desc[0], [2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(desc[1], [0.0, 2.0], atol=1e-12)


def test_signal_state_shape_and_color_mapping():
    kinds = {}
    markers = {}
    labels = {}
    for state in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8):
        glyph = viz.signal_glyph(state)
        kinds[state] = glyph.kind
        markers[state] = glyph.marker
        labels[state] = glyph.label
        assert isinstance(glyph, viz.SignalGlyph)
    assert {kinds[1], kinds[2], kinds[3]} == {"arrow"}
    assert {kinds[4], kinds[5], kinds[6]} == {"circle"}
    assert {kinds[7], kinds[8]} == {"flashing"}
    assert kinds[0] == "unknown"
    assert kinds[-1] == "none"
    # Four requested categories are distinct by marker shape.
    assert len({markers[4], markers[1], markers[0], markers[-1]}) == 4
    assert markers[4] == "o" and markers[1] == ">" and markers[0] == "x" and markers[-1] == "s"
    # Colour classes: stop=red, caution=amber, go=green.
    assert viz.signal_glyph(4).facecolor == viz.signal_glyph(1).facecolor
    assert viz.signal_glyph(4).facecolor != viz.signal_glyph(5).facecolor
    assert viz.signal_glyph(5).facecolor == viz.signal_glyph(2).facecolor
    assert viz.signal_glyph(6).facecolor == viz.signal_glyph(3).facecolor
    assert viz.signal_glyph(7).edgecolor == viz.signal_glyph(4).facecolor
    assert viz.signal_glyph(8).edgecolor == viz.signal_glyph(5).facecolor
    assert len(set(labels.values())) == 10
    # Unknown values do not crash.
    assert viz.signal_glyph(99).kind == "unknown"


def test_render_creates_png_with_dimensions_and_ascii_only_text(tmp_path):
    scn = synth.crossing_two_vehicles()
    out = tmp_path / "case.png"
    path = viz.render_case(scn, 0, out_path=out)
    assert path == out and path.exists() and path.stat().st_size > 10_000
    assert png_size(path) == (1600, 1300)

    custom = viz.VizStyle(figsize=(8.0, 6.0), dpi=80, half_range_m=25.0)
    out2 = tmp_path / "small.png"
    viz.render_case(scn, 0, out_path=out2, style=custom, panel_times=[0, 10, 20, 30, 40, 50])
    assert png_size(out2) == (640, 480)
    assert out2.stat().st_size > 5_000

    fig, info = viz.build_render_figure(scn, 0)
    texts = figure_texts(fig)
    assert texts
    assert all(text.isascii() for text in texts)
    joined = "\n".join(texts)
    assert_no_conclusion_words(joined)
    assert "Subject" in joined and "Time (s)" in joined
    assert info["subject"] == 0 and info["opponents"] == [1]
    assert info["panel_steps"] == [0, 15, 30, 40, 65, 90]
    assert info["frame"] == "fixed"
    assert "fixed frame" in joined
    # Legend includes every signal state label.
    for state in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8):
        assert viz.signal_glyph(state).label in joined


def test_invalid_times_not_drawn_and_reported(tmp_path):
    scn = invalid_scenario()
    style = viz.VizStyle()
    fig, info = viz.build_render_figure(
        scn, 0, style=style, panel_times=[0, 18, 36, 54, 72, 90]
    )
    # Panel step 18: both subject and opponent are invalid.
    panel = info["panels"][1]
    assert panel["step"] == 18
    assert panel["subject_valid"] is False
    for agent_info in panel["agents"]:
        if agent_info["index"] in (0, 1):
            assert agent_info["box"] is False
    # Valid panel 0 draws boxes for both.
    panel0 = {a["index"]: a for a in info["panels"][0]["agents"]}
    assert panel0[0]["box"] is True
    assert panel0[1]["box"] is True
    assert panel0[0]["past_points"] == 1  # only step 0 in the past window
    assert panel0[0]["future_points"] > 0  # future invalid gap is masked as NaN
    # Body distance is NaN at invalid steps.
    assert np.isnan(viz.body_distance_at(scn, 0, 1, 18))
    assert np.isnan(viz.body_distance_at(scn, 0, 1, 15))
    assert np.isfinite(viz.body_distance_at(scn, 0, 1, 30))

    out = tmp_path / "invalid.png"
    viz.render_case(scn, 0, out_path=out, panel_times=[0, 18, 36, 54, 72, 90])
    assert out.exists()

    text = viz.describe_case(scn, 0)
    assert "無効区間" in text
    # t=1.0 s (step 10) is invalid for the subject; row is all dashes.
    assert "|1.0|—|—|—|—|" in text
    assert "|0.0|6.00|" in text
    assert "|3.0|6.00|" in text or "|3.0|6.0" in text
    assert_no_conclusion_words(text)


def test_describe_signal_states_and_map_facts():
    scn = signal_scenario()
    # Check analytic distance at t=0 for the two perpendicular vehicles.
    text = viz.describe_case(scn, 0)
    assert "青の丸" in text
    assert "記録なし" in text
    assert "不明" in text
    assert "赤の丸" in text
    assert "停止標識" in text
    # lane 1 has three exit lanes in the synthetic cross map -> branching fact
    assert "分岐あり" in text
    assert "横断歩道" in text
    assert_no_conclusion_words(text)


def test_describe_crossing_numbers_match_analytic_solution():
    scn = synth.crossing_two_vehicles()
    text = viz.describe_case(scn, 0, opponents=[1])
    # Subject and opponent start geometry in the description frame.
    assert "|0.0|8.00|" in text
    assert "|0.0|+31.75|-28.25|9.00|37.98|+90.0|" in text
    # At t=3.5 s both boxes are nearly touching: analytic gap 0.552 m.
    assert "|3.5|+3.75|+3.25|9.00|0.55|+90.0|" in text
    # Intersection exactly at local (31.75, 0) with analytic arrival times.
    assert "(x,y)=(31.75,0.00) m" in text
    assert "主体到着 3.97 s" in text
    assert "相手到着 3.14 s" in text
    assert_no_conclusion_words(text)


def test_describe_left_turn_and_following_numbers():
    scn = synth.left_turn_waits_for_oncoming()
    text = viz.describe_case(scn, 0, opponents=[1])
    # Subject is stopped at the stop line at t=3.0 and 3.5 s.
    assert "|3.0|0.00|" in text
    assert "|3.5|0.00|" in text
    # Constant acceleration phase 2 m/s^2 reaches 1.60 m/s at t=5.0 s.
    assert "|5.0|1.60|" in text
    # Left turn ends at +90 deg cumulative heading change.
    assert "|9.0|6.00|" in text
    assert "|90.0|" in text
    # Conflict point in the observed polyline is within one 0.1 s sample of the
    # analytic arc/lane intersection (x=14.916, y=3.50); arrival times match.
    m = re.search(r"\(x,y\)=\(([-+0-9.]+),([-+0-9.]+)\) m", text)
    assert m is not None
    assert float(m.group(1)) == pytest.approx(14.916, abs=0.08)
    assert float(m.group(2)) == pytest.approx(3.50, abs=0.02)
    assert "主体到着 6.88 s" in text
    assert "相手到着 3.64 s" in text
    assert_no_conclusion_words(text)

    scn2 = synth.following_same_lane()
    text2 = viz.describe_case(scn2, 0, opponents=[1])
    # Opponent starts 15 m ahead, 7 m/s; at t=4.0 gap is 11 m, body gap 6.5 m.
    assert "|0.0|+15.00|+0.00|7.00|10.50|+0.0|" in text2
    assert "|4.0|+11.00|+0.00|7.00|6.50|+0.0|" in text2
    assert "|8.0|+7.00|+0.00|7.00|2.50|+0.0|" in text2
    assert_no_conclusion_words(text2)


def test_describe_all_synthetic_scenes_length_and_no_conclusions():
    for name, factory in synth.PREBUILT.items():
        scn = factory()
        text = viz.describe_case(scn, 0)
        assert 2000 <= len(text) <= 4500, (name, len(text))
        assert_no_conclusion_words(text)
        fig, info = viz.build_render_figure(scn, 0)
        assert info["subject"] == 0
        joined = "\n".join(figure_texts(fig))
        assert joined.isascii()
        assert_no_conclusion_words(joined)
        # Only subject + resolved opponents are numbered in panel metadata.
        assert len(info["opponents"]) <= 2
        allowed = {0, *info["opponents"]}
        for p in info["panels"]:
            boxes = [a["index"] for a in p["agents"] if a["box"]]
            assert set(boxes) <= allowed
            if p["subject_valid"]:
                assert 0 in boxes


def test_resolve_opponents_neutral_and_explicit():
    scn = synth.crossing_two_vehicles()
    assert viz.resolve_opponents(scn, 0) == [1]
    assert viz.resolve_opponents(scn, 0, [1, 1]) == [1]
    assert viz.resolve_opponents(scn, 0, [1], t_range=(0, 10)) == [1]
    with pytest.raises(ValueError):
        viz.resolve_opponents(scn, 0, [0])
    with pytest.raises(ValueError):
        viz.resolve_opponents(scn, 99)
    with pytest.raises(ValueError):
        viz.render_case(scn, 0, t_range=(50, 10))
    with pytest.raises(ValueError):
        viz.render_case(scn, 0, panel_times=[0, 1, 2, 3, 4, 5, 6])


def test_describe_auto_opponents_and_t_range_consistency():
    scn = synth.crossing_two_vehicles()
    text = viz.describe_case(scn, 0, t_range=(10, 60))
    assert "ステップ10〜60" in text
    # First sample row is t=1.0 s.
    assert "|1.0|8.00|" in text
    layout = viz.describe_case(scn, 0, opponents=[1], t_range=(10, 60))
    assert "相手1" in layout
    assert_no_conclusion_words(text)


def test_review_sheet_writes_opaque_ids_and_offline_html(tmp_path):
    cases = [
        viz.ReviewCase(synth.crossing_two_vehicles(), 0, label="yielded_A1_left"),
        viz.ReviewCase(synth.left_turn_waits_for_oncoming(), 0, opponents=(1,), label="went_first"),
        {"scenario": synth.following_same_lane(), "subject": 0, "label": "aborted_unresolved"},
    ]
    index = viz.review_sheet(cases, tmp_path, id_salt="test-salt")
    assert index == tmp_path / "index.html"
    html = index.read_text(encoding="utf-8")
    pngs = sorted(tmp_path.glob("case_*.png"))
    txts = sorted(tmp_path.glob("case_*.txt"))
    assert len(pngs) == 3 and len(txts) == 3
    assert set(p.stem for p in pngs) == set(p.stem for p in txts)
    for png in pngs:
        opaque = png.stem.removeprefix("case_")
        assert re.fullmatch(r"[0-9a-f]{10}", opaque)
        assert png.stat().st_size > 10_000
        txt = (tmp_path / f"{png.stem}.txt").read_text(encoding="utf-8")
        assert 2000 <= len(txt) <= 4500
        assert png.name in html
        assert f"{png.stem}.txt" in html
    for needle in ("http://", "https://", "//cdn", "yielded", "went_first", "aborted"):
        assert needle not in html.lower()
    for label in ("yielded_A1_left", "went_first", "aborted_unresolved"):
        assert label not in html
    for png in pngs:
        assert "yield" not in png.name and "wer" not in png.name


def test_fixed_frame_shared_range_and_subject_frame_option():
    scn = synth.left_turn_waits_for_oncoming()
    fig, info = viz.build_render_figure(scn, 0, opponents=[1])
    assert info["frame"] == "fixed"
    assert 20.0 <= info["half_range_m"] <= 50.0
    assert info["panned"] is False
    centers = {tuple(round(v, 6) for v in p["center"]) for p in info["panels"]}
    headings = {round(p["heading"], 8) for p in info["panels"]}
    halves = {round(p["half_range_m"], 6) for p in info["panels"]}
    assert len(centers) == 1 and len(headings) == 1 and len(halves) == 1
    assert "fixed frame" in "\n".join(figure_texts(fig))
    assert_no_conclusion_words("\n".join(figure_texts(fig)))

    fig_s, info_s = viz.build_render_figure(
        scn, 0, opponents=[1], frame="subject"
    )
    assert info_s["frame"] == "subject"
    headings_s = {round(p["heading"], 4) for p in info_s["panels"]}
    centers_s = {tuple(round(v, 3) for v in p["center"]) for p in info_s["panels"]}
    assert len(headings_s) > 1  # per-panel subject rotation remains available
    assert len(centers_s) > 1
    assert "subject-centred" in "\n".join(figure_texts(fig_s))

    with pytest.raises(ValueError):
        viz.build_render_figure(scn, 0, frame="unknown")


def test_fixed_frame_pans_without_rotating_for_high_speed():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(), scenario_id="high_speed_pan"
    )
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(30.0), 0.0, track_id=1)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(9.0), 0.0, track_id=2)
    scn = b.build()
    style = viz.VizStyle()
    fig, info = viz.build_render_figure(scn, 0, opponents=[1], style=style)
    assert info["panned"] is True
    assert info["half_range_m"] == style.fixed_max_half_range_m
    headings = {round(p["heading"], 8) for p in info["panels"]}
    assert len(headings) == 1
    centers = [tuple(round(v, 3) for v in p["center"]) for p in info["panels"]]
    assert len(set(centers)) > 1
    # Panning translates to the subject position at each panel step without
    # rotating the map frame.
    step = info["panel_steps"][1]
    np.testing.assert_allclose(
        info["panels"][1]["center"], scn.agents.xy[0, step], atol=1e-4
    )
    assert "pan with subject" in "\n".join(figure_texts(fig))


def test_default_panels_include_around_closest_approach_and_keep_explicit():
    scn = synth.crossing_two_vehicles()
    tm = viz._closest_approach_step(scn, 0, 1, 0, 90)
    assert tm is not None
    before = max(0, tm - 5)
    after = min(90, tm + 5)
    fig, info = viz.build_render_figure(scn, 0, opponents=[1])
    steps = info["panel_steps"]
    assert len(steps) == 6
    assert 0 in steps and 90 in steps
    assert before in steps and after in steps
    assert steps == sorted(set(steps))
    # Explicit panel_times are passed through unchanged.
    fig2, info2 = viz.build_render_figure(
        scn, 0, opponents=[1], panel_times=[10, 20, 30]
    )
    assert info2["panel_steps"] == [10, 20, 30]


def signal_lanes_scenario() -> object:
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(), scenario_id="signal_lanes_scene"
    )
    # Subject turns left: entry lane 1 -> left connector 9 -> outgoing 17.
    b.add_agent(synth.route(0, "left"), synth.constant_speed(6.0), 16.0, track_id=10)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(5.0), 0.0, track_id=11)
    go = np.full(91, 6, dtype=np.int8)
    arrow_go = np.full(91, 3, dtype=np.int8)
    stop = np.full(91, 4, dtype=np.int8)
    b.set_signal(1, go, stop_point=[-5.0, -synth.OFFSET])
    b.set_signal(9, arrow_go, stop_point=[-5.0, -synth.OFFSET])
    b.set_signal(5, stop, stop_point=[-5.0, -synth.OFFSET])
    # Northbound approach lane 2: traffic from the subject's right.
    b.set_signal(2, stop, stop_point=[synth.OFFSET, -5.0])
    return b.build()


def test_describe_signal_uses_entry_and_traversed_connector_only():
    scn = signal_lanes_scenario()
    text = viz.describe_case(scn, 0, opponents=[1])
    assert "進入レーンID 1" in text
    assert "接続レーンID 9" in text
    assert "接続レーンID 5" not in text
    assert "青の丸" in text and "青の矢印" in text
    # Nearby northbound approach is grouped by direction and stop point.
    assert "右から" in text
    assert "レーンID [2]" in text
    assert_no_conclusion_words(text)

    # A supplied LaneTrack overrides the geometric fallback selection.
    track = SimpleNamespace(
        sequence=[(1, 0, 20), (13, 20, 45), (18, 45, 90)],
        lane_id=np.concatenate(
            [
                np.full(20, 1, dtype=np.int64),
                np.full(25, 13, dtype=np.int64),
                np.full(46, 18, dtype=np.int64),
            ]
        ),
    )
    text_track = viz.describe_case(
        scn, 0, opponents=[1], lane_track=track
    )
    assert "進入レーンID 1" in text_track
    assert "接続レーンID 13" in text_track
    assert "LaneTrack" in text_track
    assert_no_conclusion_words(text_track)


def test_describe_signal_view_labels_recorded_and_imputed(tmp_path):
    from womomine.signals import SignalView

    scn = signal_scenario()
    imputed = {"signals_scene": {1: np.full(91, 6, dtype=np.int8)}}
    view = SignalView(scn, imputed)
    text = viz.describe_case(scn, 0, signal_view=view)
    assert "記録" in text
    assert "補正（矢印と丸の区別は不可）" in text
    assert "［記録］" in text and "［補正］" in text
    assert_no_conclusion_words(text)
    fig, _ = viz.build_render_figure(scn, 0, signal_view=view)
    joined = "\n".join(figure_texts(fig))
    assert joined.isascii()
    assert "imputed" in joined
    assert_no_conclusion_words(joined)
    out = tmp_path / "signal_view.png"
    viz.render_case(scn, 0, out_path=out, signal_view=view)
    assert out.exists() and out.stat().st_size > 10_000


def test_describe_stop_intervals_forward_features_and_lead_vehicle():
    scn = synth.left_turn_waits_for_oncoming()
    text = viz.describe_case(scn, 0, opponents=[1])
    assert "停止区間" in text
    assert "停止位置（説明座標）" in text
    assert ("横断歩道ID" in text) or ("信号停止点" in text) or ("停止標識" in text)
    assert "最寄り前方の横断歩道・停止点" in text
    assert "すぐ前の車: なし" in text
    assert_no_conclusion_words(text)

    # Subject stops behind a stopped lead vehicle.
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(), scenario_id="stop_with_lead"
    )
    b.add_agent(
        synth.route(0, "straight"), synth.stop_and_wait(6.0, 2.0), 0.0, track_id=1
    )
    b.add_agent(
        synth.route(0, "straight"), synth.constant_speed(0.0), 15.0, track_id=2
    )
    scn_lead = b.build()
    text_lead = viz.describe_case(scn_lead, 0, opponents=[1])
    assert "停止区間" in text_lead
    assert "すぐ前の車: あり" in text_lead
    assert "ID 2" in text_lead
    assert_no_conclusion_words(text_lead)


def test_resolve_opponents_prioritises_crossing_over_stopped_parallel():
    b = synth.SceneBuilder(
        synth.build_cross_intersection_map(), scenario_id="opponent_ranking"
    )
    b.add_agent(synth.route(0, "straight"), synth.constant_speed(8.0), 0.0, track_id=1)
    b.add_agent(synth.route(1, "straight"), synth.constant_speed(9.0), 0.0, track_id=2)
    # Stopped car in the adjacent opposing lane, closest throughout the period.
    b.add_agent(synth.route(2, "straight"), synth.constant_speed(0.0), 30.0, track_id=3)
    scn = b.build()
    assert viz.resolve_opponents(scn, 0, max_auto=1) == [1]
    assert 2 in viz.resolve_opponents(scn, 0, max_auto=2)
    # Longest description remains within the hard character bound.
    text = viz.describe_case(scn, 0)
    assert len(text) <= 4500


def test_render_safe_in_two_concurrent_processes(tmp_path):
    script = (
        "import sys\n"
        "from womomine import synth, viz\n"
        "name, out = sys.argv[1], sys.argv[2]\n"
        "scn = synth.PREBUILT[name]()\n"
        "viz.render_case(scn, 0, out_path=out)\n"
    )
    out_a = tmp_path / "a.png"
    out_b = tmp_path / "b.png"
    procs = [
        subprocess.Popen([sys.executable, "-c", script, "crossing_two_vehicles", str(out_a)]),
        subprocess.Popen([sys.executable, "-c", script, "left_turn_waits_for_oncoming", str(out_b)]),
    ]
    for proc in procs:
        assert proc.wait(timeout=60) == 0
    assert png_size(out_a) == (1600, 1300)
    assert png_size(out_b) == (1600, 1300)
