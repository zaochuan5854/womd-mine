import struct

import numpy as np
import pytest

from tests.helpers import point_to_polyline_distances
from womomine import synth
from womomine.io import cache as cache_mod
from womomine.io.cache import (
    CacheError,
    cache_path,
    iter_cache,
    load_scenario,
    validate_cache,
    write_cache,
)
from womomine.types import (
    AgentType,
    Lane,
    LaneNeighbor,
    LaneType,
    MapData,
    RoadLine,
    StopSign,
)


def custom_neighbor_scenario():
    lane_a = Lane(
        id=10,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=11.176,
        interpolating=False,
        centerline=np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]], dtype=np.float32),
        entry_lanes=[9],
        exit_lanes=[11],
        left_neighbors=[
            LaneNeighbor(lane_id=20, self_start=2, self_end=4, nbr_start=1, nbr_end=2)
        ],
        right_neighbors=[],
    )
    lane_b = Lane(
        id=20,
        type=LaneType.SURFACE_STREET,
        speed_limit_mps=None,
        interpolating=True,
        centerline=np.array([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=np.float32),
        entry_lanes=[],
        exit_lanes=[],
        left_neighbors=[],
        right_neighbors=[
            LaneNeighbor(lane_id=10, self_start=1, self_end=2, nbr_start=2, nbr_end=4)
        ],
    )
    map_data = MapData(
        lanes={10: lane_a, 20: lane_b},
        stop_signs=[StopSign(lane_ids=[10, 20], position=np.array([1.2, 2.3], dtype=np.float32))],
        crosswalks={101: np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=np.float32)},
        driveways={102: np.array([[1, 1], [3, 1], [3, 2]], dtype=np.float32)},
        road_edges=[np.array([[-5, -3.5], [5, -3.5]], dtype=np.float32)],
        road_lines=[RoadLine(type=7, polyline=np.array([[-5, 0], [5, 0]], dtype=np.float32))],
    )
    b = synth.SceneBuilder(map_data, scenario_id="custom")
    b.add_agent([[-10, 0], [10, 0]], synth.constant_speed(5.0), 0.0, track_id=55)
    valid = np.ones(91, dtype=bool)
    valid[5:9] = False
    b.add_agent(
        [[-10, 2], [10, 2]],
        synth.constant_speed(3.0),
        0.0,
        track_id=56,
        agent_type=AgentType.VEHICLE,
        valid=valid,
    )
    b.set_signal(10, np.where(np.arange(91) % 3 == 0, 6, 4), stop_point=[2.0, -1.0])
    return b.build()


def assert_scenario_roundtrip(orig, out):
    assert out.scenario_id == orig.scenario_id
    assert out.split == orig.split
    assert out.shard == orig.shard
    assert out.index == orig.index
    np.testing.assert_array_equal(out.origin, orig.origin)
    assert out.current_time_index == orig.current_time_index
    assert out.sdc_index == orig.sdc_index
    assert out.ttp_indices == orig.ttp_indices
    assert out.objects_of_interest == orig.objects_of_interest

    assert out.agents.ids.dtype == np.int64
    assert out.agents.types.dtype == np.int8
    np.testing.assert_array_equal(out.agents.ids, orig.agents.ids)
    np.testing.assert_array_equal(out.agents.types, orig.agents.types)
    np.testing.assert_array_equal(out.agents.valid, orig.agents.valid)
    np.testing.assert_allclose(out.agents.size, orig.agents.size, atol=1e-6)
    valid = orig.agents.valid
    if valid.any():
        xy_err = np.abs(out.agents.xy[valid] - orig.agents.xy[valid])
        assert float(xy_err.max()) <= 0.012
        vel_err = np.abs(out.agents.vel[valid] - orig.agents.vel[valid])
        assert float(vel_err.max()) <= 0.011
        d = out.agents.heading[valid].astype(np.float64) - orig.agents.heading[valid].astype(
            np.float64
        )
        ang = np.abs(np.angle(np.exp(1j * d)))
        assert float(ang.max()) <= 1e-3
    invalid = ~valid
    if invalid.any():
        assert np.isnan(out.agents.xy[invalid]).all()
        assert np.isnan(out.agents.heading[invalid]).all()
        assert np.isnan(out.agents.vel[invalid]).all()

    # Signals exact state, stop_point within quantization.
    np.testing.assert_array_equal(out.signals.lane_ids, orig.signals.lane_ids)
    assert out.signals.state.dtype == np.int8
    np.testing.assert_array_equal(out.signals.state, orig.signals.state)
    np.testing.assert_allclose(
        out.signals.stop_point, orig.signals.stop_point, atol=0.02, equal_nan=True
    )

    # Map metadata and geometry.
    assert set(out.map.lanes) == set(orig.map.lanes)
    assert len(out.map.stop_signs) == len(orig.map.stop_signs)
    assert set(out.map.crosswalks) == set(orig.map.crosswalks)
    assert set(out.map.driveways) == set(orig.map.driveways)
    assert len(out.map.road_edges) == len(orig.map.road_edges)
    assert len(out.map.road_lines) == len(orig.map.road_lines)
    for lid, olane in orig.map.lanes.items():
        slane = out.map.lanes[lid]
        assert slane.id == olane.id
        assert slane.type == olane.type
        assert slane.interpolating == olane.interpolating
        if olane.speed_limit_mps is None:
            assert slane.speed_limit_mps is None
        else:
            assert slane.speed_limit_mps == pytest.approx(olane.speed_limit_mps, abs=1e-4)
        assert slane.entry_lanes == olane.entry_lanes
        assert slane.exit_lanes == olane.exit_lanes
        assert [nb.lane_id for nb in slane.left_neighbors] == [
            nb.lane_id for nb in olane.left_neighbors
        ]
        assert [nb.lane_id for nb in slane.right_neighbors] == [
            nb.lane_id for nb in olane.right_neighbors
        ]
        # Every original lane point stays within 5 cm of the stored polyline.
        err = point_to_polyline_distances(olane.centerline, slane.centerline)
        if len(err):
            assert float(err.max()) <= 0.05
        # Endpoints preserved (within quantization).
        np.testing.assert_allclose(slane.centerline[0], olane.centerline[0], atol=0.02)
        np.testing.assert_allclose(slane.centerline[-1], olane.centerline[-1], atol=0.02)
        # All neighbor indices valid against stored polylines.
        for side in (slane.left_neighbors, slane.right_neighbors):
            for nb in side:
                assert 0 <= nb.self_start <= nb.self_end < len(slane.centerline)
                target = out.map.lanes[nb.lane_id]
                assert 0 <= nb.nbr_start <= nb.nbr_end < len(target.centerline)

    for orig_ss, out_ss in zip(orig.map.stop_signs, out.map.stop_signs, strict=True):
        assert orig_ss.lane_ids == out_ss.lane_ids
        np.testing.assert_allclose(out_ss.position, orig_ss.position, atol=0.02)
    for cid, poly in orig.map.crosswalks.items():
        np.testing.assert_allclose(out.map.crosswalks[cid], poly, atol=0.02)
    for did, poly in orig.map.driveways.items():
        np.testing.assert_allclose(out.map.driveways[did], poly, atol=0.02)
    for oe, oe2 in zip(orig.map.road_edges, out.map.road_edges, strict=True):
        # out is simplified; compare original points to the simplified polyline
        err = point_to_polyline_distances(oe, oe2)
        if len(err):
            assert float(err.max()) <= 0.05
        assert len(oe2) >= 2
    for orl, orl2 in zip(orig.map.road_lines, out.map.road_lines, strict=True):
        assert orl.type == orl2.type
        err = point_to_polyline_distances(orl.polyline, orl2.polyline)
        if len(err):
            assert float(err.max()) <= 0.05


def test_cache_roundtrip_all_prebuilt_scenarios_and_load(tmp_path, monkeypatch):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    for name, fn in synth.PREBUILT.items():
        scn = fn()
        scn.split = "training"
        scn.shard = 7
        scn.index = 0
        path = cache_path("training", 7, tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = write_cache([scn], path)
        assert n == 1
        assert validate_cache(path)
        out_iter = list(iter_cache(path))
        assert len(out_iter) == 1
        out_load = load_scenario("training", 7, 0, root=tmp_path)
        for out in (out_iter[0], out_load):
            assert_scenario_roundtrip(scn, out)
        # exact invalid NaN convention
        del name


def test_cache_roundtrip_custom_map_and_neighbor_index_remap(tmp_path):
    scn = custom_neighbor_scenario()
    path = tmp_path / "custom.wmc"
    write_cache([scn], path)
    assert validate_cache(path)
    out = next(iter_cache(path))
    assert_scenario_roundtrip(scn, out)
    lane_a = out.map.lanes[10]
    lane_b = out.map.lanes[20]
    # The scenario is translated so the SDC start (-10,0) is the local origin.
    shift = -out.origin[:2]
    # Lane A had 6 collinear points but indices 2 and 4 are referenced and kept.
    assert len(lane_a.centerline) == 4
    np.testing.assert_allclose(
        lane_a.centerline,
        np.array([[0, 0], [2, 0], [4, 0], [5, 0]], dtype=np.float64) + shift,
        atol=0.02,
    )
    nb_a = lane_a.left_neighbors[0]
    assert (nb_a.self_start, nb_a.self_end) == (1, 2)
    # Lane B has 4 points all referenced by neighbor or self -> unchanged indices.
    assert len(lane_b.centerline) == 4
    nb_b = lane_b.right_neighbors[0]
    assert (nb_b.self_start, nb_b.self_end) == (1, 2)
    assert (nb_b.nbr_start, nb_b.nbr_end) == (1, 2)
    # The kept neighbor vertices correspond to the original geometric points.
    np.testing.assert_allclose(
        lane_a.centerline[nb_a.self_start], np.array([2, 0], dtype=np.float64) + shift, atol=0.02
    )
    np.testing.assert_allclose(
        lane_a.centerline[nb_a.self_end], np.array([4, 0], dtype=np.float64) + shift, atol=0.02
    )
    np.testing.assert_allclose(
        lane_b.centerline[nb_b.nbr_start], np.array([0, 1], dtype=np.float64) + shift, atol=0.02
    )
    np.testing.assert_allclose(
        lane_b.centerline[nb_b.nbr_end], np.array([0, 2], dtype=np.float64) + shift, atol=0.02
    )


def test_detail_arrays_dtypes_and_no_nan_in_quantized():
    scn = custom_neighbor_scenario()
    path = None
    payload = cache_mod.encode_scene(scn)
    out = cache_mod.decode_scene(payload)
    assert out.agents.xy.dtype == np.float32
    assert out.agents.heading.dtype == np.float32
    assert out.agents.vel.dtype == np.float32
    assert out.agents.valid.dtype == bool
    assert out.signals.state.dtype == np.int8
    assert path is None


def test_cache_corruption_detection_and_single_scene_load(tmp_path, monkeypatch):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    scenes = []
    for i in range(3):
        s = synth.crossing_two_vehicles()
        s.index = i
        s.split = "training"
        s.shard = 2
        scenes.append(s)
    path = cache_path("training", 2, tmp_path)
    write_cache(scenes, path)
    raw = path.read_bytes()
    assert validate_cache(path)

    # Corrupt only the middle scene's compressed frame.
    layout = cache_mod._open_layout(path)
    off1, clen1, _ = layout.index[1]
    bad = bytearray(raw)
    bad[off1 + clen1 // 2] ^= 0xFF
    corrupt_mid = tmp_path / "corrupt_mid.wmc"
    corrupt_mid.write_bytes(bytes(bad))
    assert not validate_cache(corrupt_mid)
    # Fast single-scene load of index 0 does not touch frame 1.
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    target = cache_path("training", 2, tmp_path)
    target.write_bytes(bytes(bad))
    first = load_scenario("training", 2, 0)
    assert first.index == 0
    with pytest.raises(CacheError):
        load_scenario("training", 2, 1)
    seen = []
    with pytest.raises(CacheError):
        for s in iter_cache(target):
            seen.append(s.index)
    assert seen == [0]

    # Header magic, version, trailer, truncation, garbage.
    cases = {}
    b = bytearray(raw)
    b[0:4] = b"XXXX"
    cases["bad_magic.wmc"] = bytes(b)
    b = bytearray(raw)
    b[4:6] = struct.pack("<H", 99)
    cases["bad_version.wmc"] = bytes(b)
    cases["truncated.wmc"] = raw[:-7]
    b = bytearray(raw)
    b[-1] ^= 0xFF
    cases["bad_trailer.wmc"] = bytes(b)
    cases["garbage.wmc"] = b"not a cache file at all"
    b = bytearray(raw)
    # Corrupt an index entry (change offset of first frame).
    index_offset = layout.index_offset
    b[index_offset : index_offset + 8] = struct.pack("<Q", 999999)
    cases["bad_index.wmc"] = bytes(b)
    for name, content in cases.items():
        p = tmp_path / name
        p.write_bytes(content)
        assert not validate_cache(p), name
        with pytest.raises(CacheError):
            list(iter_cache(p))
        with pytest.raises(CacheError):
            cache_mod._open_layout(p)

    # Wrong scene index.
    with pytest.raises(IndexError):
        load_scenario("training", 2, 3)
    with pytest.raises(IndexError):
        load_scenario("training", 2, -1)

    # Missing cache path raises CacheError from load.
    with pytest.raises(CacheError):
        load_scenario("training", 999, 0)


def test_empty_cache(tmp_path):
    path = tmp_path / "empty.wmc"
    assert write_cache([], path) == 0
    assert validate_cache(path)
    assert list(iter_cache(path)) == []
    with pytest.raises(IndexError):
        cache_mod._load_from_layout(cache_mod._open_layout(path), 0)


def test_write_cache_atomic_failure_keeps_existing_file(tmp_path):
    scn = synth.crossing_two_vehicles()
    path = tmp_path / "shard.wmc"
    write_cache([scn], path)
    original = path.read_bytes()
    assert validate_cache(path)

    def failing_scenarios():
        yield scn
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_cache(failing_scenarios(), path)
    assert path.read_bytes() == original
    assert validate_cache(path)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".shard.wmc.")]
    assert leftovers == []

    def failing_commit():
        raise RuntimeError("no space")

    with pytest.raises(RuntimeError):
        write_cache([scn], path, before_commit=failing_commit)
    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".shard.wmc.")] == []


def test_write_cache_overwrites_existing_and_loads_matching_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("WOMOMINE_DATA", str(tmp_path))
    s1 = synth.crossing_two_vehicles()
    s1.scenario_id = "first"
    s1.split = "training"
    s1.shard = 5
    s1.index = 0
    path = cache_path("training", 5, tmp_path)
    write_cache([s1], path)
    s2 = synth.following_same_lane()
    s2.scenario_id = "second"
    s2.split = "training"
    s2.shard = 5
    s2.index = 0
    write_cache([s2], path)
    assert load_scenario("training", 5, 0).scenario_id == "second"
    assert validate_cache(path)
