from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.helpers import point_to_polyline_distances
from womomine.io import cache as cache_mod
from womomine.io.cache import cache_path, iter_cache, load_scenario, validate_cache
from womomine.io.womd import iter_scenarios

pytestmark = pytest.mark.data

DEFAULT_DATA = Path("/home/user/projects/womo_mine/data")


def find_raw(split: str, shard: int, total: int) -> Path:
    name = f"{split}.tfrecord-{shard:05d}-of-{total:05d}"
    candidates = [
        cache_mod.data_root() / "raw" / split / name,
        DEFAULT_DATA / "raw" / split / name,
        Path("/mnt/nas_ro") / split / name,
    ]
    for path in candidates:
        if path.exists():
            return path
    pytest.skip(f"raw data not available: {name}")


def test_training_00100_reference_counts():
    path = find_raw("training", 100, 1000)
    scenes = 0
    lanes = 0
    state_counts: dict[int, int] = {}
    for scn in iter_scenarios(path, "training", 100):
        scenes += 1
        lanes += len(scn.map.lanes)
        assert scn.agents.xy.shape[1] == 91
        assert scn.agents.vel.shape[1] == 91
        if scn.signals.state.size:
            vals, counts = np.unique(scn.signals.state, return_counts=True)
            for v, c in zip(vals.tolist(), counts.tolist(), strict=True):
                state_counts[int(v)] = state_counts.get(int(v), 0) + int(c)
    assert scenes == 515
    assert lanes == 111146
    # Reference values from the task description (WOMD v1.3.1).
    assert state_counts.get(0, 0) == 67379  # UNKNOWN
    assert state_counts.get(4, 0) == 106421  # STOP
    assert state_counts.get(6, 0) == 63175  # GO
    assert state_counts.get(3, 0) == 8875  # ARROW_GO
    # Other recorded states observed in the same shard.
    assert state_counts.get(1, 0) == 39697  # ARROW_STOP
    assert state_counts.get(2, 0) == 2254  # ARROW_CAUTION
    assert state_counts.get(5, 0) == 3866  # CAUTION
    assert state_counts.get(7, 0) == 329  # FLASHING_STOP


def test_validation_00060_parses_and_ooi_are_track_ids():
    path = find_raw("validation", 60, 150)
    scenes = 0
    lanes = 0
    ooi_total = 0
    for scn in iter_scenarios(path, "validation", 60):
        scenes += 1
        lanes += len(scn.map.lanes)
        ids = set(int(v) for v in scn.agents.ids)
        for oid in scn.objects_of_interest:
            assert oid in ids
            ooi_total += 1
        assert scn.signals.state.shape == (len(scn.signals.lane_ids), 91)
    assert scenes == 286
    assert lanes == 62532
    assert ooi_total > 0


def test_built_cache_scale_speed_and_roundtrip_training_00100():
    raw_path = find_raw("training", 100, 1000)
    cache_file = cache_path("training", 100)
    if not cache_file.exists():
        pytest.skip("cache not built for training shard 00100")
    assert validate_cache(cache_file)
    size = cache_file.stat().st_size
    count = 515
    assert size / count <= 80 * 1024, f"avg {size / count} bytes/scene > 80 KiB"
    # Random-access single-scene load time (from cache, no raw file access).
    indices = [0, 50, 100, 200, 300, 400, 500, 514]
    timings = []
    for idx in indices:
        import time

        t0 = time.perf_counter()
        scn = load_scenario("training", 100, idx)
        timings.append(time.perf_counter() - t0)
        assert scn.split == "training" and scn.shard == 100 and scn.index == idx
    assert float(np.median(timings)) < 0.05
    assert len(list(iter_cache(cache_file))) == count

    # Raw scenario 0 vs cached scenario 0: quantization/simplification tolerances
    # and neighbor indices consistent.
    raw0 = next(iter_scenarios(raw_path, "training", 100))
    cached0 = load_scenario("training", 100, 0)
    assert cached0.scenario_id == raw0.scenario_id
    np.testing.assert_array_equal(cached0.agents.ids, raw0.agents.ids)
    np.testing.assert_array_equal(cached0.agents.valid, raw0.agents.valid)
    valid = raw0.agents.valid
    np.testing.assert_allclose(
        cached0.agents.xy[valid], raw0.agents.xy[valid], atol=0.03
    )
    np.testing.assert_allclose(
        cached0.agents.vel[valid], raw0.agents.vel[valid], atol=0.02
    )
    d = cached0.agents.heading[valid] - raw0.agents.heading[valid]
    assert float(np.max(np.abs(np.angle(np.exp(1j * d))))) < 1e-3
    assert set(cached0.map.lanes) == set(raw0.map.lanes)
    for lid, raw_lane in raw0.map.lanes.items():
        cached_lane = cached0.map.lanes[lid]
        err = point_to_polyline_distances(raw_lane.centerline, cached_lane.centerline)
        if len(err):
            assert float(err.max()) <= 0.05
        for side in (cached_lane.left_neighbors, cached_lane.right_neighbors):
            for nb in side:
                assert 0 <= nb.self_start <= nb.self_end < len(cached_lane.centerline)
                assert nb.lane_id in cached0.map.lanes
                target = cached0.map.lanes[nb.lane_id]
                assert 0 <= nb.nbr_start <= nb.nbr_end < len(target.centerline)


def test_built_cache_validation_00060_if_present():
    cache_file = cache_path("validation", 60)
    if not cache_file.exists():
        pytest.skip("cache not built for validation shard 00060")
    assert validate_cache(cache_file)
    assert cache_file.stat().st_size / 286 <= 80 * 1024
    scn = load_scenario("validation", 60, 0)
    assert scn.split == "validation" and scn.shard == 60 and scn.index == 0
