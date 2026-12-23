import struct

import numpy as np
import pytest

from tests.helpers import make_proto_scenario, masked_crc32c, write_tfrecord
from womomine.io.womd import (
    TFRecordError,
    WomdFormatError,
    iter_scenarios,
    iter_tfrecord_bytes,
)
from womomine.types import AgentType, LaneType


def write_raw_record(fh, payload: bytes, *, length_override: int | None = None) -> None:
    length = struct.pack("<Q", len(payload) if length_override is None else length_override)
    fh.write(length)
    fh.write(struct.pack("<I", masked_crc32c(length)))
    fh.write(payload)
    fh.write(struct.pack("<I", masked_crc32c(payload)))


def test_iter_scenarios_parses_fields_and_translates_to_sdc_origin(tmp_path):
    proto = make_proto_scenario(scenario_id="abc", current_time_index=10)
    path = tmp_path / "training.tfrecord-00001-of-00010"
    write_tfrecord(path, [proto.SerializeToString()])

    scenarios = list(iter_scenarios(path, "training", 1))
    assert len(scenarios) == 1
    scn = scenarios[0]
    assert scn.scenario_id == "abc"
    assert scn.split == "training"
    assert scn.shard == 1
    assert scn.index == 0
    np.testing.assert_allclose(scn.origin, [5.0, 0.0, 0.0])
    assert scn.current_time_index == 10
    assert scn.sdc_index == 0
    assert scn.ttp_indices == [1]
    assert scn.objects_of_interest == [100]

    # Agents translated by origin only, no rotation.
    assert scn.agents.ids.tolist() == [100, 101]
    assert scn.agents.types.tolist() == [AgentType.VEHICLE, AgentType.VEHICLE]
    assert scn.agents.valid.all()
    np.testing.assert_allclose(scn.agents.xy[0, 0], [-5.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(scn.agents.xy[1, 0], [5.0, 2.0], atol=1e-5)
    np.testing.assert_allclose(scn.agents.xy[1, 10], [9.9, 2.0], atol=1e-5)
    np.testing.assert_allclose(scn.agents.heading[1], 0.1, atol=1e-6)
    np.testing.assert_allclose(scn.agents.vel[1, 0], [4.9, 0.0], atol=1e-6)
    np.testing.assert_allclose(scn.agents.size[0], [4.5, 1.9])
    assert scn.agents.xy.shape == (2, 91, 2)
    assert scn.agents.vel.shape == (2, 91, 2)
    assert scn.agents.heading.shape == (2, 91)

    # Map features translated and converted.
    lane10 = scn.map.lanes[10]
    assert lane10.type == LaneType.SURFACE_STREET
    assert lane10.speed_limit_mps == pytest.approx(30.0 * 0.44704)
    assert lane10.interpolating is False
    np.testing.assert_allclose(lane10.centerline, [[-5, 0], [5, 0], [15, 0]])
    assert lane10.entry_lanes == [9]
    assert lane10.exit_lanes == [11]
    assert len(lane10.left_neighbors) == 1
    nb = lane10.left_neighbors[0]
    assert (nb.lane_id, nb.self_start, nb.self_end, nb.nbr_start, nb.nbr_end) == (20, 0, 2, 0, 1)
    lane20 = scn.map.lanes[20]
    assert lane20.speed_limit_mps == pytest.approx(25.0 * 0.44704)
    np.testing.assert_allclose(lane20.centerline, [[-5, 3.5], [15, 3.5]])
    assert (lane20.right_neighbors[0].self_start, lane20.right_neighbors[0].self_end) == (0, 1)
    assert (lane20.right_neighbors[0].nbr_start, lane20.right_neighbors[0].nbr_end) == (0, 2)

    assert len(scn.map.road_edges) == 1
    np.testing.assert_allclose(scn.map.road_edges[0], [[-5, -3.5], [15, -3.5]])
    assert len(scn.map.road_lines) == 1
    assert scn.map.road_lines[0].type == 6  # TYPE_SOLID_SINGLE_YELLOW
    np.testing.assert_allclose(scn.map.road_lines[0].polyline, [[-5, 0], [15, 0]])
    assert set(scn.map.crosswalks) == {32}
    np.testing.assert_allclose(scn.map.crosswalks[32][0], [-5, 0])
    assert set(scn.map.driveways) == {33}
    assert len(scn.map.stop_signs) == 1
    assert scn.map.stop_signs[0].lane_ids == [10]
    np.testing.assert_allclose(scn.map.stop_signs[0].position, [0.0, -1.0])

    # Signals: union of recorded lanes, -1 for missing record at t=3.
    assert scn.signals.lane_ids.tolist() == [10]
    assert scn.signals.state.shape == (1, 91)
    assert scn.signals.state[0, 0] == 6  # GO
    assert scn.signals.state[0, 1] == 4  # STOP
    assert scn.signals.state[0, 3] == -1
    assert scn.signals.state[0, 2] == 6
    np.testing.assert_allclose(scn.signals.stop_point[0], [-3.0, -1.0])


def test_decode_ignores_unknown_lidar_camera_like_fields(tmp_path):
    # Append unknown varint/length-delimited fields at top level (wire tags 12,13)
    # to ensure protobuf skips them as unknown.
    proto = make_proto_scenario(scenario_id="unknown")
    payload = proto.SerializeToString()
    # field 12 length-delimited: tag=(12<<3)|2 = 98 (0x62)
    payload += bytes([0x62, 5]) + b"\x01\x02\x03\x04\x05"
    path = tmp_path / "x.tfrecord"
    write_tfrecord(path, [payload])
    scn = next(iter_scenarios(path, "training", 0))
    assert scn.scenario_id == "unknown"


def test_invalid_agent_states_become_nan_and_size_medians(tmp_path):
    proto = make_proto_scenario(with_map=False)
    # Invalidate steps 0..2 of track 1 with different valid lengths/widths.
    track = proto.tracks[1]
    track.states[0].valid = False
    track.states[1].valid = False
    track.states[2].valid = False
    for t in range(91):
        if t < 3:
            track.states[t].length = 100.0
            track.states[t].width = 100.0
        else:
            track.states[t].length = 5.0
            track.states[t].width = 2.0
    path = tmp_path / "x.tfrecord"
    write_tfrecord(path, [proto.SerializeToString()])
    scn = next(iter_scenarios(path, "training", 0))
    assert not scn.agents.valid[1, 0]
    assert np.isnan(scn.agents.xy[1, 0]).all()
    assert np.isnan(scn.agents.heading[1, 0])
    assert np.isnan(scn.agents.vel[1, 0]).all()
    np.testing.assert_allclose(scn.agents.size[1], [5.0, 2.0])


def test_tfrecord_reader_validates_crc_and_truncation(tmp_path):
    payload1 = make_proto_scenario(scenario_id="one", with_map=False).SerializeToString()
    payload2 = make_proto_scenario(scenario_id="two", with_map=False).SerializeToString()

    good = tmp_path / "good.tfrecord"
    write_tfrecord(good, [payload1, payload2])
    assert len(list(iter_tfrecord_bytes(good))) == 2

    # Truncated second record (partial length header).
    trunc = tmp_path / "trunc.tfrecord"
    trunc.write_bytes(good.read_bytes()[:-10])
    with pytest.raises(TFRecordError):
        list(iter_tfrecord_bytes(trunc))
    scen_iter = iter_scenarios(trunc, "training", 0)
    assert next(scen_iter).scenario_id == "one"
    with pytest.raises(TFRecordError):
        next(scen_iter)

    # Truncated length header itself.
    tiny = tmp_path / "tiny.tfrecord"
    tiny.write_bytes(b"\x01\x02\x03")
    with pytest.raises(TFRecordError):
        list(iter_tfrecord_bytes(tiny))

    # Bad length CRC.
    raw = bytearray(good.read_bytes())
    raw[8] ^= 0xFF
    bad_len_crc = tmp_path / "bad_len_crc.tfrecord"
    bad_len_crc.write_bytes(bytes(raw))
    with pytest.raises(TFRecordError):
        list(iter_tfrecord_bytes(bad_len_crc))

    # Bad payload CRC (flip a payload byte).
    raw = bytearray(good.read_bytes())
    raw[100] ^= 0xFF
    bad_data_crc = tmp_path / "bad_data_crc.tfrecord"
    bad_data_crc.write_bytes(bytes(raw))
    with pytest.raises(TFRecordError):
        list(iter_tfrecord_bytes(bad_data_crc))

    # Payload CRC field corrupted.
    raw = bytearray(good.read_bytes())
    rec1_len = 8 + 4 + len(payload1) + 4
    raw[rec1_len - 1] ^= 0xFF
    bad_crc_field = tmp_path / "bad_crc_field.tfrecord"
    bad_crc_field.write_bytes(bytes(raw))
    with pytest.raises(TFRecordError):
        list(iter_tfrecord_bytes(bad_crc_field))

    # Length CRC valid but length exceeds file.
    huge = tmp_path / "huge.tfrecord"
    with huge.open("wb") as fh:
        write_raw_record(fh, payload1, length_override=10_000_000)
    with pytest.raises(TFRecordError):
        list(iter_tfrecord_bytes(huge))


def test_bad_payload_and_malformed_scenario_raise(tmp_path):
    # Invalid protobuf bytes with a valid TFRecord CRC.
    path = tmp_path / "badpb.tfrecord"
    write_tfrecord(path, [b"\xff\xff\xff\xff"])
    with pytest.raises(WomdFormatError):
        list(iter_scenarios(path, "training", 0))

    # Wrong timestamp count.
    proto = make_proto_scenario(n_timestamps=90, with_map=False)
    path2 = tmp_path / "short.tfrecord"
    write_tfrecord(path2, [proto.SerializeToString()])
    with pytest.raises(WomdFormatError):
        list(iter_scenarios(path2, "training", 0))

    # Out-of-range track state count.
    proto = make_proto_scenario(n_timestamps=91, with_map=False)
    del proto.tracks[0].states[-1]
    path3 = tmp_path / "short_track.tfrecord"
    write_tfrecord(path3, [proto.SerializeToString()])
    with pytest.raises(WomdFormatError):
        list(iter_scenarios(path3, "training", 0))
