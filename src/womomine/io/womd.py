"""Read Waymo Open Motion Dataset scenario TFRecords without TensorFlow.

TFRecord framing is parsed directly:
    uint64 little-endian length
    uint32 little-endian masked CRC32C of the length bytes
    length bytes of protobuf payload
    uint32 little-endian masked CRC32C of the payload bytes

The protobuf schema is vendored from waymo-open-dataset (Apache-2.0); see
proto/waymo_open_dataset/protos/README.md. Camera/lidar fields are omitted and
skipped as unknown fields by protobuf.
"""

from __future__ import annotations

import contextlib
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import google_crc32c
import numpy as np

from womomine.protos.waymo_open_dataset.protos import scenario_pb2
from womomine.types import (
    Agents,
    AgentType,
    Lane,
    LaneNeighbor,
    LaneType,
    MapData,
    RoadLine,
    Scenario,
    Signals,
    SignalState,
    StopSign,
)

N_STEPS = 91
_MASK_DELTA = 0xA282EAD8


class TFRecordError(ValueError):
    """Raised when a TFRecord stream is truncated or fails CRC validation."""


class WomdFormatError(ValueError):
    """Raised when a decoded WOMD scenario does not match the expected schema."""


def _masked_crc32c(data: bytes | memoryview) -> int:
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + _MASK_DELTA) & 0xFFFFFFFF


def _read_exact(stream: BinaryIO, n: int, what: str) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise TFRecordError(f"truncated record while reading {what}: wanted {n} bytes, got {len(data)}")
    return data


def iter_tfrecord_bytes(path: str | Path) -> Iterator[bytes]:
    """Yield raw protobuf payload bytes from a TFRecord file, validating CRCs.

    Any truncation, bad length CRC, or bad payload CRC raises TFRecordError
    instead of silently ending or skipping a record.
    """
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as stream:
        pos = 0
        record_no = 0
        while pos < file_size:
            header = stream.read(8)
            if len(header) == 0:
                break
            if len(header) != 8:
                raise TFRecordError(
                    f"{p}: truncated length header at record {record_no}, offset {pos}"
                )
            pos += 8
            (length,) = struct.unpack("<Q", header)
            len_crc_bytes = _read_exact(stream, 4, f"length CRC at record {record_no}")
            pos += 4
            (len_crc,) = struct.unpack("<I", len_crc_bytes)
            expected_len_crc = _masked_crc32c(header)
            if len_crc != expected_len_crc:
                raise TFRecordError(
                    f"{p}: length CRC mismatch at record {record_no}, offset {pos - 12}: "
                    f"got {len_crc:#010x}, expected {expected_len_crc:#010x}"
                )
            if length > file_size - pos - 4:
                raise TFRecordError(
                    f"{p}: record {record_no} length {length} exceeds remaining file size "
                    f"({file_size - pos - 4} bytes before CRC)"
                )
            payload = _read_exact(stream, length, f"payload at record {record_no}")
            pos += length
            data_crc_bytes = _read_exact(stream, 4, f"payload CRC at record {record_no}")
            pos += 4
            (data_crc,) = struct.unpack("<I", data_crc_bytes)
            expected_data_crc = _masked_crc32c(payload)
            if data_crc != expected_data_crc:
                raise TFRecordError(
                    f"{p}: payload CRC mismatch at record {record_no}, offset {pos - 4}: "
                    f"got {data_crc:#010x}, expected {expected_data_crc:#010x}"
                )
            record_no += 1
            yield payload


def _points_xy(points: object, origin_x: float, origin_y: float) -> np.ndarray:
    pts = [(float(p.x) - origin_x, float(p.y) - origin_y) for p in points]  # type: ignore[attr-defined]
    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def _convert_neighbor(nb: object) -> LaneNeighbor:
    return LaneNeighbor(
        lane_id=int(nb.feature_id),  # type: ignore[attr-defined]
        self_start=int(nb.self_start_index),  # type: ignore[attr-defined]
        self_end=int(nb.self_end_index),  # type: ignore[attr-defined]
        nbr_start=int(nb.neighbor_start_index),  # type: ignore[attr-defined]
        nbr_end=int(nb.neighbor_end_index),  # type: ignore[attr-defined]
    )


def decode_scenario(record: bytes, split: str, shard: int, index: int) -> Scenario:
    """Decode one raw TFRecord payload into a Scenario in local coordinates."""
    proto = scenario_pb2.Scenario()
    try:
        proto.ParseFromString(record)
    except Exception as exc:  # protobuf raises DecodeError
        raise WomdFormatError(f"invalid WOMD scenario protobuf at index {index}: {exc}") from exc
    # Drop unparsed lidar/camera blobs so they are not retained in memory.
    with contextlib.suppress(AttributeError):  # pragma: no cover - older protobuf
        proto.DiscardUnknownFields()

    timestamps = list(proto.timestamps_seconds)
    if len(timestamps) != N_STEPS:
        raise WomdFormatError(
            f"scenario {proto.scenario_id!r} at index {index}: expected {N_STEPS} "
            f"timestamps, got {len(timestamps)}"
        )
    current_time_index = int(proto.current_time_index)
    if not (0 <= current_time_index < N_STEPS):
        raise WomdFormatError(
            f"scenario {proto.scenario_id!r}: current_time_index "
            f"{current_time_index} out of range"
        )

    tracks = list(proto.tracks)
    n_agents = len(tracks)
    sdc_index = int(proto.sdc_track_index)
    if not (0 <= sdc_index < n_agents):
        raise WomdFormatError(
            f"scenario {proto.scenario_id!r}: sdc_track_index {sdc_index} out of range "
            f"for {n_agents} tracks"
        )

    # Origin is the SDC position at current_time_index (translation only).
    sdc_states = tracks[sdc_index].states
    if len(sdc_states) != N_STEPS:
        raise WomdFormatError(
            f"scenario {proto.scenario_id!r}: SDC track has {len(sdc_states)} states"
        )
    sdc_cur = sdc_states[current_time_index]
    origin = np.array(
        [float(sdc_cur.center_x), float(sdc_cur.center_y), float(sdc_cur.center_z)],
        dtype=np.float64,
    )
    ox, oy = float(origin[0]), float(origin[1])

    ids = np.zeros(n_agents, dtype=np.int64)
    types = np.zeros(n_agents, dtype=np.int8)
    valid = np.zeros((n_agents, N_STEPS), dtype=bool)
    xy = np.full((n_agents, N_STEPS, 2), np.nan, dtype=np.float32)
    heading = np.full((n_agents, N_STEPS), np.nan, dtype=np.float32)
    vel = np.full((n_agents, N_STEPS, 2), np.nan, dtype=np.float32)
    size = np.zeros((n_agents, 2), dtype=np.float32)

    for i, track in enumerate(tracks):
        if len(track.states) != N_STEPS:
            raise WomdFormatError(
                f"scenario {proto.scenario_id!r}: track {track.id} has "
                f"{len(track.states)} states, expected {N_STEPS}"
            )
        ids[i] = int(track.id)
        types[i] = int(track.object_type)
        lengths: list[float] = []
        widths: list[float] = []
        for t, state in enumerate(track.states):
            if not state.valid:
                continue
            valid[i, t] = True
            xy[i, t, 0] = float(state.center_x) - ox
            xy[i, t, 1] = float(state.center_y) - oy
            heading[i, t] = float(state.heading)
            vel[i, t, 0] = float(state.velocity_x)
            vel[i, t, 1] = float(state.velocity_y)
            lengths.append(float(state.length))
            widths.append(float(state.width))
        if lengths:
            size[i, 0] = float(np.median(np.asarray(lengths, dtype=np.float64)))
            size[i, 1] = float(np.median(np.asarray(widths, dtype=np.float64)))
        else:
            size[i, 0] = 0.0
            size[i, 1] = 0.0

    ttp_indices: list[int] = []
    for rp in proto.tracks_to_predict:
        idx = int(rp.track_index)
        if not (0 <= idx < n_agents):
            raise WomdFormatError(
                f"scenario {proto.scenario_id!r}: tracks_to_predict index {idx} out of range"
            )
        ttp_indices.append(idx)
    objects_of_interest = [int(v) for v in proto.objects_of_interest]

    lanes: dict[int, Lane] = {}
    stop_signs: list[StopSign] = []
    crosswalks: dict[int, np.ndarray] = {}
    driveways: dict[int, np.ndarray] = {}
    road_edges: list[np.ndarray] = []
    road_lines: list[RoadLine] = []

    for feature in proto.map_features:
        fid = int(feature.id)
        kind = feature.WhichOneof("feature_data")
        if kind == "lane":
            lp = feature.lane
            speed_limit = (
                float(lp.speed_limit_mph) * 0.44704 if lp.HasField("speed_limit_mph") else None
            )
            lanes[fid] = Lane(
                id=fid,
                type=LaneType(int(lp.type)),
                speed_limit_mps=speed_limit,
                interpolating=bool(lp.interpolating),
                centerline=_points_xy(lp.polyline, ox, oy),
                entry_lanes=[int(v) for v in lp.entry_lanes],
                exit_lanes=[int(v) for v in lp.exit_lanes],
                left_neighbors=[_convert_neighbor(nb) for nb in lp.left_neighbors],
                right_neighbors=[_convert_neighbor(nb) for nb in lp.right_neighbors],
            )
        elif kind == "road_line":
            rl = feature.road_line
            road_lines.append(
                RoadLine(type=int(rl.type), polyline=_points_xy(rl.polyline, ox, oy))
            )
        elif kind == "road_edge":
            road_edges.append(_points_xy(feature.road_edge.polyline, ox, oy))
        elif kind == "stop_sign":
            ss = feature.stop_sign
            pos = ss.position
            stop_signs.append(
                StopSign(
                    lane_ids=[int(v) for v in ss.lane],
                    position=np.array([float(pos.x) - ox, float(pos.y) - oy], dtype=np.float32),
                )
            )
        elif kind == "crosswalk":
            crosswalks[fid] = _points_xy(feature.crosswalk.polygon, ox, oy)
        elif kind == "driveway":
            driveways[fid] = _points_xy(feature.driveway.polygon, ox, oy)
        # speed_bump and unknown feature kinds are not part of MapData.

    # Dynamic signal states: union of lanes observed at any step.
    dms = list(proto.dynamic_map_states)
    if dms and len(dms) != N_STEPS:
        raise WomdFormatError(
            f"scenario {proto.scenario_id!r}: expected {N_STEPS} dynamic_map_states, "
            f"got {len(dms)}"
        )
    lane_order: list[int] = []
    lane_pos: dict[int, int] = {}
    state_rows: list[list[int]] = []
    stop_points: list[np.ndarray] = []
    for t in range(len(dms)):
        for ls in dms[t].lane_states:
            lid = int(ls.lane)
            k = lane_pos.get(lid)
            if k is None:
                k = len(lane_order)
                lane_order.append(lid)
                lane_pos[lid] = k
                state_rows.append([-1] * N_STEPS)
                stop_points.append(np.array([np.nan, np.nan], dtype=np.float32))
            state_rows[k][t] = int(ls.state)
            if ls.HasField("stop_point") and np.isnan(stop_points[k][0]):
                sp = ls.stop_point
                stop_points[k][0] = float(sp.x) - ox
                stop_points[k][1] = float(sp.y) - oy
    k_count = len(lane_order)
    if k_count:
        sig_lane_ids = np.asarray(lane_order, dtype=np.int64)
        sig_state = np.asarray(state_rows, dtype=np.int8)
        sig_stop = np.stack(stop_points).astype(np.float32)
    else:
        sig_lane_ids = np.zeros((0,), dtype=np.int64)
        sig_state = np.zeros((0, N_STEPS), dtype=np.int8)
        sig_stop = np.zeros((0, 2), dtype=np.float32)

    agents = Agents(
        ids=ids,
        types=types,
        valid=valid,
        xy=xy,
        heading=heading,
        vel=vel,
        size=size,
    )
    map_data = MapData(
        lanes=lanes,
        stop_signs=stop_signs,
        crosswalks=crosswalks,
        driveways=driveways,
        road_edges=road_edges,
        road_lines=road_lines,
    )
    signals = Signals(lane_ids=sig_lane_ids, state=sig_state, stop_point=sig_stop)
    return Scenario(
        scenario_id=str(proto.scenario_id),
        split=split,
        shard=int(shard),
        index=int(index),
        origin=origin,
        current_time_index=current_time_index,
        sdc_index=sdc_index,
        ttp_indices=ttp_indices,
        objects_of_interest=objects_of_interest,
        agents=agents,
        map=map_data,
        signals=signals,
    )


def iter_scenarios(path: str | Path, split: str, shard: int) -> Iterator[Scenario]:
    """Iterate over all scenarios in a WOMD TFRecord shard.

    Truncated/corrupt TFRecords or malformed scenario messages raise instead of
    being skipped.
    """
    for index, payload in enumerate(iter_tfrecord_bytes(path)):
        yield decode_scenario(payload, split, shard, index)


__all__ = [
    "AgentType",
    "LaneType",
    "N_STEPS",
    "SignalState",
    "TFRecordError",
    "WomdFormatError",
    "decode_scenario",
    "iter_scenarios",
    "iter_tfrecord_bytes",
]
