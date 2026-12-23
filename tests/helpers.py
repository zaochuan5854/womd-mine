"""Shared helpers for tests (synthetic TFRecord and WOMD proto construction)."""

from __future__ import annotations

import struct
from pathlib import Path

import google_crc32c
import numpy as np

from womomine.protos.waymo_open_dataset.protos import map_pb2, scenario_pb2

N_STEPS = 91
MASK_DELTA = 0xA282EAD8


def masked_crc32c(data: bytes) -> int:
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + MASK_DELTA) & 0xFFFFFFFF


def write_tfrecord(path: Path, records: list[bytes]) -> None:
    with path.open("wb") as fh:
        for rec in records:
            length = struct.pack("<Q", len(rec))
            fh.write(length)
            fh.write(struct.pack("<I", masked_crc32c(length)))
            fh.write(rec)
            fh.write(struct.pack("<I", masked_crc32c(rec)))


def make_proto_scenario(
    scenario_id: str = "test-scenario",
    *,
    current_time_index: int = 10,
    sdc_index: int = 0,
    n_timestamps: int = N_STEPS,
    n_agents: int = 2,
    with_map: bool = True,
) -> scenario_pb2.Scenario:
    proto = scenario_pb2.Scenario()
    proto.scenario_id = scenario_id
    for t in range(n_timestamps):
        proto.timestamps_seconds.append(t * 0.1)
    proto.current_time_index = current_time_index
    proto.sdc_track_index = sdc_index

    for i in range(n_agents):
        track = proto.tracks.add()
        track.id = 100 + i
        track.object_type = scenario_pb2.Track.TYPE_VEHICLE
        for t in range(N_STEPS):
            state = track.states.add()
            state.valid = True
            # agent i moves along +x at speed 5 - 0.1*i from x=10*i
            state.center_x = 10.0 * i + (5.0 - 0.1 * i) * (t * 0.1)
            state.center_y = 2.0 * i
            state.center_z = 0.5 * i
            state.length = 4.5
            state.width = 1.9
            state.height = 1.5
            state.heading = 0.1 * i
            state.velocity_x = 5.0 - 0.1 * i
            state.velocity_y = 0.0
    rp = proto.tracks_to_predict.add()
    rp.track_index = 1
    proto.objects_of_interest.append(100)

    if with_map:
        # Lane 10 with 3 points and a neighbor.
        lane_feat = proto.map_features.add()
        lane_feat.id = 10
        lane_feat.lane.type = map_pb2.LaneCenter.TYPE_SURFACE_STREET
        lane_feat.lane.speed_limit_mph = 30.0
        lane_feat.lane.interpolating = False
        for x in (0.0, 10.0, 20.0):
            pt = lane_feat.lane.polyline.add()
            pt.x = x
            pt.y = 0.0
            pt.z = 0.0
        lane_feat.lane.entry_lanes.append(9)
        lane_feat.lane.exit_lanes.append(11)
        nn = lane_feat.lane.left_neighbors.add()
        nn.feature_id = 20
        nn.self_start_index = 0
        nn.self_end_index = 2
        nn.neighbor_start_index = 0
        nn.neighbor_end_index = 1

        lane2 = proto.map_features.add()
        lane2.id = 20
        lane2.lane.type = map_pb2.LaneCenter.TYPE_SURFACE_STREET
        lane2.lane.speed_limit_mph = 25.0
        for x in (0.0, 20.0):
            pt = lane2.lane.polyline.add()
            pt.x = x
            pt.y = 3.5
        nn2 = lane2.lane.right_neighbors.add()
        nn2.feature_id = 10
        nn2.self_start_index = 0
        nn2.self_end_index = 1
        nn2.neighbor_start_index = 0
        nn2.neighbor_end_index = 2

        edge = proto.map_features.add()
        edge.id = 30
        edge.road_edge.type = map_pb2.RoadEdge.TYPE_ROAD_EDGE_BOUNDARY
        for x in (0.0, 20.0):
            pt = edge.road_edge.polyline.add()
            pt.x = x
            pt.y = -3.5

        line = proto.map_features.add()
        line.id = 31
        line.road_line.type = map_pb2.RoadLine.TYPE_SOLID_SINGLE_YELLOW
        for x in (0.0, 20.0):
            pt = line.road_line.polyline.add()
            pt.x = x
            pt.y = 0.0

        cw = proto.map_features.add()
        cw.id = 32
        cw.crosswalk.polygon.add(x=0.0, y=0.0)
        cw.crosswalk.polygon.add(x=2.0, y=0.0)
        cw.crosswalk.polygon.add(x=2.0, y=2.0)
        cw.crosswalk.polygon.add(x=0.0, y=2.0)

        dw = proto.map_features.add()
        dw.id = 33
        dw.driveway.polygon.add(x=1.0, y=1.0)
        dw.driveway.polygon.add(x=3.0, y=1.0)
        dw.driveway.polygon.add(x=3.0, y=3.0)

        ss = proto.map_features.add()
        ss.id = 34
        ss.stop_sign.lane.append(10)
        ss.stop_sign.position.x = 5.0
        ss.stop_sign.position.y = -1.0

        for t in range(N_STEPS):
            dms = proto.dynamic_map_states.add()
            if t != 3:  # t=3 has no record -> -1 in cache
                ls = dms.lane_states.add()
                ls.lane = 10
                ls.state = map_pb2.TrafficSignalLaneState.LANE_STATE_GO if t % 2 == 0 else map_pb2.TrafficSignalLaneState.LANE_STATE_STOP
                if t == 0:
                    ls.stop_point.x = 2.0
                    ls.stop_point.y = -1.0
    return proto


def make_scenario_with_missing_valid(proto: scenario_pb2.Scenario) -> bytes:
    data = proto.SerializeToString()
    return data


def point_to_polyline_distances(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest point on the polyline."""
    pts = np.asarray(points, dtype=np.float64)
    line = np.asarray(polyline, dtype=np.float64)
    if len(line) == 1:
        return np.linalg.norm(pts - line[0], axis=1)
    a = line[:-1]
    b = line[1:]
    seg = b - a
    l2 = np.sum(seg * seg, axis=1)
    out = np.full(len(pts), np.inf)
    for i, pt in enumerate(pts):
        t = np.clip(np.sum((pt - a) * seg, axis=1) / np.maximum(l2, 1e-12), 0.0, 1.0)
        proj = a + t[:, None] * seg
        out[i] = float(np.min(np.linalg.norm(proj - pt, axis=1)))
    return out
