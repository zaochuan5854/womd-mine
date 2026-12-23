"""Core data types shared by all modules.

See docs/architecture.md section 3. Coordinates are translated only so that the
SDC position at ``current_time_index`` is the origin (no rotation). Lengths are
meters, angles radians, and time is a step index 0..90 at 10 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np


class AgentType(IntEnum):
    UNSET = 0
    VEHICLE = 1
    PEDESTRIAN = 2
    CYCLIST = 3
    OTHER = 4


class LaneType(IntEnum):
    UNDEFINED = 0
    FREEWAY = 1
    SURFACE_STREET = 2
    BIKE_LANE = 3


class SignalState(IntEnum):
    """Values match waymo.open_dataset.TrafficSignalLaneState.State."""

    UNKNOWN = 0
    ARROW_STOP = 1
    ARROW_CAUTION = 2
    ARROW_GO = 3
    STOP = 4
    CAUTION = 5
    GO = 6
    FLASHING_STOP = 7
    FLASHING_CAUTION = 8


@dataclass
class Agents:
    # N = total number of agents in the scenario.
    ids: np.ndarray  # (N,) int64
    types: np.ndarray  # (N,) int8
    valid: np.ndarray  # (N,91) bool
    xy: np.ndarray  # (N,91,2) float32; NaN where invalid
    heading: np.ndarray  # (N,91) float32; NaN where invalid
    vel: np.ndarray  # (N,91,2) float32; NaN where invalid
    size: np.ndarray  # (N,2) float32; median length/width over valid steps


@dataclass
class LaneNeighbor:
    lane_id: int
    self_start: int
    self_end: int
    nbr_start: int
    nbr_end: int


@dataclass
class Lane:
    id: int
    type: LaneType
    speed_limit_mps: float | None
    interpolating: bool
    centerline: np.ndarray  # (P,2) float32
    entry_lanes: list[int] = field(default_factory=list)
    exit_lanes: list[int] = field(default_factory=list)
    left_neighbors: list[LaneNeighbor] = field(default_factory=list)
    right_neighbors: list[LaneNeighbor] = field(default_factory=list)


@dataclass
class StopSign:
    lane_ids: list[int]
    position: np.ndarray  # (2,) float32


@dataclass
class RoadLine:
    type: int  # waymo.open_dataset.RoadLine.RoadLineType value
    polyline: np.ndarray  # (P,2) float32


@dataclass
class MapData:
    lanes: dict[int, Lane]
    stop_signs: list[StopSign]
    crosswalks: dict[int, np.ndarray]  # (P,2) float32
    driveways: dict[int, np.ndarray]  # (P,2) float32
    road_edges: list[np.ndarray]  # (P,2) float32
    road_lines: list[RoadLine]


@dataclass
class Signals:
    # K = number of lanes that have at least one recorded signal state.
    lane_ids: np.ndarray  # (K,) int64
    state: np.ndarray  # (K,91) int8; -1 where no record at that step
    stop_point: np.ndarray  # (K,2) float32


@dataclass
class Scenario:
    scenario_id: str
    split: str
    shard: int
    index: int
    origin: np.ndarray  # (3,) float64; origin in raw global coordinates
    current_time_index: int
    sdc_index: int
    ttp_indices: list[int]  # tracks_to_predict (indices into agents)
    objects_of_interest: list[int]  # agent IDs (values in agents.ids)
    agents: Agents
    map: MapData
    signals: Signals


def subject_indices(scenario: Scenario) -> list[int]:
    """Return unique indices of SDC and vehicle TTP tracks that actually move.

    Candidates are the SDC and tracks listed in ``ttp_indices`` whose agent
    type is VEHICLE. Any candidate whose maximum speed over valid steps is
    below 1 m/s (or that has no valid movement) is excluded. Order is SDC first,
    then the TTP order, without duplicates.
    """
    agents = scenario.agents
    seen: set[int] = set()
    result: list[int] = []
    n = len(agents.ids)

    def _add(idx: int) -> None:
        if idx < 0 or idx >= n or idx in seen:
            return
        seen.add(idx)
        result.append(idx)

    def _moves(idx: int) -> bool:
        valid = agents.valid[idx]
        if not np.any(valid):
            return False
        v = agents.vel[idx][valid]
        speed = np.linalg.norm(v, axis=-1)
        return speed.size > 0 and float(np.max(speed)) >= 1.0

    sdc = scenario.sdc_index
    if 0 <= sdc < n and _moves(sdc):
        _add(sdc)

    for idx in scenario.ttp_indices:
        if idx < 0 or idx >= n or idx in seen:
            continue
        if int(agents.types[idx]) != int(AgentType.VEHICLE):
            continue
        if not _moves(idx):
            continue
        _add(idx)

    return result
