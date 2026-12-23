import numpy as np

from womomine.types import (
    Agents,
    AgentType,
    LaneType,
    MapData,
    Scenario,
    Signals,
    subject_indices,
)


def make_scenario(agent_types, max_speeds, ttp_indices, sdc_index=0):
    n = len(agent_types)
    valid = np.ones((n, 91), dtype=bool)
    xy = np.zeros((n, 91, 2), dtype=np.float32)
    heading = np.zeros((n, 91), dtype=np.float32)
    vel = np.zeros((n, 91, 2), dtype=np.float32)
    for i, speed in enumerate(max_speeds):
        vel[i, :, 0] = speed
        xy[i, :, 0] = speed * np.arange(91) * 0.1
    agents = Agents(
        ids=np.arange(100, 100 + n, dtype=np.int64),
        types=np.asarray(agent_types, dtype=np.int8),
        valid=valid,
        xy=xy,
        heading=heading,
        vel=vel,
        size=np.tile(np.array([[4.5, 1.9]], dtype=np.float32), (n, 1)),
    )
    map_data = MapData(
        lanes={},
        stop_signs=[],
        crosswalks={},
        driveways={},
        road_edges=[],
        road_lines=[],
    )
    signals = Signals(
        lane_ids=np.zeros((0,), dtype=np.int64),
        state=np.zeros((0, 91), dtype=np.int8),
        stop_point=np.zeros((0, 2), dtype=np.float32),
    )
    return Scenario(
        scenario_id="t",
        split="training",
        shard=0,
        index=0,
        origin=np.zeros(3, dtype=np.float64),
        current_time_index=0,
        sdc_index=sdc_index,
        ttp_indices=list(ttp_indices),
        objects_of_interest=[],
        agents=agents,
        map=map_data,
        signals=signals,
    )


def test_enum_values_match_architecture():
    assert int(AgentType.UNSET) == 0
    assert int(AgentType.VEHICLE) == 1
    assert int(AgentType.PEDESTRIAN) == 2
    assert int(AgentType.CYCLIST) == 3
    assert int(AgentType.OTHER) == 4
    assert int(LaneType.UNDEFINED) == 0
    assert int(LaneType.FREEWAY) == 1
    assert int(LaneType.SURFACE_STREET) == 2
    assert int(LaneType.BIKE_LANE) == 3


def test_subject_indices_sdc_and_moving_vehicle_ttps_unique():
    # 0 SDC vehicle (moving), 1 vehicle TTP fast, 2 vehicle TTP slow (<1 m/s),
    # 3 pedestrian TTP fast, 4 vehicle not in TTP, 5 vehicle TTP duplicate/equal SDC.
    scn = make_scenario(
        agent_types=[
            AgentType.VEHICLE,
            AgentType.VEHICLE,
            AgentType.VEHICLE,
            AgentType.PEDESTRIAN,
            AgentType.VEHICLE,
            AgentType.VEHICLE,
        ],
        max_speeds=[5.0, 10.0, 0.5, 2.0, 20.0, 8.0],
        ttp_indices=[1, 2, 3, 0, 1, 5],
        sdc_index=0,
    )
    assert subject_indices(scn) == [0, 1, 5]


def test_subject_indices_exact_threshold_one_mps():
    scn = make_scenario(
        agent_types=[AgentType.VEHICLE, AgentType.VEHICLE],
        max_speeds=[5.0, 1.0],
        ttp_indices=[1],
        sdc_index=0,
    )
    assert subject_indices(scn) == [0, 1]
    scn2 = make_scenario(
        agent_types=[AgentType.VEHICLE, AgentType.VEHICLE],
        max_speeds=[5.0, 0.999],
        ttp_indices=[1],
        sdc_index=0,
    )
    assert subject_indices(scn2) == [0]


def test_subject_indices_ignores_invalid_speeds_and_handles_no_valid():
    scn = make_scenario(
        agent_types=[AgentType.VEHICLE, AgentType.VEHICLE],
        max_speeds=[5.0, 5.0],
        ttp_indices=[1],
        sdc_index=0,
    )
    scn.agents.valid[1, :] = False
    scn.agents.vel[1, :, 0] = np.nan
    assert subject_indices(scn) == [0]



def test_subject_indices_excludes_stationary_sdc():
    scn = make_scenario(
        agent_types=[AgentType.VEHICLE, AgentType.VEHICLE],
        max_speeds=[0.5, 10.0],
        ttp_indices=[1],
        sdc_index=0,
    )
    assert subject_indices(scn) == [1]
