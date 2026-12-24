"""Left and right turns at intersections (used by A1, A2, A3 and A5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from womomine.context import ScenarioContext
from womomine.events import IntentSource


class TurnDirection(StrEnum):
    LEFT = "left"
    RIGHT = "right"


class TurnStage(StrEnum):
    COMPLETED = "completed"  # left the junction on the exit road
    IN_PROGRESS = "in_progress"  # observation ended after the turn had begun
    ABORTED = "aborted"  # began to turn, then gave up and went another way or back
    WAITING = "waiting"  # never began to turn; only from a dedicated turn lane


@dataclass(frozen=True)
class Turn:
    """One turn of one agent. Steps are 0..90; ``None`` means not observed."""

    agent: int
    direction: TurnDirection
    stage: TurnStage
    intent_source: IntentSource
    approach_lane: int | None
    connector_lanes: tuple[int, ...]
    exit_lane: int | None
    stop_line_xy: np.ndarray | None  # end of the approach lane
    approach_heading: float  # travel direction before the turn (rad)
    t_first: int  # first step of the observed run containing the turn
    t_enter: int | None  # front of the body crosses the stop line
    t_turn_start: int | None  # heading starts to leave approach_heading
    t_exit: int | None  # body has left the connector
    # Observed path from t_first, extended along lanes to 15 m past the turn.
    route: np.ndarray
    observed_length: float  # arclength of the observed part of ``route``
    # Names of checks that fell slightly short; empty for a clear case.
    doubts: tuple[str, ...]


def find_turns(ctx: ScenarioContext, agent: int) -> list[Turn]:
    """Turns of ``agent`` in time order, for subjects and opponents alike.

    A turn needs both a matching connector lane and an actual heading change;
    curved roads, lane changes and driveway exits are not turns. An agent that
    waits in a lane with several possible exits is returned once per possible
    turn with the doubt ``"intent_unknown"`` (spec ch. 4 keeps it out of events).
    """
    raise NotImplementedError
