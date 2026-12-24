"""When a road user slowed, waited and set off, as a few straight speed segments.

Single acceleration samples in WOMD are too noisy to say that somebody braked,
and the recorded velocity is noisier than the positions, so speed is taken from
the positions. A tracking jump is not a change of speed.
The speed curve of the whole track is therefore described by a small number of
straight segments, and a change of speed is read from the segments. Why the
speed changed is for ``evidence`` to decide.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from womomine.context import ScenarioContext


class PhaseKind(StrEnum):
    STOPPED = "stopped"
    STEADY = "steady"
    SLOWING = "slowing"
    SPEEDING_UP = "speeding_up"


@dataclass(frozen=True)
class SpeedPhase:
    """One segment. Steps are 0..90, both ends included; speeds in m/s."""

    kind: PhaseKind
    t_start: int  # for SLOWING this is the onset: when the reaction became visible
    t_end: int
    v_start: float  # of the fitted segment, not of a single sample
    v_end: float
    accel: float  # m/s^2, slope of the segment
    rms_error: float  # m/s, how far the samples lie from the segment
    ignored_samples: int  # tracking jumps inside the segment, left out of the fit
    start_observed: bool  # False: the phase was under way when first observed
    end_observed: bool  # False: observation ended during the phase


def speed_phases(ctx: ScenarioContext, agent: int) -> tuple[SpeedPhase, ...]:
    """The phases of ``agent`` in time order; gaps in observation split them.

    Works for vehicles, cyclists and pedestrians. Nothing is dropped because it
    is small: whether a drop in speed is large enough to matter depends on the
    question and is decided above.
    """
    raise NotImplementedError
