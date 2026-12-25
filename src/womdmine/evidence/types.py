"""Types, thresholds and rejection reasons for per-opponent evidence (spec 3.2-3.6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from womdmine import kinematics
from womdmine.events import Evidence, Opponent, Outcome, YieldEvidence
from womdmine.types import AgentType

N_STEPS = 91


class RejectionReason(StrEnum):
    """Fixed, aggregatable reasons for rejecting (or limiting) a candidate."""

    # Signal explains only a recorded red/yellow stop before the stop line.
    SIGNAL = "signal"
    # Stop sign explains only a normal short stop on the sign's own lane.
    STOP_SIGN = "stop_sign"
    # A vehicle directly ahead explains motion only while it is followed.
    LEADER = "leader"
    # A deceleration is no more than free_motion needs for the bend.
    CURVE = "curve"
    # A low-speed start is a normal launch, not waiting.
    LAUNCHING = "launching"
    # Waiting at a crosswalk is explained by the light or by a group start.
    PEDESTRIAN_SIGNAL = "pedestrian_signal"
    # The speed drop is below the type's evidence threshold.
    TOO_SMALL_DECEL = "too_small_decel"
    # Before the change the agent already arrived after the opponent left.
    ALREADY_AFTER = "already_after"
    # After the change the agent would still arrive first / collide.
    STILL_FIRST = "still_first"
    # Continuing as before would not overlap or pass within the near gap.
    NOT_NEAR = "not_near"
    # The vehicle was still far from the place where the pedestrian crosses.
    TOO_FAR = "too_far"
    # The wait is shorter than the required one second.
    WAIT_TOO_SHORT = "wait_too_short"
    # Waiting continued after the other agent had already passed.
    WAIT_AFTER_OTHER_CLEARED = "wait_after_other_cleared"
    # The opponent had already left the region when the change began.
    OPPONENT_ALREADY_CLEARED = "opponent_already_cleared"
    # The change lies outside the spec 3.2 conflict window (and reaction grace).
    OUTSIDE_CONFLICT = "outside_conflict"
    # The two routes' body-width sweeps do not overlap.
    NO_PATH_OVERLAP = "no_path_overlap"
    # A vehicle opponent is held at its own recorded red before its stop line.
    OPPONENT_HELD_BY_SIGNAL = "opponent_held_by_signal"
    # Spec 3.2 never held for the required half second.
    NO_CONFLICT = "no_conflict"
    # Short PET needs both agents actually observed passing the same place.
    INFERRED_ONLY = "inferred_only"
    # The actually observed PET is not below the threshold.
    PET_NOT_SHORT = "pet_not_short"


# Reasons that are not a threshold near miss: relaxing a numeric threshold
# cannot turn them into evidence.
CAUSE_REJECTIONS = frozenset(
    {
        RejectionReason.SIGNAL,
        RejectionReason.STOP_SIGN,
        RejectionReason.LEADER,
        RejectionReason.CURVE,
        RejectionReason.LAUNCHING,
        RejectionReason.PEDESTRIAN_SIGNAL,
        RejectionReason.ALREADY_AFTER,
        RejectionReason.STILL_FIRST,
        RejectionReason.NOT_NEAR,
        RejectionReason.WAIT_AFTER_OTHER_CLEARED,
        RejectionReason.OPPONENT_ALREADY_CLEARED,
        RejectionReason.OUTSIDE_CONFLICT,
        RejectionReason.NO_PATH_OVERLAP,
        RejectionReason.OPPONENT_HELD_BY_SIGNAL,
        RejectionReason.NO_CONFLICT,
        RejectionReason.INFERRED_ONLY,
    }
)

_REASON_PRIORITY = {
    RejectionReason.NO_PATH_OVERLAP: 0,
    RejectionReason.OPPONENT_HELD_BY_SIGNAL: 1,
    RejectionReason.SIGNAL: 2,
    RejectionReason.STOP_SIGN: 3,
    RejectionReason.PEDESTRIAN_SIGNAL: 4,
    RejectionReason.LEADER: 5,
    RejectionReason.CURVE: 6,
    RejectionReason.LAUNCHING: 7,
    RejectionReason.ALREADY_AFTER: 8,
    RejectionReason.STILL_FIRST: 9,
    RejectionReason.NOT_NEAR: 10,
    RejectionReason.OPPONENT_ALREADY_CLEARED: 11,
    RejectionReason.WAIT_AFTER_OTHER_CLEARED: 12,
    RejectionReason.OUTSIDE_CONFLICT: 13,
    RejectionReason.INFERRED_ONLY: 14,
}


@dataclass(frozen=True)
class EvidenceConfig:
    """Thresholds with units, derived from the spec, physics and measurement noise.

    Timing and conflict limits are copied from spec 3.1-3.2:
    ``subject_near_m=30``, ``subject_eta_s=3``, ``opponent_eta_s=6`` and
    ``min_conflict_s=0.5``.  ``reaction_grace_s=1.0`` is the observation frame
    after the conflict stops holding within which a delayed reaction is still
    attributable to it.

    Motion limits follow spec 3.3 version 1.8:
    - ``slow_speed_mps=2.0`` and ``slow_min_s=1.0`` are the spec's low-speed /
      stopped state (3.1).
    - Vehicle deceleration: a drop of at least 1.5 m/s OR at least 30% of the
      original speed, with a floor of 0.5 m/s.
    - Cyclist deceleration: a drop of at least 1.0 m/s AND at least 25%.
    - Pedestrian deceleration: stopping, or speed at most half the original.
    - ``walk_stopped_mps=0.5`` distinguishes a standing pedestrian from a
      normal walk (normal walking on development data is about 1.2-1.5 m/s;
      below 0.5 m/s is stationary within position noise).
    - ``wait_free_margin_mps=0.5``: a wait must be clearly slower than the
      free motion.  Measured speed noise on development shards has a 97th
      percentile of 0.36 m/s (vehicle) and 0.40 m/s (cyclist), so 0.5 m/s is
      above measurement noise while a stopped/creeping vehicle differs from
      free launch (1.6 m/s^2) by much more within one second.

    Explanation windows:
    - ``signal_release_grace_s=1.0``: recorded red/yellow before the stop line
      explains the stop; one second after release allows the normal reaction
      and launch while the vehicle is still before the line.
    - ``stop_sign_normal_wait_s=1.5`` describes a normal stop; the whole
      approach deceleration before it is explained as well, waiting longer is
      not.  A red light that the vehicle leaves while it is still red (turning
      on red) is treated the same way.
    - ``stop_sign_near_m=12.0`` keeps a sign on another lane or far away from
      the stop from being used.

    Margin and PET:
    - ``near_gap_s=3.0`` is spec 3.3 condition 3 (overlap or less than 3 s
      between the two intervals; B1-B3 may set ``short_pet_s=2.0``).
    - ``short_pet_signal_margin_s=0.5``: a short PET is signal-timed only when
      the later side was stopped/slowing for recorded red until at least 0.5 s
      before the earlier side actually left the region.  Earlier release, the
      first side's red and stop signs do not explain the PET; 0.5 s is the
      spec's minimum conflict duration and allows only a normal reaction around
      the earlier side's exit.
    - ``pet_grid_m=0.5`` samples the region to measure PET at the same place.
    - ``yield_overlap_s=3.0`` is spec 3.5.
    - ``stop_sign...``/``signal...`` units are seconds/metres at 10 Hz.
    """

    dt: float = kinematics.DT
    max_gap_s: float = 0.5
    subject_near_m: float = 30.0
    subject_eta_s: float = 3.0
    opponent_eta_s: float = 6.0
    min_conflict_s: float = 0.5
    eta_min_speed_mps: float = 0.1
    slow_speed_mps: float = 2.0
    slow_min_s: float = 1.0
    stop_speed_mps: float = 0.5
    walk_stopped_mps: float = 0.5
    # Default pedestrian walking speed only when no speed phase gives one.
    pedestrian_default_speed_mps: float = 1.4
    pedestrian_free_accel_mps2: float = 1.0
    wait_free_margin_mps: float = 0.5
    wait_free_mean_ratio: float = 0.5
    # Rolling on steadily is waiting too when it is this much below free motion.
    creep_speed_mps: float = 3.5
    creep_free_ratio: float = 0.6
    # Spec 3.3 speed-drop limits by agent type.
    decel_drop_vehicle_mps: float = 1.5
    decel_drop_vehicle_ratio: float = 0.3
    decel_drop_vehicle_min_mps: float = 0.5
    decel_drop_cyclist_mps: float = 1.0
    decel_drop_cyclist_ratio: float = 0.25
    pedestrian_stop_ratio: float = 0.5
    # A red signal explains a short PET only while the later side was still
    # held at the line until this close to the earlier side's actual exit.
    # 0.5 s is the same scale as `min_conflict_s`: a red that ended earlier
    # had already released both drivers before the gap could be caused by it.
    short_pet_signal_margin_s: float = 0.5
    short_pet_s: float = 3.0
    near_gap_s: float = 3.0
    # Arriving this soon after the other has left still calls for slowing
    # down, and only a change that adds this much more counts as making room.
    settled_gap_s: float = 1.0
    # A driver letting somebody walk or cycle across comes up to the crossing
    # place.  Among waits that also had a short PET, 91% (straight on) and 86-90%
    # (turning) ended within 8 m; waits farther back are for the stop line, a
    # signal or a queue.  A driver who is still rolling reacts earlier, by
    # ``near_gap_s`` of travel.
    vru_wait_max_gap_m: float = 8.0
    min_gap_gain_s: float = 0.3
    reaction_grace_s: float = 1.0
    signal_release_grace_s: float = 1.0
    stop_sign_normal_wait_s: float = 1.5
    stop_sign_near_m: float = 12.0
    stop_line_tolerance_m: float = 1.0
    # Following another vehicle (same-lane leader), see behaviour thresholds on
    # development data: same direction within 30 deg, lateral <= 2 m, ahead
    # within 20 m or 3 s headway; curved paths use a 2.5 m lateral tolerance.
    leader_same_direction_rad: float = 0.5235987755982988
    leader_lateral_m: float = 2.0
    # Same lane even when the lane matcher disagrees about the id: within 1 m
    # lateral (adjacent lane centres are ~3.5 m apart).
    leader_same_lane_tight_m: float = 1.0
    leader_max_gap_m: float = 20.0
    leader_max_headway_s: float = 3.0
    leader_route_lateral_m: float = 2.5
    leader_route_max_angle_rad: float = 1.0471975511965976
    leader_min_ahead_m: float = 0.5
    leader_speed_margin_mps: float = 0.2
    # Pedestrian signal/group start synchronisation (design 11.4 item 6).
    pedestrian_sync_s: float = 1.0
    pedestrian_group_near_m: float = 5.0
    yield_overlap_s: float = 3.0
    abort_reversal_m: float = 1.0
    route_sample_m: float = 0.5
    pet_grid_m: float = 0.5
    area_eps_m2: float = 1e-4
    ttc_horizon_s: float = 10.0
    path_overlap_min_area_m2: float = 1e-3
    # D1 safety tag (spec chapter 4): PET < 1 s, TTC < 1.5 s or decel >= 4 m/s^2.
    # ``None`` leaves PET out: between vehicles moving the same way it is just the
    # headway, and headways under 1 s are ordinary driving.
    d1_pet_s: float | None = 1.0
    d1_ttc_s: float = 1.5
    d1_decel_mps2: float = 4.0


DEFAULT_CONFIG = EvidenceConfig()
# Lane changes, merges and cut-ins (B1-B3): spec 3.3 short PET and spec 4 D1.
SAME_DIRECTION_CONFIG = EvidenceConfig(short_pet_s=2.0, d1_pet_s=None)


@dataclass
class PassageInterval:
    """Body occupancy of the region; basis is observed or predicted from route."""

    start: float | None = None
    end: float | None = None
    start_basis: Literal["observed", "predicted"] | None = None
    end_basis: Literal["observed", "predicted"] | None = None
    actual: bool = False

    @property
    def actual_enter(self) -> float | None:
        return self.start if self.start_basis == "observed" else None

    @property
    def actual_exit(self) -> float | None:
        return self.end if self.actual_enter is not None and self.end_basis == "observed" else None


@dataclass(frozen=True)
class IntervalDetail:
    """Traceable record for one examined interval or phase."""

    start: int
    end: int
    kind: str = ""
    accepted: bool = False
    reason: RejectionReason | None = None
    e_before: float | None = None  # seconds; arrival minus opponent exit, before the change
    e_after: float | None = None  # seconds; same after the change
    exit_basis: str | None = None  # "observed" or "predicted"
    explanations: tuple[str, ...] = ()  # non-opponent explanations present
    speed_drop_mps: float | None = None
    duration_s: float | None = None
    wait_for_opponent_s: float | None = None
    released_after_other: bool | None = None
    actual_speed_mps: float | None = None
    accel_mps2: float | None = None


@dataclass(frozen=True)
class Finding:
    """Outcome of one evidence kind; details keep per-interval traceability."""

    accepted: bool
    kind: str = ""
    runs: tuple[tuple[int, int], ...] = ()  # accepted steps, inclusive
    rejection: RejectionReason | None = None
    value: float | None = None  # duration or speed drop tested by the rule
    e_before: float | None = None
    e_after: float | None = None
    exit_basis: str | None = None
    explanations: tuple[str, ...] = ()
    details: tuple[IntervalDetail, ...] = ()
    wait_for_opponent_s: float | None = None
    released_after_other: bool | None = None


@dataclass
class OpponentAssessment:
    """Per-opponent conflict, passage, evidence and difficulty values."""

    subject: int
    opponent: int
    opponent_id: int
    subject_id: int
    object_type: AgentType
    region: np.ndarray
    conflict_runs: list[tuple[int, int]] = field(default_factory=list)
    t_start: float | None = None
    subject_interval: PassageInterval | None = None
    opponent_interval: PassageInterval | None = None
    passed_before_subject: bool | None = None
    pet: float | None = None
    evidence: list[Evidence] = field(default_factory=list)
    rejected: dict[Evidence, RejectionReason] = field(default_factory=dict)
    # Fitted speed-phase summaries (kept for existing callers/tests).
    subject_slow_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    subject_decel_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    subject_stop_intervals: list[tuple[int, int]] = field(default_factory=list)
    opponent_slow_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    opponent_decel_intervals: list[tuple[int, int, float]] = field(default_factory=list)
    t_decision_candidates: list[int] = field(default_factory=list)
    wait_time: float | None = None
    yield_evidence: YieldEvidence = YieldEvidence.NONE
    required_decel: float | None = None
    min_ttc: float | None = None
    max_decel: float | None = None
    subject_max_decel: float | None = None
    aborted: bool = False
    eligibility_rejection: RejectionReason | None = None
    # Maximum deceleration accepted as evidence with this opponent (negative m/s^2).
    subject_evidence_max_decel: float | None = None
    opponent_evidence_max_decel: float | None = None
    findings: dict[Evidence, Finding] = field(default_factory=dict)
    exit_basis: str | None = None

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence)


@dataclass
class EventSummary:
    """Event-level values ready to pass to ``events.Event``."""

    t_start: int | None = None
    t_decision: int | None = None
    t_conflict: int | None = None
    t_end: int | None = None
    outcome: Outcome = Outcome.UNRESOLVED
    yield_evidence: YieldEvidence = YieldEvidence.NONE
    min_pet: float | None = None
    min_ttc: float | None = None
    subject_max_decel: float | None = None
    required_decel: float | None = None
    wait_time: float | None = None
    rejected_gaps: int | None = None
    accepted_gap: float | None = None
    num_opponents: int | None = None
    opponents: list[Opponent] = field(default_factory=list)
    assessments: list[OpponentAssessment] = field(default_factory=list)

    def to_event_kwargs(self) -> dict[str, Any]:
        return {
            k: getattr(self, k)
            for k in (
                "opponents",
                "t_start",
                "t_decision",
                "t_conflict",
                "t_end",
                "outcome",
                "yield_evidence",
                "min_pet",
                "min_ttc",
                "subject_max_decel",
                "required_decel",
                "wait_time",
                "rejected_gaps",
                "accepted_gap",
                "num_opponents",
            )
        }
