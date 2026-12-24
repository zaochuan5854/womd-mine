"""Types, thresholds and rejection reasons for per-opponent evidence (spec 3.2-3.6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from womomine import behavior, kinematics
from womomine.events import Evidence, Opponent, Outcome, YieldEvidence
from womomine.types import AgentType

N_STEPS = 91


class RejectionReason(StrEnum):
    """Fixed, aggregatable reasons for rejecting an evidence candidate."""

    RED_SIGNAL = "red_signal"
    STOP_SIGN = "stop_sign"
    LEADER = "leader"
    OTHER_OPPONENT = "other_opponent"
    LAUNCHING = "launching"
    OPPONENT_ALREADY_CLEARED = "opponent_already_cleared"
    OUTSIDE_CONFLICT = "outside_conflict"
    NO_PATH_OVERLAP = "no_path_overlap"
    OPPONENT_HELD_BY_SIGNAL = "opponent_held_by_signal"
    NO_CONFLICT = "no_conflict"
    INFERRED_ONLY = "inferred_only"


_REASON_PRIORITY = {
    RejectionReason.NO_PATH_OVERLAP: 0,
    RejectionReason.OPPONENT_HELD_BY_SIGNAL: 1,
    RejectionReason.RED_SIGNAL: 2,
    RejectionReason.STOP_SIGN: 3,
    RejectionReason.LAUNCHING: 4,
    RejectionReason.LEADER: 5,
    RejectionReason.OTHER_OPPONENT: 6,
    RejectionReason.OPPONENT_ALREADY_CLEARED: 7,
    RejectionReason.OUTSIDE_CONFLICT: 8,
    RejectionReason.INFERRED_ONLY: 9,
}


@dataclass(frozen=True)
class EvidenceConfig:
    """Thresholds with units (initial values, tuned on training only)."""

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
    decel_mps2: float = 1.5
    decel_window_s: float = 0.5
    short_pet_s: float = 3.0
    reaction_grace_s: float = 1.0
    free_flow_accel_mps2: float = 1.5
    free_flow_moving_speed_mps: float = 2.0
    default_speed_limit_mps: float = 13.4
    launch_noise_mps: float = 0.15
    launch_lookahead_s: float = 1.0
    launch_min_rise_mps: float = 0.12
    signal_release_grace_s: float = 1.0
    stop_sign_normal_wait_s: float = 1.5
    stop_sign_decel_lookback_s: float = 1.5
    stop_sign_near_m: float = 12.0
    other_opponent_margin_steps: float = 1.0
    yield_overlap_s: float = 3.0
    abort_reversal_m: float = 1.0
    route_sample_m: float = 0.5
    area_eps_m2: float = 1e-4
    ttc_horizon_s: float = 10.0
    path_overlap_min_area_m2: float = 1e-3
    # D1 safety tag (spec chapter 4): PET < 1 s, TTC < 1.5 s or decel >= 4 m/s^2.
    d1_pet_s: float = 1.0
    d1_ttc_s: float = 1.5
    d1_decel_mps2: float = 4.0


DEFAULT_CONFIG = EvidenceConfig()


@dataclass
class PassageInterval:
    """Body occupancy of the region; basis is observed or route-inferred."""

    start: float | None = None
    end: float | None = None
    start_basis: Literal["observed", "inferred"] | None = None
    end_basis: Literal["observed", "inferred"] | None = None
    actual: bool = False

    @property
    def actual_enter(self) -> float | None:
        return self.start if self.start_basis == "observed" else None

    @property
    def actual_exit(self) -> float | None:
        return self.end if self.actual_enter is not None and self.end_basis == "observed" else None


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
    findings: dict[Evidence, Any] = field(default_factory=dict)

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


def _bcfg(cfg: EvidenceConfig) -> behavior.BehaviorConfig:
    return behavior.BehaviorConfig(
        dt=cfg.dt,
        max_gap_s=cfg.max_gap_s,
        slow_speed_mps=cfg.slow_speed_mps,
        slow_min_duration_s=cfg.slow_min_s,
        decel_threshold_mps2=cfg.decel_mps2,
        decel_window_s=cfg.decel_window_s,
        free_flow_accel_mps2=cfg.free_flow_accel_mps2,
        free_flow_moving_speed_mps=cfg.free_flow_moving_speed_mps,
        default_speed_limit_mps=cfg.default_speed_limit_mps,
    )
