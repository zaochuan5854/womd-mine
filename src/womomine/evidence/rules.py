"""One function per kind of evidence in spec 3.3.

Each rule answers one question from facts already computed by ``motion`` and
``timing``. Rules do not read trajectories and do not call each other.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from womomine.geometry import true_runs

from .motion import AgentMotion
from .timing import PairTiming
from .types import _REASON_PRIORITY, N_STEPS, EvidenceConfig, RejectionReason


@dataclass(frozen=True)
class Finding:
    """Outcome of one rule. ``rejection`` is None when accepted or not applicable."""

    accepted: bool
    runs: tuple[tuple[int, int], ...] = ()  # accepted steps, inclusive
    rejection: RejectionReason | None = None
    value: float | None = None  # duration, deceleration or PET that was tested


def _last_window(timing: PairTiming) -> int:
    hits = np.flatnonzero(timing.window)
    return int(hits[-1]) if hits.size else -1


def _outside_reason(raw_mask: np.ndarray, base: np.ndarray, timing: PairTiming) -> RejectionReason:
    raw = raw_mask & base
    if not np.any(raw):
        return RejectionReason.OUTSIDE_CONFLICT
    steps = np.flatnonzero(raw)
    opp_exit = timing.opponent.actual_exit if timing.opponent is not None else None
    if opp_exit is not None and int(steps.min()) > opp_exit + 1e-09:
        return RejectionReason.OPPONENT_ALREADY_CLEARED
    if int(steps.min()) > _last_window(timing):
        return RejectionReason.OUTSIDE_CONFLICT
    return RejectionReason.OUTSIDE_CONFLICT


def _evaluate(
    raw_mask: np.ndarray,
    base_mask: np.ndarray,
    window_mask: np.ndarray,
    reason_masks: Sequence[tuple[RejectionReason, np.ndarray]],
    min_duration_s: float,
    cfg: EvidenceConfig,
    outside_reason: RejectionReason,
) -> tuple[bool, list[tuple[int, int]], RejectionReason | None] | None:
    raw = raw_mask & base_mask
    if not np.any(raw):
        return None
    cand = raw & window_mask
    if not np.any(cand):
        return (False, [], outside_reason)
    remaining = cand.copy()
    counts: dict[RejectionReason, int] = {}
    for reason, mask in reason_masks:
        hit = remaining & mask
        if np.any(hit):
            counts[reason] = counts.get(reason, 0) + int(np.count_nonzero(hit))
            remaining &= ~mask
    runs = [(a, b) for a, b in true_runs(remaining) if (b - a) * cfg.dt >= min_duration_s - 1e-09]
    if runs:
        return (True, runs, None)
    if counts:
        reason = max(counts.items(), key=lambda kv: (kv[1], -_REASON_PRIORITY.get(kv[0], 99)))[0]
        return (False, [], reason)
    return (False, [], outside_reason)


def _causes_masks(
    motion: AgentMotion, others: np.ndarray, *, include_launching: bool
) -> list[tuple[RejectionReason, np.ndarray]]:
    masks: list[tuple[RejectionReason, np.ndarray]] = [
        (RejectionReason.RED_SIGNAL, motion.causes[RejectionReason.RED_SIGNAL]),
        (RejectionReason.STOP_SIGN, motion.causes[RejectionReason.STOP_SIGN]),
    ]
    if include_launching:
        masks.append((RejectionReason.LAUNCHING, motion.causes[RejectionReason.LAUNCHING]))
    masks.extend(
        [
            (RejectionReason.LEADER, motion.causes[RejectionReason.LEADER]),
            (RejectionReason.OTHER_OPPONENT, others),
        ]
    )
    return masks


def _unexplained(
    motion: AgentMotion,
    timing: PairTiming,
    others: np.ndarray,
    base: np.ndarray,
    *,
    launching: bool,
) -> tuple[np.ndarray, list[tuple[RejectionReason, np.ndarray]]]:
    raw = motion.slow if launching else motion.braking
    remaining = raw & base & timing.window
    masks = _causes_masks(motion, others, include_launching=launching)
    for _reason, mask in masks:
        remaining &= ~mask
    return remaining, masks


def _opponent_role(motion: AgentMotion, timing: PairTiming) -> bool:
    if timing.subject_agent >= 0 or timing.opponent_agent >= 0:
        return motion.agent == timing.opponent_agent and motion.agent != timing.subject_agent
    return False


def _slow_base(motion: AgentMotion, timing: PairTiming) -> np.ndarray:
    passage = timing.opponent if _opponent_role(motion, timing) else timing.subject
    if passage is not None and passage.actual_enter is not None:
        t = np.arange(N_STEPS, dtype=np.float64)
        return motion.valid & (t < passage.actual_enter - 1e-09)
    return motion.valid.copy()


def slowed_or_stopped(
    motion: AgentMotion, timing: PairTiming, others: np.ndarray, config: EvidenceConfig
) -> Finding:
    """Did the agent wait in front of the region because of the other one?

    ``others`` marks steps already explained by a more urgent third agent.
    """
    base = _slow_base(motion, timing)
    outside = _outside_reason(motion.slow, base, timing)
    masks = _causes_masks(motion, others, include_launching=True)
    res = _evaluate(
        motion.slow,
        base,
        timing.window,
        masks,
        config.slow_min_s,
        config,
        outside,
    )
    remaining, active_masks = _unexplained(motion, timing, others, base, launching=True)
    value: float | None = None
    runs = true_runs(remaining)
    if runs:
        value = max(float((b - a) * config.dt) for a, b in runs)
    if res is None:
        return Finding(False, (), None, value)
    ok, accepted_runs, reason = res
    return Finding(ok, tuple(accepted_runs), reason, value)


def braked(
    motion: AgentMotion, timing: PairTiming, others: np.ndarray, config: EvidenceConfig
) -> Finding:
    """Did the agent brake because of the other one?"""
    base = motion.valid
    outside = _outside_reason(motion.braking, base, timing)
    masks = _causes_masks(motion, others, include_launching=False)
    res = _evaluate(
        motion.braking,
        base,
        timing.window,
        masks,
        0.0,
        config,
        outside,
    )
    remaining, _ = _unexplained(motion, timing, others, base, launching=False)
    value: float | None = None
    if np.any(remaining):
        finite = motion.accel[remaining & np.isfinite(motion.accel)]
        if finite.size:
            value = float(-np.min(finite))
    if res is None:
        return Finding(False, (), None, value)
    ok, accepted_runs, reason = res
    return Finding(ok, tuple(accepted_runs), reason, value)


def short_pet(
    subject: AgentMotion, opponent: AgentMotion, timing: PairTiming, config: EvidenceConfig
) -> Finding:
    """Did both really pass within the threshold, not timed by a signal or sign?"""
    pet = timing.pet
    if pet is not None and pet < config.short_pet_s - 1e-09:
        opp_arrival_delayed_by_signal = False
        rejection: RejectionReason | None = None
        subject_pass = timing.subject
        opponent_pass = timing.opponent
        o_enter = opponent_pass.actual_enter if opponent_pass is not None else None
        s_enter = subject_pass.actual_enter if subject_pass is not None else None
        stop_o = opponent.causes[RejectionReason.STOP_SIGN]
        if o_enter is not None:
            lo = max(0, int(np.floor(o_enter)) - int(round(3.0 / config.dt)))
            hi = min(N_STEPS - 1, int(np.ceil(o_enter)))
            if np.any(
                opponent.raw_red[lo : hi + 1]
                & (opponent.speed[lo : hi + 1] < config.slow_speed_mps)
            ):
                opp_arrival_delayed_by_signal = True
            if np.any(stop_o[lo : hi + 1] & (opponent.speed[lo : hi + 1] < config.slow_speed_mps)):
                rejection = RejectionReason.STOP_SIGN
                opp_arrival_delayed_by_signal = True
        subject_signal_delay: RejectionReason | None = None
        if s_enter is not None:
            pre_hi = min(N_STEPS - 1, int(np.floor(s_enter)))
            pre = np.arange(0, pre_hi + 1)
            slow_pre = subject.slow[pre]
            if np.any(slow_pre):
                red_s = subject.causes[RejectionReason.RED_SIGNAL]
                stop_s = subject.causes[RejectionReason.STOP_SIGN]
                if np.all(red_s[pre][slow_pre]):
                    subject_signal_delay = RejectionReason.RED_SIGNAL
                elif np.all(stop_s[pre][slow_pre]):
                    subject_signal_delay = RejectionReason.STOP_SIGN
        zeros = np.zeros(N_STEPS, dtype=bool)
        opp_slow_base = _slow_base(opponent, timing)
        opp_slow = _evaluate(
            opponent.slow,
            opp_slow_base,
            timing.window,
            _causes_masks(opponent, zeros, include_launching=True),
            config.slow_min_s,
            config,
            _outside_reason(opponent.slow, opp_slow_base, timing),
        )
        opp_decel = _evaluate(
            opponent.braking,
            opponent.valid,
            timing.window,
            _causes_masks(opponent, zeros, include_launching=False),
            0.0,
            config,
            _outside_reason(opponent.braking, opponent.valid, timing),
        )
        for ev_eval in (opp_slow, opp_decel):
            if ev_eval is None:
                continue
            ok, _runs, rr = ev_eval
            if not ok and rr in (RejectionReason.RED_SIGNAL, RejectionReason.STOP_SIGN):
                opp_arrival_delayed_by_signal = True
                if rejection is None:
                    rejection = rr
        if opp_arrival_delayed_by_signal:
            if rejection is None:
                rejection = RejectionReason.RED_SIGNAL
        elif subject_signal_delay is not None:
            rejection = subject_signal_delay
        elif (
            subject_pass is not None
            and opponent_pass is not None
            and (subject_pass.start_basis != "observed" or opponent_pass.start_basis != "observed")
        ):
            rejection = RejectionReason.INFERRED_ONLY
        else:
            return Finding(True, timing.conflict_runs, None, float(pet))
        return Finding(False, (), rejection, float(pet))
    reason_sp: RejectionReason | None = None
    if pet is None and timing.subject is not None and timing.opponent is not None:
        reason_sp = RejectionReason.INFERRED_ONLY
    elif pet is not None and pet >= config.short_pet_s - 1e-09 and not np.any(timing.window):
        reason_sp = RejectionReason.OUTSIDE_CONFLICT
    return Finding(False, (), reason_sp, None if pet is None else float(pet))


def aborted(subject: AgentMotion, timing: PairTiming, config: EvidenceConfig) -> Finding:
    """Did the subject give up a movement it had begun during the conflict?"""
    step = timing.gave_up_step
    if step is None:
        return Finding(False)
    grace_steps = int(round(config.reaction_grace_s / config.dt))
    in_window = int(step) <= _last_window(timing) and any(
        a <= int(step) <= b + grace_steps for a, b in timing.conflict_runs
    )
    if not in_window:
        return Finding(False, (), RejectionReason.OUTSIDE_CONFLICT, float(step))
    return Finding(True, (), None, float(step))
