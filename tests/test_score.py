from __future__ import annotations

import numpy as np
import pytest

from womdmine.events import Evidence, IntentSource
from womdmine.evidence import (
    EvidenceConfig,
    OpponentAssessment,
    PassageInterval,
    score_opponent,
    score_parts,
)
from womdmine.evidence.score import DEFAULT_SCORE_CONFIG
from womdmine.types import AgentType


def _interval(basis: str = "observed") -> PassageInterval:
    return PassageInterval(
        start=10.0,
        end=20.0,
        start_basis=basis,
        end_basis=basis,
        actual=(basis == "observed"),
    )


def _assessment(
    *,
    evidence: dict[Evidence, object] | None = None,
    object_type: AgentType = AgentType.VEHICLE,
    subject_interval: PassageInterval | None = None,
    opponent_interval: PassageInterval | None = None,
) -> OpponentAssessment:
    return OpponentAssessment(
        subject=0,
        opponent=1,
        opponent_id=200,
        subject_id=100,
        object_type=object_type,
        region=np.zeros((3, 2), dtype=np.float64),
        subject_interval=subject_interval if subject_interval is not None else _interval(),
        opponent_interval=(
            opponent_interval if opponent_interval is not None else _interval()
        ),
        findings={} if evidence is None else dict(evidence),  # type: ignore[arg-type]
    )


def _finding(
    *,
    accepted: bool = True,
    value: float | None = None,
    e_before: float | None = 0.0,
    e_after: float | None = 0.0,
    explanations: tuple[str, ...] = (),
):
    from womdmine.evidence.types import Finding

    return Finding(
        accepted=accepted,
        value=value,
        e_before=e_before,
        e_after=e_after,
        explanations=explanations,
    )


def test_threshold_exactly_gives_half_magnitude():
    for evidence, value in (
        (Evidence.SUBJECT_DECEL, 1.5),
        (Evidence.SUBJECT_STOPPED, 1.0),
    ):
        assessment = _assessment(evidence={evidence: _finding(value=value)})
        parts = score_parts(assessment, EvidenceConfig(), IntentSource.OBSERVED)
        assert parts.subject_reaction == pytest.approx(0.375)
        assert parts.score == pytest.approx(0.375)
    # Opponent deceleration uses its agent-type threshold.
    ped = _assessment(
        object_type=AgentType.PEDESTRIAN,
        evidence={Evidence.OPPONENT_DECEL: _finding(value=0.7)},
    )
    assert score_opponent(ped, EvidenceConfig(), IntentSource.OBSERVED) == pytest.approx(0.375)
    cyc = _assessment(
        object_type=AgentType.CYCLIST,
        evidence={Evidence.OPPONENT_DECEL: _finding(value=1.0)},
    )
    assert score_opponent(cyc, EvidenceConfig(), IntentSource.OBSERVED) == pytest.approx(0.375)


def test_smaller_pet_and_longer_wait_and_bigger_drop_score_higher():
    cfg = EvidenceConfig()
    p_small = _assessment(evidence={Evidence.SHORT_PET: _finding(value=0.5)})
    p_large = _assessment(evidence={Evidence.SHORT_PET: _finding(value=1.5)})
    assert score_opponent(p_small, cfg, IntentSource.OBSERVED) > score_opponent(
        p_large, cfg, IntentSource.OBSERVED
    )
    assert score_opponent(p_small, cfg, IntentSource.OBSERVED) == pytest.approx(
        0.7 * 9.0 / (9.0 + 0.25)
    )

    w_short = _assessment(evidence={Evidence.SUBJECT_STOPPED: _finding(value=1.2)})
    w_long = _assessment(evidence={Evidence.SUBJECT_STOPPED: _finding(value=3.0)})
    assert score_opponent(w_long, cfg, IntentSource.OBSERVED) > score_opponent(
        w_short, cfg, IntentSource.OBSERVED
    )
    d_small = _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=1.6)})
    d_large = _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=4.0)})
    assert score_opponent(d_large, cfg, IntentSource.OBSERVED) > score_opponent(
        d_small, cfg, IntentSource.OBSERVED
    )


def test_pet_limit_comes_from_config():
    cfg = EvidenceConfig(short_pet_s=2.0)
    assessment = _assessment(evidence={Evidence.SHORT_PET: _finding(value=0.5)})
    assert score_opponent(assessment, cfg, IntentSource.OBSERVED) == pytest.approx(
        0.7 * 4.0 / (4.0 + 0.25)
    )


def test_explanation_predicted_passage_and_inferred_intent_reduce_score():
    cfg = EvidenceConfig()
    base = _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5)})
    explained = _assessment(
        evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5, explanations=("leader",))}
    )
    base_score = score_opponent(base, cfg, IntentSource.OBSERVED)
    explained_score = score_opponent(explained, cfg, IntentSource.OBSERVED)
    assert explained_score == pytest.approx(base_score * 0.7)

    predicted_other = _assessment(
        evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5)},
        opponent_interval=_interval("predicted"),
    )
    assert score_opponent(predicted_other, cfg, IntentSource.OBSERVED) == pytest.approx(
        base_score * 0.8
    )

    predicted_subject = _assessment(
        evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5)},
        subject_interval=_interval("predicted"),
    )
    assert score_opponent(predicted_subject, cfg, IntentSource.OBSERVED) == pytest.approx(
        base_score * 0.9
    )
    assert score_opponent(predicted_subject, cfg, IntentSource.DEDICATED_LANE) == pytest.approx(
        base_score * 0.9
    )
    assert score_opponent(predicted_subject, cfg, IntentSource.INFERRED) == pytest.approx(
        base_score * 0.7
    )
    # Observed entry keeps M=1 even when the route was inferred.
    assert score_opponent(base, cfg, IntentSource.INFERRED) == pytest.approx(base_score)


def test_waiting_subject_is_not_penalized_by_its_own_unseen_passage_in_c():
    assessment = _assessment(
        evidence={Evidence.SUBJECT_STOPPED: _finding(value=1.0)},
        subject_interval=_interval("predicted"),
        opponent_interval=_interval("observed"),
    )
    parts = score_parts(assessment, EvidenceConfig(), IntentSource.OBSERVED)
    # The subject reacted and the opponent actually passed: C=1 for the subject.
    assert parts.subject_reaction_parts.passage_factor == 1.0
    assert parts.subject_reaction == pytest.approx(0.375)
    # Its own passage only affects M.
    assert parts.route_certainty == pytest.approx(0.9)
    assert parts.score == pytest.approx(0.375 * 0.9)
    # The opposite side's reaction uses the subject's predicted passage.
    opponent_reacts = _assessment(
        evidence={Evidence.OPPONENT_STOPPED: _finding(value=1.0)},
        subject_interval=_interval("predicted"),
        opponent_interval=_interval("observed"),
    )
    opp_parts = score_parts(opponent_reacts, EvidenceConfig(), IntentSource.OBSERVED)
    assert opp_parts.opponent_reaction_parts.passage_factor == pytest.approx(0.8)


def test_same_side_stop_and_decel_use_max_not_sum():
    both = _assessment(
        evidence={
            Evidence.SUBJECT_STOPPED: _finding(value=3.0),
            Evidence.SUBJECT_DECEL: _finding(value=1.5),
        }
    )
    only_stop = _assessment(
        evidence={
            Evidence.SUBJECT_STOPPED: _finding(value=3.0),
        }
    )
    assert score_opponent(both, EvidenceConfig(), IntentSource.OBSERVED) == pytest.approx(
        score_opponent(only_stop, EvidenceConfig(), IntentSource.OBSERVED)
    )
    parts = score_parts(both, EvidenceConfig(), IntentSource.OBSERVED)
    assert parts.subject_reaction == pytest.approx(0.75 * 0.75)
    assert parts.subject_reaction_parts.evidence is Evidence.SUBJECT_STOPPED


def test_distinct_reasons_combine_as_complement_and_aborted():
    assessment = _assessment(
        evidence={
            Evidence.SUBJECT_DECEL: _finding(value=1.5),  # 0.375
            Evidence.OPPONENT_DECEL: _finding(value=1.5),  # 0.375
            Evidence.SHORT_PET: _finding(value=1.0),  # 0.7*9/10=0.63
            Evidence.ABORTED: _finding(value=5.0),
        }
    )
    parts = score_parts(assessment, EvidenceConfig(), IntentSource.OBSERVED)
    assert parts.subject_reaction == pytest.approx(0.375)
    assert parts.opponent_reaction == pytest.approx(0.375)
    assert parts.short_pet == pytest.approx(0.63)
    assert parts.aborted == pytest.approx(0.8)
    expected_i = 1.0 - (1 - 0.375) * (1 - 0.375) * (1 - 0.63) * (1 - 0.8)
    assert parts.interaction == pytest.approx(expected_i)
    assert parts.score == pytest.approx(expected_i)


def test_missing_or_negative_values_are_zero_and_score_stays_in_range():
    cfg = EvidenceConfig()
    empty = _assessment()
    assert score_opponent(empty, cfg, IntentSource.OBSERVED) == 0.0
    missing = _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=None)})
    assert score_opponent(missing, cfg, IntentSource.OBSERVED) == 0.0
    negative = _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=-2.0)})
    assert score_opponent(negative, cfg, IntentSource.OBSERVED) == 0.0
    rejected = _assessment(
        evidence={Evidence.SUBJECT_DECEL: _finding(accepted=False, value=5.0)}
    )
    assert score_opponent(rejected, cfg, IntentSource.OBSERVED) == 0.0

    for e_after in (-1e6, 0.0, 1e6):
        extreme = _assessment(
            evidence={
                Evidence.SUBJECT_DECEL: _finding(value=1e9, e_after=e_after),
                Evidence.OPPONENT_STOPPED: _finding(value=1e9, e_after=e_after),
                Evidence.SHORT_PET: _finding(value=0.0),
                Evidence.ABORTED: _finding(value=1.0),
            }
        )
        score = score_opponent(extreme, cfg, IntentSource.INFERRED)
        assert 0.0 <= score <= 1.0


def test_effect_necessity_neutral_defaults_and_explanations():
    cfg = EvidenceConfig()
    neutral = _assessment(
        evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5, e_before=0.0, e_after=None)}
    )
    parts = score_parts(neutral, cfg, IntentSource.OBSERVED)
    assert parts.subject_reaction_parts.effect == pytest.approx(0.5)
    assert parts.subject_reaction == pytest.approx(0.375)

    inside = score_parts(
        _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5, e_before=1.0)}),
        cfg,
        IntentSource.OBSERVED,
    )
    outside = score_parts(
        _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5, e_before=4.0)}),
        cfg,
        IntentSource.OBSERVED,
    )
    assert inside.subject_reaction_parts.necessity == pytest.approx(1.0)
    assert outside.subject_reaction_parts.necessity == pytest.approx(0.5)
    negative_outside = score_parts(
        _assessment(evidence={Evidence.SUBJECT_DECEL: _finding(value=1.5, e_before=-4.0)}),
        cfg,
        IntentSource.OBSERVED,
    )
    assert negative_outside.subject_reaction_parts.necessity == pytest.approx(0.5)
    assert DEFAULT_SCORE_CONFIG.neutral_effect == pytest.approx(0.5)
