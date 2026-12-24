from __future__ import annotations

import copy

import numpy as np
import pytest

from tests.test_encounter import _cross_encounter, _cross_scene, _ctx
from tests.test_events import make_event
from womomine import synth
from womomine.encounter import assess, build_event
from womomine.evidence.score import DEFAULT_SCORE_CONFIG
from womomine.track_quality import jump_steps


def _straight(speeds: np.ndarray) -> np.ndarray:
    x = np.concatenate([[0.0], np.cumsum(speeds * 0.1)])
    return np.stack([x, np.zeros_like(x)], axis=1)


def test_leap_to_another_object_is_found_at_its_step():
    xy = _straight(np.full(90, 10.0))
    xy[40:] += [0.0, 38.0]
    assert jump_steps(xy, np.ones(91, dtype=bool)).tolist() == [40]


def test_there_and_back_is_found_twice():
    xy = _straight(np.full(90, 10.0))
    xy[40:42] += [5.0, 0.0]
    assert jump_steps(xy, np.ones(91, dtype=bool)).tolist() == [40, 42]


def test_hard_braking_fast_driving_and_tight_turns_are_not_leaps():
    valid = np.ones(91, dtype=bool)
    braking = np.maximum(30.0 - 9.0 * 0.1 * np.arange(90), 0.0)
    assert jump_steps(_straight(braking), valid).size == 0
    angle = np.linspace(0.0, 4.0 * np.pi, 91)
    circle = 5.0 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    assert jump_steps(circle, valid).size == 0


def test_movement_across_an_unobserved_stretch_is_not_a_leap():
    xy = _straight(np.full(90, 15.0))
    valid = np.ones(91, dtype=bool)
    valid[30:50] = False
    xy[30:50] = 0.0
    assert jump_steps(xy, valid).size == 0
    assert jump_steps(xy, np.zeros(91, dtype=bool)).size == 0


def _event(scn):
    ctx = _ctx(scn)
    return build_event(ctx, assess(ctx, _cross_encounter(scn)))


def test_leap_in_the_conflict_lowers_the_score_but_keeps_the_event():
    scn = _cross_scene(synth.constant_speed(8.0), synth.constant_speed(8.0), oy=-22.0)
    clean = _event(scn)
    assert clean.track_jump is False

    # One displaced sample long before the passage leaves the evidence as it was.
    early = copy.deepcopy(scn)
    early.agents.xy[1, 2] += [0.0, -30.0]
    flagged = _event(early)
    assert flagged.track_jump is True
    assert flagged.to_dict()["track_jump"] is True
    assert flagged.score == pytest.approx(
        clean.score * DEFAULT_SCORE_CONFIG.track_jump_factor, abs=0.02
    )

    # The later track decides the route, so a leap after the passage counts too.
    late = copy.deepcopy(scn)
    late.agents.xy[1, 85:] += [0.0, 30.0]
    assert _event(late).track_jump is True


def test_leap_long_before_the_conflict_is_ignored():
    scn = _cross_scene(synth.constant_speed(5.0), synth.constant_speed(8.0), oy=-70.0)
    scn.agents.xy[1, 0] += [0.0, -30.0]
    ctx = _ctx(scn)
    assessed = assess(ctx, _cross_encounter(scn))
    assert assessed.assessments[0].conflict_runs[0][0] > 11
    assert build_event(ctx, assessed).track_jump is False


def test_the_flag_is_not_part_of_the_event_identity():
    event = make_event()
    assert make_event(track_jump=True).event_id == event.event_id
