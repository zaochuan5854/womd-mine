"""Signal control that applies to a turning vehicle (spec 3.6)."""

from __future__ import annotations

from womomine.context import ScenarioContext
from womomine.maneuvers.turns import Turn
from womomine.signals import SignalClassification


def turn_signal_control(
    ctx: ScenarioContext, turn: Turn, *, t_start: int, t_decision: int | None
) -> SignalClassification:
    """Control in force when the subject made its choice.

    ``t_decision`` is ``None`` for subjects still waiting at the end; the state
    during the wait then counts. Later signal changes never overwrite it. This
    function collects the inputs (subject lane, opposing through lanes, waiting
    position) and leaves the rules to ``signals.classify_signal_control``.
    """
    raise NotImplementedError
