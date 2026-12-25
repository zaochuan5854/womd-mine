"""Relations between two junction passes (A4's arrival condition)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from womdmine.junction_pairs import is_stop_sign_order

INF = float("inf")


def _pass(arrive=None, *, bounds=None, depart=None, enter=None, exit_=None, stopped=True, **kw):
    values = dict(
        has_stop_sign=True,
        has_signal=False,
        intersection_has_signal=False,
        t_arrive=arrive,
        arrive_bounds=bounds or (float(arrive), float(arrive)),
        t_depart=depart,
        t_enter=enter,
        t_exit=exit_,
        arrived_by_stop=arrive is not None and stopped,
    )
    values.update(kw)
    return SimpleNamespace(**values)


BEFORE = (-INF, 0.0)  # first seen past the line
AFTER = (91.0, INF)  # never got there


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (_pass(10, depart=20), _pass(40, depart=60), True),  # exactly 3.0 s
        (_pass(10, depart=20), _pass(41, depart=60), False),  # gone before
        (_pass(10, depart=50), _pass(45, depart=60), True),  # still waiting
        (_pass(bounds=BEFORE), _pass(20, depart=40), True),  # gap may be 2 s
        (_pass(bounds=BEFORE), _pass(50, depart=60), False),  # gap over 5 s
        (_pass(20, depart=None), _pass(bounds=AFTER), True),  # waits to the end
        (_pass(20, depart=30), _pass(bounds=AFTER), False),  # left long before
        (_pass(10), _pass(12, has_stop_sign=False), False),
        (_pass(10), _pass(12, intersection_has_signal=True), False),
    ],
)
def test_stop_sign_order_with_known_and_censored_arrivals(a, b, expected):
    assert is_stop_sign_order(a, b, 3.0) is expected
    assert is_stop_sign_order(b, a, 3.0) is expected
