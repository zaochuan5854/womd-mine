"""Compiled numeric loops over plain arrays (see docs/performance.md).

Nothing here knows about scenarios, lanes or thresholds. Callers go through
``geometry`` and ``kinematics``, which check inputs and name the question.
"""
