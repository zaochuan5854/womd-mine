"""What a vehicle did, independent of any opponent.

Modules here report facts about one agent (a turn, a lane change, a merge).
They never decide whether the maneuver was affected by somebody else; that is
the job of ``womomine.evidence``.

Nothing is dropped silently: a maneuver that narrowly fails a check is returned
with that check named in ``doubts``. Detectors use only clear cases for events
and the doubtful ones for near misses, so the choice stays visible to them.
"""
