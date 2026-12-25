"""Event schema, JSON Lines I/O, duplicate consolidation, and near misses.

The field set follows docs/event_spec.md chapter 7 exactly. Unavailable values
are stored as ``None`` (JSON ``null``). Categorical fields use ``StrEnum`` and
are validated on construction; numeric fields are finite when present.

Deduplication follows docs/event_spec.md chapter 5:

1. Events with the same subject, type and conflict region are merged and get
   multiple opponents.
2. Different opponents or conflict regions may remain separate events.
3. For the same opponent and region matching several types, the first type in
   ``C3 -> A1..A4 -> A5 -> B2 -> B1 -> B3 -> B4 -> C2 -> C1`` wins and the
   others are recorded in ``also_matches``. D1 is a tag attached to A..C (or a
   standalone type only when nothing else matches).
4. Two subjects in the same interaction each keep their own event and receive
   the same ``interaction_id``.

The conflict region is not part of the chapter 7 output. Detectors may pass an
optional transient ``region`` (polygon / tuple / key) on an event; it is used
for grouping and is not serialized. If omitted, events of the same
subject/type are treated as sharing one region.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint

from womdmine.signals import SignalControl, SignalSource
from womdmine.types import AgentType, SignalState


class EventType(StrEnum):
    A1 = "A1"
    A2 = "A2"
    A3 = "A3"
    A4 = "A4"
    A5 = "A5"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"
    B4 = "B4"
    C1 = "C1"
    C2 = "C2"
    C3 = "C3"
    D1 = "D1"


class Outcome(StrEnum):
    YIELDED = "yielded"
    WENT_FIRST = "went_first"
    ABORTED = "aborted"
    UNRESOLVED = "unresolved"


class YieldEvidence(StrEnum):
    STRONG = "strong"
    WEAK = "weak"
    NONE = "none"


class IntentSource(StrEnum):
    OBSERVED = "observed"
    DEDICATED_LANE = "dedicated_lane"
    INFERRED = "inferred"


class Evidence(StrEnum):
    """Why this opponent counts as a decision (spec 3.3), attributed per opponent."""

    SUBJECT_STOPPED = "subject_stopped"
    SUBJECT_DECEL = "subject_decel"
    OPPONENT_STOPPED = "opponent_stopped"
    OPPONENT_DECEL = "opponent_decel"
    SHORT_PET = "short_pet"
    ABORTED = "aborted"


class ConflictLocation(StrEnum):
    """Where a meeting takes place (A3, C2 and C3).

    A3 distinguishes the crosswalk before/after the turn; C2 reports a
    crosswalk met while going straight as ``crosswalk``.  ``roadway`` is the
    meeting place outside a crosswalk for both.  C3 records the off-road side
    of the access: a driveway, a parking lot, or a curb parking position.
    """

    CROSSWALK = "crosswalk"
    ENTRY_CROSSWALK = "entry_crosswalk"
    EXIT_CROSSWALK = "exit_crosswalk"
    ROADWAY = "roadway"
    DRIVEWAY = "driveway"
    PARKING_LOT = "parking_lot"
    CURB = "curb"


TYPE_PRIORITY: tuple[EventType, ...] = (
    EventType.C3,
    EventType.A1,
    EventType.A2,
    EventType.A3,
    EventType.A4,
    EventType.A5,
    EventType.B2,
    EventType.B1,
    EventType.B3,
    EventType.B4,
    EventType.C2,
    EventType.C1,
    EventType.D1,
)
_TYPE_RANK: dict[EventType, int] = {t: i for i, t in enumerate(TYPE_PRIORITY)}

_MAX_STEP = 90


# ---------------------------------------------------------------------------
# Validation helpers


def _coerce_enum(cls, value, name: str, *, allow_none: bool = False):
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    if isinstance(value, cls):
        return value
    try:
        return cls(value)
    except (ValueError, TypeError) as exc:
        allowed = ", ".join(str(m.value) for m in cls)
        raise ValueError(f"invalid {name} {value!r}; expected one of: {allowed}") from exc


def _check_int(value, name: str, *, nonnegative: bool = False, allow_none: bool = False):
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if nonnegative and out < 0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


def _check_float(value, name: str, *, nonnegative: bool = False, allow_none: bool = True):
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if nonnegative and out < 0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


def _check_bool(value, name: str, *, allow_none: bool = False):
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    if isinstance(value, np.bool_):
        value = bool(value)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _check_score(value, name: str) -> float | None:
    out = _check_float(value, name)
    if out is not None and not (0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be within 0..1, got {out}")
    return out


def _round_score(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def _coerce_agent_type(value, name: str = "object_type") -> AgentType:
    if isinstance(value, AgentType):
        return value
    if isinstance(value, str):
        text = value.strip()
        upper = text.upper()
        if upper.startswith("TYPE_"):
            upper = upper[5:]
        try:
            return AgentType[upper]
        except KeyError as exc:
            raise ValueError(f"invalid {name} {value!r}") from exc
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        try:
            return AgentType(int(value))
        except ValueError as exc:
            raise ValueError(f"invalid {name} {value!r}") from exc
    raise ValueError(f"invalid {name} {value!r}")


def _agent_type_to_str(value: AgentType) -> str:
    return value.name.lower()


def _coerce_signal_state(value, name: str = "signal_state") -> int | None:
    if value is None:
        return None
    if isinstance(value, SignalState):
        return int(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        out = int(value)
        if 0 <= out <= max(int(s) for s in SignalState):
            return out
        raise ValueError(f"invalid {name} {value!r}")
    if isinstance(value, str):
        try:
            return int(SignalState[value])
        except KeyError:
            try:
                return int(SignalState(int(value)))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"invalid {name} {value!r}") from exc
    raise ValueError(f"invalid {name} {value!r}")


# ---------------------------------------------------------------------------
# Opponent


def _ordered_evidence(values: Iterable[Evidence | str]) -> list[Evidence]:
    """Validate, remove duplicates, and return evidence in definition order."""
    found = {_coerce_enum(Evidence, v, "opponent.evidence") for v in values}
    return [e for e in Evidence if e in found]


@dataclass
class Opponent:
    id: int
    object_type: AgentType = AgentType.UNSET
    passed_before_subject: bool | None = None
    pet: float | None = None
    min_ttc: float | None = None
    max_decel: float | None = None
    evidence: list[Evidence] = field(default_factory=list)
    location: ConflictLocation | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        self.id = _check_int(self.id, "opponent.id")
        self.object_type = _coerce_agent_type(self.object_type, "opponent.object_type")
        if self.passed_before_subject is not None:
            self.passed_before_subject = _check_bool(
                self.passed_before_subject, "opponent.passed_before_subject"
            )
        self.pet = _check_float(self.pet, "opponent.pet", nonnegative=True)
        self.min_ttc = _check_float(self.min_ttc, "opponent.min_ttc", nonnegative=True)
        self.max_decel = _check_float(self.max_decel, "opponent.max_decel")
        self.evidence = _ordered_evidence(self.evidence)
        self.location = _coerce_enum(
            ConflictLocation, self.location, "opponent.location", allow_none=True
        )
        self.score = _check_score(self.score, "opponent.score")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "object_type": _agent_type_to_str(self.object_type),
            "passed_before_subject": self.passed_before_subject,
            "pet": self.pet,
            "min_ttc": self.min_ttc,
            "max_decel": self.max_decel,
            "evidence": [str(e.value) for e in self.evidence],
            "location": None if self.location is None else str(self.location.value),
            "score": _round_score(self.score),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Opponent:
        return cls(
            id=data["id"],
            object_type=data.get("object_type", AgentType.UNSET),
            passed_before_subject=data.get("passed_before_subject"),
            pet=data.get("pet"),
            min_ttc=data.get("min_ttc"),
            max_decel=data.get("max_decel"),
            evidence=data.get("evidence") or [],
            location=data.get("location"),
            score=data.get("score"),
        )


# ---------------------------------------------------------------------------
# Event


_EVENT_PUBLIC_FIELDS: tuple[str, ...] = (
    "event_id",
    "interaction_id",
    "split",
    "shard",
    "scenario_id",
    "type",
    "also_matches",
    "subject_id",
    "is_sdc",
    "is_ttp",
    "opponents",
    "t_start",
    "t_decision",
    "t_conflict",
    "t_end",
    "outcome",
    "yield_evidence",
    "score",
    "min_pet",
    "min_ttc",
    "subject_max_decel",
    "required_decel",
    "wait_time",
    "rejected_gaps",
    "accepted_gap",
    "num_opponents",
    "occluded",
    "signal_state",
    "signal_control",
    "signal_source",
    "intent_source",
    "d1_tag",
    "left_censored",
    "right_censored",
    "track_jump",
)


def _region_key(region: Any) -> Any:
    if region is None:
        return None
    if isinstance(region, str | bytes):
        return region
    try:
        arr = np.asarray(region, dtype=np.float64).ravel()
        if arr.size == 0:
            return None
        values = []
        for v in arr.tolist():
            if not math.isfinite(float(v)):
                return "nonfinite"
            values.append(round(float(v), 6))
        return tuple(values)
    except (TypeError, ValueError):
        return (str(type(region)), str(region))


def _compute_interaction_id(
    scenario_id: str, subject_id: int, opponent_ids: Iterable[int]
) -> str:
    participants = sorted({int(subject_id), *(int(v) for v in opponent_ids)})
    raw = json.dumps(
        {"scenario_id": str(scenario_id), "participants": participants},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return "int_" + hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class Event:
    # Identification
    event_id: str = ""
    interaction_id: str = ""
    split: str = ""
    shard: int = 0
    scenario_id: str = ""
    type: EventType = EventType.A1
    also_matches: list[EventType] = field(default_factory=list)
    # Subject
    subject_id: int = 0
    is_sdc: bool = False
    is_ttp: bool = False
    # Opponents
    opponents: list[Opponent] = field(default_factory=list)
    # Time (step number 0..90 at 10 Hz)
    t_start: int | None = None
    t_decision: int | None = None
    t_conflict: int | None = None
    t_end: int | None = None
    # Result
    outcome: Outcome = Outcome.UNRESOLVED
    yield_evidence: YieldEvidence = YieldEvidence.NONE
    # Difficulty
    min_pet: float | None = None
    min_ttc: float | None = None
    subject_max_decel: float | None = None
    required_decel: float | None = None
    wait_time: float | None = None
    rejected_gaps: int | None = None
    accepted_gap: float | None = None
    num_opponents: int | None = None
    occluded: bool | None = None
    # Situation
    signal_state: int | None = None
    signal_control: SignalControl | None = None
    signal_source: SignalSource | None = None
    intent_source: IntentSource | None = None
    d1_tag: bool = False
    # Quality
    left_censored: bool = False
    right_censored: bool = False
    track_jump: bool = False
    # Transient conflict region used for deduplication (not serialized).
    region: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.also_matches, list):
            self.also_matches = list(self.also_matches)
        if not isinstance(self.opponents, list):
            self.opponents = list(self.opponents)
        self.split = str(self.split)
        self.scenario_id = str(self.scenario_id)
        self.shard = _check_int(self.shard, "shard", nonnegative=True)
        self.type = _coerce_enum(EventType, self.type, "type")

        coerced_also: list[EventType] = []
        for item in self.also_matches:
            t = _coerce_enum(EventType, item, "also_matches")
            if t == self.type:
                raise ValueError("also_matches must not include the event's own type")
            if t not in coerced_also:
                coerced_also.append(t)
        self.also_matches = coerced_also

        self.subject_id = _check_int(self.subject_id, "subject_id")
        self.is_sdc = _check_bool(self.is_sdc, "is_sdc")
        self.is_ttp = _check_bool(self.is_ttp, "is_ttp")

        new_opponents: list[Opponent] = []
        seen_ids: set[int] = set()
        for item in self.opponents:
            opp = item if isinstance(item, Opponent) else Opponent.from_dict(item)
            if opp.id in seen_ids:
                raise ValueError(f"duplicate opponent id {opp.id}")
            seen_ids.add(opp.id)
            new_opponents.append(opp)
        self.opponents = new_opponents

        for name in ("t_start", "t_decision", "t_conflict", "t_end"):
            val = _check_int(getattr(self, name), name, allow_none=True)
            if val is not None and not (0 <= val <= _MAX_STEP):
                raise ValueError(f"{name} must be within 0..{_MAX_STEP}, got {val}")
            setattr(self, name, val)
        if self.t_start is not None:
            if self.t_decision is not None and self.t_decision < self.t_start:
                raise ValueError("t_decision must not precede t_start")
            if self.t_conflict is not None and self.t_conflict < self.t_start:
                raise ValueError("t_conflict must not precede t_start")
        if self.t_end is not None:
            for name in ("t_start", "t_decision", "t_conflict"):
                val = getattr(self, name)
                if val is not None and self.t_end < val:
                    raise ValueError(f"t_end must not precede {name}")

        self.outcome = _coerce_enum(Outcome, self.outcome, "outcome")
        self.yield_evidence = _coerce_enum(YieldEvidence, self.yield_evidence, "yield_evidence")

        self.min_pet = _check_float(self.min_pet, "min_pet", nonnegative=True)
        self.min_ttc = _check_float(self.min_ttc, "min_ttc", nonnegative=True)
        self.subject_max_decel = _check_float(self.subject_max_decel, "subject_max_decel")
        self.required_decel = _check_float(self.required_decel, "required_decel")
        self.wait_time = _check_float(self.wait_time, "wait_time", nonnegative=True)
        self.rejected_gaps = _check_int(
            self.rejected_gaps, "rejected_gaps", nonnegative=True, allow_none=True
        )
        self.accepted_gap = _check_float(self.accepted_gap, "accepted_gap", nonnegative=True)
        self.num_opponents = _check_int(
            self.num_opponents, "num_opponents", nonnegative=True, allow_none=True
        )
        self.occluded = _check_bool(self.occluded, "occluded", allow_none=True)

        self.signal_state = _coerce_signal_state(self.signal_state)
        self.signal_control = _coerce_enum(
            SignalControl, self.signal_control, "signal_control", allow_none=True
        )
        self.signal_source = _coerce_enum(
            SignalSource, self.signal_source, "signal_source", allow_none=True
        )
        self.intent_source = _coerce_enum(
            IntentSource, self.intent_source, "intent_source", allow_none=True
        )
        self.d1_tag = _check_bool(self.d1_tag, "d1_tag")
        if self.type == EventType.D1:
            self.d1_tag = True
        self.left_censored = _check_bool(self.left_censored, "left_censored")
        self.right_censored = _check_bool(self.right_censored, "right_censored")
        self.track_jump = _check_bool(self.track_jump, "track_jump")

        if self.event_id is None:
            self.event_id = ""
        if not isinstance(self.event_id, str):
            raise ValueError("event_id must be a string")
        if self.interaction_id is None:
            self.interaction_id = ""
        if not isinstance(self.interaction_id, str):
            raise ValueError("interaction_id must be a string")
        if not self.interaction_id:
            self.interaction_id = _compute_interaction_id(
                self.scenario_id, self.subject_id, (o.id for o in self.opponents)
            )
        if not self.event_id:
            self.event_id = self.compute_event_id()

    @property
    def score(self) -> float | None:
        """Derived from the maximum opponent score; never stored separately."""
        values = [o.score for o in self.opponents if o.score is not None]
        return max(values) if values else None

    def refresh_ids(self, *, interaction: bool = False) -> None:
        """Recompute event_id (and optionally interaction_id) from content."""
        if interaction:
            self.interaction_id = _compute_interaction_id(
                self.scenario_id, self.subject_id, (o.id for o in self.opponents)
            )
        self.event_id = self.compute_event_id()

    def compute_event_id(self) -> str:
        content = self._content_dict()
        raw = json.dumps(
            content,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        return "evt_" + hashlib.sha256(raw).hexdigest()[:16]

    def _content_dict(self) -> dict[str, Any]:
        data = self.to_dict()
        data.pop("event_id", None)
        # How much an event can be trusted is not part of its identity.
        data.pop("score", None)
        data.pop("track_jump", None)
        for opponent in data.get("opponents", ()):
            if isinstance(opponent, dict):
                opponent.pop("score", None)
        return data

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "interaction_id": self.interaction_id,
            "split": self.split,
            "shard": int(self.shard),
            "scenario_id": self.scenario_id,
            "type": str(self.type.value),
            "also_matches": [str(t.value) for t in self.also_matches],
            "subject_id": int(self.subject_id),
            "is_sdc": bool(self.is_sdc),
            "is_ttp": bool(self.is_ttp),
            "opponents": [o.to_dict() for o in self.opponents],
            "t_start": self.t_start,
            "t_decision": self.t_decision,
            "t_conflict": self.t_conflict,
            "t_end": self.t_end,
            "outcome": str(self.outcome.value),
            "yield_evidence": str(self.yield_evidence.value),
            "score": _round_score(self.score),
            "min_pet": self.min_pet,
            "min_ttc": self.min_ttc,
            "subject_max_decel": self.subject_max_decel,
            "required_decel": self.required_decel,
            "wait_time": self.wait_time,
            "rejected_gaps": self.rejected_gaps,
            "accepted_gap": self.accepted_gap,
            "num_opponents": self.num_opponents,
            "occluded": self.occluded,
            "signal_state": self.signal_state,
            "signal_control": (
                None if self.signal_control is None else str(self.signal_control.value)
            ),
            "signal_source": (
                None if self.signal_source is None else str(self.signal_source.value)
            ),
            "intent_source": (
                None if self.intent_source is None else str(self.intent_source.value)
            ),
            "d1_tag": bool(self.d1_tag),
            "left_censored": bool(self.left_censored),
            "right_censored": bool(self.right_censored),
            "track_jump": bool(self.track_jump),
        }

    def to_json(self) -> str:
        return event_to_json(self)

    @classmethod
    def from_json(cls, line: str) -> Event:
        return event_from_json(line)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Event:
        unknown = set(data) - set(_EVENT_PUBLIC_FIELDS) - {"region"}
        if unknown:
            raise ValueError(f"unknown event fields: {sorted(unknown)}")
        kwargs = dict(data)
        # Event.score is derived from opponents; accept and ignore the stored value.
        kwargs.pop("score", None)
        if "type" in kwargs:
            kwargs["type"] = _coerce_enum(EventType, kwargs["type"], "type")
        if "outcome" in kwargs:
            kwargs["outcome"] = _coerce_enum(Outcome, kwargs["outcome"], "outcome")
        if "yield_evidence" in kwargs:
            kwargs["yield_evidence"] = _coerce_enum(
                YieldEvidence, kwargs["yield_evidence"], "yield_evidence"
            )
        if "opponents" in kwargs:
            kwargs["opponents"] = [
                o if isinstance(o, Opponent) else Opponent.from_dict(o)
                for o in kwargs["opponents"]
            ]
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# JSON Lines


def event_to_dict(event: Event) -> dict[str, Any]:
    return event.to_dict()


def event_from_dict(data: dict[str, Any]) -> Event:
    return Event.from_dict(data)


def event_to_json(event: Event) -> str:
    return json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def event_from_json(line: str) -> Event:
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("event JSON line must be an object")
    return Event.from_dict(data)


# Compatibility aliases used by some callers.
dumps_event = event_to_json
loads_event = event_from_json


def write_jsonl(path: str | Path | Any, events: Iterable[Event]) -> int:
    """Write events as JSON Lines (path or text file object). Return count."""
    count = 0
    if hasattr(path, "write"):
        for event in events:
            path.write(event_to_json(event) + "\n")
            count += 1
        return count
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for event in events:
            fh.write(event_to_json(event) + "\n")
            count += 1
    return count


def iter_jsonl(path: str | Path) -> Iterator[Event]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                yield event_from_json(line)
            except Exception as exc:
                raise ValueError(f"{p}:{line_no}: invalid event JSON line: {exc}") from exc


def read_jsonl(path: str | Path) -> list[Event]:
    return list(iter_jsonl(path))


load_jsonl = read_jsonl


# ---------------------------------------------------------------------------
# Near misses


@dataclass
class NearMiss:
    """A candidate that failed at least one detector condition.

    Used to estimate recall: it records the subject, opponent, detector type,
    the conditions that fell short, and the associated numeric values.
    """

    split: str = ""
    shard: int = 0
    scenario_id: str = ""
    subject_id: int = 0
    opponent_id: int | None = None
    type: EventType = EventType.A1
    failed_conditions: list[str] = field(default_factory=list)
    values: dict[str, float | int | None] = field(default_factory=dict)
    score: float | None = None

    def __post_init__(self) -> None:
        self.split = str(self.split)
        self.scenario_id = str(self.scenario_id)
        self.shard = _check_int(self.shard, "shard", nonnegative=True)
        self.subject_id = _check_int(self.subject_id, "subject_id")
        self.opponent_id = _check_int(
            self.opponent_id, "opponent_id", allow_none=True
        )
        self.type = _coerce_enum(EventType, self.type, "type")
        if not isinstance(self.failed_conditions, list):
            self.failed_conditions = list(self.failed_conditions)
        conditions: list[str] = []
        for cond in self.failed_conditions:
            if not isinstance(cond, str) or not cond:
                raise ValueError("failed_conditions items must be non-empty strings")
            conditions.append(cond)
        self.failed_conditions = conditions
        clean_values: dict[str, float | int | None] = {}
        for key, value in dict(self.values).items():
            if not isinstance(key, str):
                raise ValueError("values keys must be strings")
            if value is None:
                clean_values[key] = None
            elif isinstance(value, (bool, np.bool_)):
                raise ValueError(f"values[{key!r}] must be a number or None")
            elif isinstance(value, (int, np.integer)):
                clean_values[key] = int(value)
            else:
                clean_values[key] = _check_float(value, f"values[{key!r}]")
        self.values = clean_values
        self.score = _check_score(self.score, "near_miss.score")

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "shard": int(self.shard),
            "scenario_id": self.scenario_id,
            "subject_id": int(self.subject_id),
            "opponent_id": self.opponent_id,
            "type": str(self.type.value),
            "failed_conditions": list(self.failed_conditions),
            "values": dict(self.values),
            "score": _round_score(self.score),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NearMiss:
        return cls(
            split=data.get("split", ""),
            shard=data.get("shard", 0),
            scenario_id=data.get("scenario_id", ""),
            subject_id=data.get("subject_id", 0),
            opponent_id=data.get("opponent_id"),
            type=data.get("type", EventType.A1),
            failed_conditions=data.get("failed_conditions", []),
            values=data.get("values", {}),
            score=data.get("score"),
        )


def near_miss_to_json(near_miss: NearMiss) -> str:
    return json.dumps(
        near_miss.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def near_miss_from_json(line: str) -> NearMiss:
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("near-miss JSON line must be an object")
    return NearMiss.from_dict(data)


# ---------------------------------------------------------------------------
# Duplicate consolidation (event_spec chapter 5)


def _merged_also_matches(types: Iterable[EventType], own: EventType) -> list[EventType]:
    unique = {t for t in types if t != own}
    return sorted(unique, key=lambda t: _TYPE_RANK[t])


def _merge_decel(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    if a <= 0.0 and b <= 0.0:
        return min(a, b)
    return max(a, b)


def _merge_decel_list(values: list[float]) -> float | None:
    if not values:
        return None
    out = values[0]
    for value in values[1:]:
        out = _merge_decel(out, value)
    return out


def _merge_opponents(existing: dict[int, Opponent], incoming: Opponent) -> None:
    current = existing.get(incoming.id)
    if current is None:
        existing[incoming.id] = replace(incoming)
        return
    if current.object_type == AgentType.UNSET and incoming.object_type != AgentType.UNSET:
        current.object_type = incoming.object_type
    if current.passed_before_subject is None:
        current.passed_before_subject = incoming.passed_before_subject
    if current.pet is None:
        current.pet = incoming.pet
    elif incoming.pet is not None:
        current.pet = min(current.pet, incoming.pet)
    if current.min_ttc is None:
        current.min_ttc = incoming.min_ttc
    elif incoming.min_ttc is not None:
        current.min_ttc = min(current.min_ttc, incoming.min_ttc)
    current.max_decel = _merge_decel(current.max_decel, incoming.max_decel)
    current.evidence = _ordered_evidence([*current.evidence, *incoming.evidence])
    if current.location is None:
        current.location = incoming.location
    if current.score is None:
        current.score = incoming.score
    elif incoming.score is not None:
        current.score = max(current.score, incoming.score)


def _merge_non_none(first, second, *, combine="first"):
    if first is None:
        return second
    if second is None:
        return first
    if combine == "min":
        return min(first, second)
    if combine == "max":
        return max(first, second)
    if combine == "or":
        return bool(first or second)
    return first


def _merge_event_group(events: list[Event], region: Any) -> Event:
    first = events[0]
    if len(events) == 1:
        return first
    opponents: dict[int, Opponent] = {}
    for ev in events:
        for opp in ev.opponents:
            _merge_opponents(opponents, opp)
    all_also = [t for ev in events for t in ev.also_matches]

    def pick_time(name: str, fn):
        vals = [getattr(ev, name) for ev in events if getattr(ev, name) is not None]
        return fn(vals) if vals else None

    occluded_values = [ev.occluded for ev in events if ev.occluded is not None]
    occluded = (
        None
        if not occluded_values
        else any(bool(v) for v in occluded_values)
    )
    ids = {ev.interaction_id for ev in events}
    interaction_id = ids.pop() if len(ids) == 1 else None

    merged = Event(
        split=first.split,
        shard=first.shard,
        scenario_id=first.scenario_id,
        type=first.type,
        also_matches=_merged_also_matches(all_also, first.type),
        subject_id=first.subject_id,
        is_sdc=any(ev.is_sdc for ev in events),
        is_ttp=any(ev.is_ttp for ev in events),
        opponents=[opponents[k] for k in sorted(opponents)],
        t_start=pick_time("t_start", min),
        t_decision=pick_time("t_decision", min),
        t_conflict=pick_time("t_conflict", min),
        t_end=pick_time("t_end", max),
        outcome=next(
            (ev.outcome for ev in events if ev.outcome is not None),
            Outcome.UNRESOLVED,
        ),
        yield_evidence=next(
            (ev.yield_evidence for ev in events if ev.yield_evidence is not None),
            YieldEvidence.NONE,
        ),
        min_pet=pick_time("min_pet", min),
        min_ttc=pick_time("min_ttc", min),
        subject_max_decel=pick_time("subject_max_decel", _merge_decel_list),
        required_decel=pick_time("required_decel", _merge_decel_list),
        wait_time=pick_time("wait_time", max),
        rejected_gaps=pick_time("rejected_gaps", max),
        accepted_gap=pick_time("accepted_gap", min),
        num_opponents=len(opponents),
        occluded=occluded,
        signal_state=next(
            (ev.signal_state for ev in events if ev.signal_state is not None), None
        ),
        signal_control=next(
            (ev.signal_control for ev in events if ev.signal_control is not None), None
        ),
        signal_source=next(
            (ev.signal_source for ev in events if ev.signal_source is not None), None
        ),
        intent_source=next(
            (ev.intent_source for ev in events if ev.intent_source is not None), None
        ),
        d1_tag=any(ev.d1_tag for ev in events),
        left_censored=any(ev.left_censored for ev in events),
        right_censored=any(ev.right_censored for ev in events),
        track_jump=any(ev.track_jump for ev in events),
        region=region if region is not None else first.region,
        interaction_id=interaction_id or "",
    )
    return merged


@dataclass(frozen=True)
class RegionMatchConfig:
    """When two conflict regions count as the same place (event_spec chapter 5).

    Regions differ slightly for every opponent, so equality is by overlap.
    """

    min_overlap_ratio: float = 0.3  # intersection area / smaller area
    max_centroid_distance_m: float = 3.0  # about one lane width


REGION_MATCH = RegionMatchConfig()


def _region_polygon(region: Any) -> Any:
    if region is None or isinstance(region, str | bytes):
        return None
    try:
        arr = np.asarray(region, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0 or not np.isfinite(arr).all():
        return None
    return MultiPoint(arr).convex_hull


def _same_region(a: Any, b: Any, config: RegionMatchConfig) -> bool:
    if a.centroid.distance(b.centroid) <= config.max_centroid_distance_m:
        return True
    smaller = min(a.area, b.area)
    return smaller > 0 and a.intersection(b).area / smaller >= config.min_overlap_ratio


def deduplicate_events(
    events: Iterable[Event], config: RegionMatchConfig = REGION_MATCH
) -> list[Event]:
    """Apply chapter 5 consolidation, treating overlapping regions as one place.

    Regions of the same subject are grouped by overlap (transitively). Events
    without a region only match other events without one.
    """
    source = list(events)
    clusters: dict[tuple, list[tuple[str, Any, list[Any]]]] = {}
    originals: dict[str, Any] = {}
    labelled: list[Event] = []
    for ev in source:
        polygon = _region_polygon(ev.region)
        if polygon is None:
            labelled.append(ev)
            continue
        key = (ev.split, ev.shard, ev.scenario_id, ev.subject_id)
        groups = clusters.setdefault(key, [])
        hits = [g for g in groups if any(_same_region(polygon, q, config) for q in g[2])]
        if hits:
            label, _, members = hits[0]
            members.append(polygon)
            for other in hits[1:]:  # this region bridges formerly separate groups
                members.extend(other[2])
                groups.remove(other)
                labelled = [
                    replace(e, region=label)
                    if isinstance(e.region, str) and e.region == other[0]
                    else e
                    for e in labelled
                ]
        else:
            label = f"region:{len(originals)}"
            originals[label] = ev.region
            groups.append((label, ev.region, [polygon]))
        labelled.append(replace(ev, region=label))
    result = _deduplicate_labelled(labelled)
    restored = (
        replace(ev, region=originals[ev.region])
        if isinstance(ev.region, str) and ev.region in originals
        else ev
        for ev in result
    )
    return link_interactions(_best_of_same_id(restored))


def _best_of_same_id(events: Iterable[Event]) -> list[Event]:
    """Keep the highest score among events equal in everything but the region."""
    best: dict[str, Event] = {}
    for ev in events:
        held = best.get(ev.event_id)
        if held is None or (ev.score or 0.0) > (held.score or 0.0):
            best[ev.event_id] = ev
    return list(best.values())


def link_interactions(events: Iterable[Event]) -> list[Event]:
    """Give mutual events (each subject is the other's opponent) one interaction_id."""
    out = list(events)
    parent = list(range(len(out)))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(out):
        for j in range(i):
            b = out[j]
            if (
                a.scenario_id == b.scenario_id
                and a.subject_id in {o.id for o in b.opponents}
                and b.subject_id in {o.id for o in a.opponents}
            ):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(out)):
        groups.setdefault(find(i), []).append(i)
    for members in groups.values():
        if len(members) > 1:
            subjects = {out[i].subject_id for i in members}
            shared = _compute_interaction_id(out[members[0]].scenario_id, min(subjects), subjects)
            for i in members:
                out[i] = replace(out[i], interaction_id=shared)
    return out


def _deduplicate_labelled(events: Iterable[Event]) -> list[Event]:
    """Consolidate events whose equal ``region`` values mean the same place."""
    events_list = [ev for ev in events]
    if not events_list:
        return []

    # Step 1: merge same subject + type + conflict region, collecting opponents.
    groups: dict[tuple, list[Event]] = {}
    order: list[tuple] = []
    for ev in events_list:
        rkey = _region_key(ev.region)
        key = (ev.split, ev.shard, ev.scenario_id, ev.subject_id, ev.type, rkey)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(ev)
    merged_events: list[Event] = []
    region_store: dict[tuple, Any] = {}
    for key in order:
        evs = groups[key]
        region = evs[0].region
        region_store[key] = region
        merged_events.append(_merge_event_group(evs, region))

    # Step 2: resolve competing types per (subject, region, opponent).
    # Each candidate is (chosen_type_event, opponent, candidate_types).
    pair_groups: dict[tuple, list[tuple[Event, Opponent]]] = {}
    pair_order: list[tuple] = []
    for ev in merged_events:
        rkey = _region_key(ev.region)
        base = (ev.split, ev.shard, ev.scenario_id, ev.subject_id, rkey)
        if ev.opponents:
            for opp in ev.opponents:
                key = (*base, opp.id)
                if key not in pair_groups:
                    pair_groups[key] = []
                    pair_order.append(key)
                pair_groups[key].append((ev, opp))
        else:
            key = (*base, None)
            if key not in pair_groups:
                pair_groups[key] = []
                pair_order.append(key)
            pair_groups[key].append((ev, None))

    # Per-pair chosen type and other matching types.
    pair_choice: dict[tuple, tuple[EventType, Opponent | None, list[EventType], bool]] = {}
    for key in pair_order:
        candidates = pair_groups[key]
        candidate_types = {ev.type for ev, _ in candidates}
        non_d1 = [t for t in candidate_types if t != EventType.D1]
        chosen_type = min(non_d1, key=lambda t: _TYPE_RANK[t]) if non_d1 else EventType.D1
        winner_entry = next(
            (entry for entry in candidates if entry[0].type == chosen_type), None
        )
        assert winner_entry is not None
        winner_event, winner_opp = winner_entry
        others: list[EventType] = []
        for ev, _ in candidates:
            if ev.type == chosen_type:
                others.extend(ev.also_matches)
            elif ev.type == EventType.D1:
                continue  # recorded as d1_tag below
            else:
                others.append(ev.type)
                others.extend(ev.also_matches)
        by_pair_also = _merged_also_matches(others, chosen_type)
        d1_tag = any(
            ev.d1_tag or ev.type == EventType.D1 for ev, _ in candidates
        )
        pair_choice[key] = (chosen_type, winner_opp, by_pair_also, d1_tag)

    # Step 3: recombine winners with the same subject + chosen type + region.
    out_groups: dict[tuple, list[tuple[Event, Opponent | None, list[EventType], bool]]] = {}
    out_order: list[tuple] = []
    for key in pair_order:
        base = key[:-1]
        chosen_type, opp, by_pair_also, d1_tag = pair_choice[key]
        candidates = pair_groups[key]
        winner_event = next(ev for ev, _ in candidates if ev.type == chosen_type)
        rkey = base[4]
        out_key = (*base[:4], chosen_type, rkey)
        if out_key not in out_groups:
            out_groups[out_key] = []
            out_order.append(out_key)
        out_groups[out_key].append((winner_event, opp, by_pair_also, d1_tag))

    result: list[Event] = []
    for out_key in out_order:
        contributions = out_groups[out_key]
        source_event = contributions[0][0]
        chosen_type = out_key[4]
        region = source_event.region
        # Deduplicate repeated contributors of the same source event.
        source_events: dict[str, Event] = {}
        for ev, _opp, _also, _d1 in contributions:
            source_events[ev.event_id] = ev
        opponents: dict[int, Opponent] = {}
        all_also: list[EventType] = list(source_event.also_matches)
        d1_tag = False
        for ev, opp, by_pair_also, pair_d1 in contributions:
            if opp is not None:
                _merge_opponents(opponents, opp)
            all_also.extend(by_pair_also)
            all_also.extend(ev.also_matches)
            d1_tag = d1_tag or pair_d1 or ev.d1_tag
        opp_list = [opponents[k] for k in sorted(opponents)]
        also = _merged_also_matches(all_also, chosen_type)
        orig_participants = {source_event.subject_id} | {
            o.id for o in source_event.opponents
        }
        new_participants = {source_event.subject_id} | {o.id for o in opp_list}
        interaction_id = (
            source_event.interaction_id
            if orig_participants == new_participants
            else ""
        )
        if (
            len(source_events) == 1
            and opp_list == source_event.opponents
            and also == source_event.also_matches
            and d1_tag == source_event.d1_tag
            and chosen_type == source_event.type
        ):
            # Unchanged event: keep its stable ID.
            result.append(source_event)
            continue
        rebuilt = Event(
            split=source_event.split,
            shard=source_event.shard,
            scenario_id=source_event.scenario_id,
            type=chosen_type,
            also_matches=also,
            subject_id=source_event.subject_id,
            is_sdc=source_event.is_sdc,
            is_ttp=source_event.is_ttp,
            opponents=opp_list,
            t_start=source_event.t_start,
            t_decision=source_event.t_decision,
            t_conflict=source_event.t_conflict,
            t_end=source_event.t_end,
            outcome=source_event.outcome,
            yield_evidence=source_event.yield_evidence,
            min_pet=source_event.min_pet,
            min_ttc=source_event.min_ttc,
            subject_max_decel=source_event.subject_max_decel,
            required_decel=source_event.required_decel,
            wait_time=source_event.wait_time,
            rejected_gaps=source_event.rejected_gaps,
            accepted_gap=source_event.accepted_gap,
            num_opponents=len(opp_list) if opp_list or source_event.num_opponents is not None else None,
            occluded=source_event.occluded,
            signal_state=source_event.signal_state,
            signal_control=source_event.signal_control,
            signal_source=source_event.signal_source,
            intent_source=source_event.intent_source,
            d1_tag=d1_tag,
            left_censored=source_event.left_censored,
            right_censored=source_event.right_censored,
            track_jump=source_event.track_jump,
            region=region if region is not None else source_event.region,
            interaction_id=interaction_id,
        )
        result.append(rebuilt)
    return result


# Common aliases for callers.
dedupe_events = deduplicate_events
deduplicate = deduplicate_events
dedupe = deduplicate_events
