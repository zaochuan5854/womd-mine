"""Per-scenario shared context with lazy, cached derived data.

``lanes`` and ``conflict`` are implemented by other work streams; they are
imported only when a default computation is actually requested. Tests and
callers can inject fakes through the constructor (or the property setters so
no import is needed).
"""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

from womdmine.kinematics import InterpolationResult, interpolate_agents, speed
from womdmine.signals import ImputedSignals, SignalView, load_imputed_signals
from womdmine.types import AgentType, Scenario, subject_indices

_ARRAY_KEY_CACHE: dict[
    int,
    tuple[
        weakref.ReferenceType[Any],
        str,
        tuple[int, ...],
        tuple[Any, ...],
        bytes | None,
    ],
] = {}
_ARRAY_KEY_CACHE_LIMIT = 512
_MISSING = object()
_CONTAINER_TYPES = (np.ndarray, list, tuple, dict, set, frozenset)
_DATACLASS_CHILDREN: dict[type, Any] = {}


def _array_key_cleanup(ref: weakref.ReferenceType[Any], key: int) -> None:
    current = _ARRAY_KEY_CACHE.get(key)
    if current is not None and current[0] is ref:
        _ARRAY_KEY_CACHE.pop(key, None)


def _array_key_content(value: np.ndarray) -> tuple[tuple[Any, ...], bytes]:
    arr = np.ascontiguousarray(value)
    payload = arr.tobytes()
    return ("ndarray", arr.dtype.str, arr.shape, payload), payload


def _array_matches_payload(value: np.ndarray, payload: bytes) -> bool:
    """Check that ``value`` still has the cached layout and exact bytes."""
    try:
        if not value.flags.c_contiguous:
            return False
        return value.tobytes() == payload
    except (TypeError, ValueError):
        return False


def _array_memo_key(value: np.ndarray) -> tuple[Any, ...]:
    writable = bool(value.flags.writeable)
    cache_key = id(value)
    hit = _ARRAY_KEY_CACHE.get(cache_key)
    if hit is not None and hit[0]() is value:
        ref, dtype_str, shape, result, payload = hit
        if value.dtype.str == dtype_str and value.shape == shape:
            if not writable:
                return result
            if payload is not None and _array_matches_payload(value, payload):
                return result
    result, payload = _array_key_content(value)
    dtype_str = value.dtype.str
    shape = value.shape
    if len(_ARRAY_KEY_CACHE) >= _ARRAY_KEY_CACHE_LIMIT:
        _ARRAY_KEY_CACHE.clear()
    try:
        ref = weakref.ref(value, lambda r, k=cache_key: _array_key_cleanup(r, k))
    except TypeError:  # pragma: no cover - ndarray normally supports weakrefs
        return result
    _ARRAY_KEY_CACHE[cache_key] = (
        ref,
        dtype_str,
        shape,
        result,
        None if not writable else payload,
    )
    return result


def _memo_key(value: Any, _known_unhashable: bool = False) -> Any:
    """Turn a memo key into a hashable, content-based value.

    Arrays are keyed by their shape, dtype and bytes so two equal arrays with
    different identities share a cached answer, and changed contents never do.
    The cached key is reused while the array is alive and its bytes still
    match; read-only arrays skip the byte validation because they cannot
    change. Lists/tuples/dicts are normalised recursively; other hashable
    values (including frozen config dataclasses and primitive tuples) are kept
    as they are.
    """
    value_type = type(value)
    if (
        value_type is str
        or value_type is bytes
        or value_type is int
        or value_type is bool
        or value_type is float
        or value is None
    ):
        return value
    if value_type is np.ndarray:
        return _array_memo_key(value)
    if isinstance(value, np.generic):
        return value.item()
    if value_type is tuple:
        if not _known_unhashable:
            try:
                hash(value)
            except TypeError:
                pass
            else:
                return value
        items: list[Any] = []
        append = items.append
        array_key = _array_memo_key
        memo_key = _memo_key
        for item in value:
            item_type = type(item)
            if (
                item_type is str
                or item_type is bytes
                or item_type is int
                or item_type is bool
                or item_type is float
                or item is None
            ):
                append(item)
            elif item_type is np.ndarray:
                append(array_key(item))
            elif item_type is tuple:
                try:
                    hash(item)
                except TypeError:
                    append(memo_key(item, True))
                else:
                    append(item)
            elif item_type is list:
                append(tuple(memo_key(sub) for sub in item))
            elif item_type is dict:
                append(
                    tuple(
                        sorted((memo_key(k), memo_key(v)) for k, v in item.items())
                    )
                )
            elif isinstance(item, np.generic):
                append(item.item())
            else:
                try:
                    hash(item)
                except TypeError:
                    append(memo_key(item, True))
                else:
                    append(item)
        return tuple(items)
    if value_type is list:
        return tuple(_memo_key(item, True) for item in value)
    if value_type is dict:
        return tuple(sorted((_memo_key(k), _memo_key(v)) for k, v in value.items()))
    if isinstance(value, (str, bytes, int, float, bool)):
        return value
    try:
        hash(value)
    except TypeError:
        return _unhashable_key(value)
    return value


def _unhashable_key(value: Any) -> Any:
    """Key of subclassed containers and dataclasses that hold arrays.

    ``repr`` shortens long arrays, so two different values could share a key;
    the contents are used wherever they can be reached.
    """
    name = type(value).__qualname__
    if isinstance(value, np.ndarray):
        return _array_key_content(value)[0]
    if isinstance(value, dict):
        return (name, _memo_key(dict(value)))
    if isinstance(value, (tuple, list)):
        return (name, *(_memo_key(item) for item in value))
    if dataclasses.is_dataclass(value):
        return (
            name,
            *(_memo_key(getattr(value, field.name)) for field in dataclasses.fields(value)),
        )
    return ("unhashable", name, repr(value))


def _readonly_arrays(value: Any, seen: set[int] | None = None) -> None:
    """Mark every ndarray reachable from a cached result read-only."""
    if seen is None:
        seen = set()
    ndarray = np.ndarray
    value_type = type(value)
    if value_type is ndarray:
        if value.flags.writeable:
            obj_id = id(value)
            if obj_id not in seen:
                seen.add(obj_id)
                value.setflags(write=False)
        return
    primitive_types = _PRIMITIVE_TYPES
    if value_type in primitive_types:
        return
    container_types = _CONTAINER_TYPES
    dataclass_children = _DATACLASS_CHILDREN
    stack: list[Any] = []
    stack_append = stack.append
    if value_type in (tuple, list, dict, set, frozenset):
        obj_id = id(value)
        seen.add(obj_id)
        stack_append(value)
    else:
        kind = dataclass_children.get(value_type)
        if kind is False:
            return
        seen.add(id(value))
        stack_append(value)
    while stack:
        item = stack.pop()
        item_type = type(item)
        if item_type in container_types:
            children: Any = item.values() if item_type is dict else item
        else:
            names = dataclass_children.get(item_type, _MISSING)
            if names is _MISSING:
                names = _dataclass_field_names(item_type)
                dataclass_children[item_type] = names
            if names is False:
                continue
            fields = getattr(item, "__dict__", None)
            if fields is not None:
                children = fields.values()
            else:
                children = (getattr(item, name) for name in names)
        for sub in children:
            sub_type = type(sub)
            if sub_type is ndarray:
                if sub.flags.writeable:
                    sub_id = id(sub)
                    if sub_id not in seen:
                        seen.add(sub_id)
                        sub.setflags(write=False)
            elif sub_type in primitive_types:
                continue
            elif sub_type in container_types:
                sub_id = id(sub)
                if sub_id not in seen:
                    seen.add(sub_id)
                    stack_append(sub)
            elif isinstance(sub, np.generic):
                continue
            else:
                sub_id = id(sub)
                if sub_id in seen:
                    continue
                kind = dataclass_children.get(sub_type)
                if kind is _MISSING:
                    kind = _dataclass_field_names(sub_type)
                    dataclass_children[sub_type] = kind
                if kind is not False:
                    seen.add(sub_id)
                    stack_append(sub)


_PRIMITIVE_TYPES = (str, bytes, int, float, bool, type(None))


def _dataclass_field_names(cls: type) -> tuple[str, ...] | bool:
    if isinstance(cls, type) or getattr(cls, "__dataclass_fields__", None) is None:
        return False
    return tuple(field.name for field in dataclasses.fields(cls))


class ScenarioContext:
    """Scenario plus lazily computed signals, lanes, assignments and conflicts."""

    def __init__(
        self,
        scenario: Scenario,
        *,
        interpolated: InterpolationResult | None = None,
        lane_graph: Any = None,
        lane_graph_factory: Callable[[Any], Any] | None = None,
        match_lanes_fn: Callable[[Scenario, int], Any] | None = None,
        find_conflicts_fn: Callable[..., list[Any]] | None = None,
        signal_view: SignalView | None = None,
        imputed_signals: ImputedSignals | None = None,
        load_signals: bool = True,
    ) -> None:
        self.scenario = scenario
        self._interp: InterpolationResult | None = interpolated
        self._lane_graph: Any = lane_graph
        self._lane_graph_factory = lane_graph_factory
        self._match_lanes_fn = match_lanes_fn
        self._find_conflicts_fn = find_conflicts_fn
        self._signal_view: SignalView | None = signal_view
        self._imputed_signals = imputed_signals
        self._load_signals = bool(load_signals)
        self._lane_tracks: dict[int, Any] = {}
        self._lane_tracks_all: dict[int, Any] | None = None
        self._conflicts: dict[int, list[Any]] = {}
        self._future_paths: dict[tuple[int, int], list[Any]] = {}
        self._subjects: list[int] | None = None
        self._memo: dict[Any, Any] = {}
        self._readonly_seen: set[int] = set()
        self._valid_xy: np.ndarray | None = None
        self._valid_heading: np.ndarray | None = None
        self._agent_speeds_all: np.ndarray | None = None
        self._xy64_all: np.ndarray | None = None
        self._heading64_all: np.ndarray | None = None
        self._vel64_all: np.ndarray | None = None
        self._speed64_all: np.ndarray | None = None

    # -- per-scene fact cache ----------------------------------------------

    def memo(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Return the cached result for ``key``, computing it on first use.

        The cache lives only as long as this context. Arrays in the key are
        compared by content; a different config object/value in the key gives
        a separate entry. Arrays in the returned result are marked read-only.
        """
        try:
            cached = self._memo.get(key, _MISSING)
        except TypeError:
            cache_key = _memo_key(key, True)
            cached = self._memo.get(cache_key, _MISSING)
        else:
            cache_key = key
        if cached is not _MISSING:
            return cached
        result = compute()
        result_type = type(result)
        if not (
            result is None
            or result_type is bool
            or result_type is int
            or result_type is float
            or result_type is str
            or result_type is bytes
        ):
            _readonly_arrays(result, self._readonly_seen)
        self._memo[cache_key] = result
        return result

    def _clear_memo(self) -> None:
        self._memo.clear()
        self._readonly_seen.clear()
        self._valid_xy = None
        self._valid_heading = None
        self._agent_speeds_all = None
        self._xy64_all = None
        self._heading64_all = None
        self._vel64_all = None
        self._speed64_all = None

    def valid_xy_mask(self, agent_index: int | None = None) -> np.ndarray:
        """Cached ``valid & finite(xy)`` mask (all agents, or one row)."""
        mask = self._valid_xy
        if mask is None:
            interp = self.interp
            xy = np.asarray(interp.xy, dtype=np.float64)
            valid = np.asarray(interp.valid, dtype=bool)
            mask = np.ascontiguousarray(valid & np.isfinite(xy).all(axis=-1))
            mask.setflags(write=False)
            self._valid_xy = mask
        if agent_index is None:
            return mask
        return mask[int(agent_index)]

    def valid_heading_mask(self, agent_index: int | None = None) -> np.ndarray:
        """Cached valid finite-xy mask intersected with finite headings."""
        mask = self._valid_heading
        if mask is None:
            heading = np.asarray(self.interp.heading, dtype=np.float64)
            mask = np.ascontiguousarray(
                self.valid_xy_mask() & np.isfinite(heading)
            )
            mask.setflags(write=False)
            self._valid_heading = mask
        if agent_index is None:
            return mask
        return mask[int(agent_index)]

    def agent_speeds(self, agent_index: int) -> np.ndarray:
        """Cached float64 :func:`kinematics.speed` series for one agent."""
        speeds = self._agent_speeds_all
        if speeds is None:
            interp = self.interp
            speeds = np.asarray(
                speed(interp.vel, interp.valid), dtype=np.float64
            )
            speeds.setflags(write=False)
            self._agent_speeds_all = speeds
        return speeds[int(agent_index)]

    def xy64(self, agent_index: int | None = None) -> np.ndarray:
        """Cached float64 interpolated xy (all agents, or one row)."""
        arr = self._xy64_all
        if arr is None:
            arr = np.asarray(self.interp.xy, dtype=np.float64)
            arr.setflags(write=False)
            self._xy64_all = arr
        if agent_index is None:
            return arr
        return arr[int(agent_index)]

    def heading64(self, agent_index: int | None = None) -> np.ndarray:
        """Cached float64 interpolated heading (all agents, or one row)."""
        arr = self._heading64_all
        if arr is None:
            arr = np.asarray(self.interp.heading, dtype=np.float64)
            arr.setflags(write=False)
            self._heading64_all = arr
        if agent_index is None:
            return arr
        return arr[int(agent_index)]

    def vel64(self, agent_index: int | None = None) -> np.ndarray:
        """Cached float64 interpolated velocity (all agents, or one row)."""
        arr = self._vel64_all
        if arr is None:
            arr = np.asarray(self.interp.vel, dtype=np.float64)
            arr.setflags(write=False)
            self._vel64_all = arr
        if agent_index is None:
            return arr
        return arr[int(agent_index)]

    def speed64(self, agent_index: int) -> np.ndarray:
        """Cached float64 velocity-magnitude series for one agent."""
        arr = self._speed64_all
        if arr is None:
            arr = np.linalg.norm(self.vel64(), axis=-1)
            arr.setflags(write=False)
            self._speed64_all = arr
        return arr[int(agent_index)]

    # -- trajectory interpolation -----------------------------------------

    @property
    def interp(self) -> InterpolationResult:
        if self._interp is None:
            self._interp = interpolate_agents(self.scenario.agents)
        return self._interp

    @property
    def interpolated(self) -> InterpolationResult:
        return self.interp

    @interp.setter
    def interp(self, value: InterpolationResult | None) -> None:
        self._interp = value
        self._clear_memo()

    # -- lane graph --------------------------------------------------------

    @property
    def lane_graph(self) -> Any:
        if self._lane_graph is None:
            if self._lane_graph_factory is not None:
                self._lane_graph = self._lane_graph_factory(self.scenario.map)
            else:
                from womdmine import lanes  # lazy: other work stream

                self._lane_graph = lanes.LaneGraph(self.scenario.map)
        return self._lane_graph

    @lane_graph.setter
    def lane_graph(self, value: Any) -> None:
        self._lane_graph = value
        self._lane_tracks.clear()
        self._lane_tracks_all = None
        self._clear_memo()

    # -- lane assignments --------------------------------------------------

    def has_lane_track(self, agent_index: int) -> bool:
        """Whether a lane assignment for ``agent_index`` is already cached."""
        return int(agent_index) in self._lane_tracks

    def lane_track(self, agent_index: int) -> Any:
        """Return the cached ``LaneTrack`` for an agent index."""
        idx = int(agent_index)
        track = self._lane_tracks.get(idx)
        if track is not None:
            return track
        if self._match_lanes_fn is not None:
            track = self._match_lanes_fn(self.scenario, idx)
        else:
            from womdmine import lanes  # lazy: other work stream

            track = lanes.match_lanes(
                self.scenario, idx, graph=self.lane_graph, interp=self.interp
            )
        self._lane_tracks[idx] = track
        return track

    def match_lanes(self, agent_index: int) -> Any:
        return self.lane_track(agent_index)

    def track(self, agent_index: int) -> Any:
        return self.lane_track(agent_index)

    @property
    def lane_tracks(self) -> dict[int, Any]:
        if self._lane_tracks_all is None:
            n = len(self.scenario.agents.ids)
            self._lane_tracks_all = {
                i: self.lane_track(i) for i in range(n)
            }
        return self._lane_tracks_all

    def future_paths(self, agent_index: int, t: int) -> list[Any]:
        """Lane-based candidate paths of an agent from step ``t`` (cached).

        This is the default ``PathProvider`` for potential conflicts.
        """
        key = (int(agent_index), int(t))
        if key not in self._future_paths:
            from womdmine import lanes

            agent_type = int(self.scenario.agents.types[key[0]])
            track = (
                self.lane_track(key[0])
                if agent_type in (int(AgentType.VEHICLE), int(AgentType.CYCLIST))
                else None
            )
            self._future_paths[key] = lanes.future_paths(
                self.scenario, self.lane_graph, track, key[0], key[1], interp=self.interp
            )
        return self._future_paths[key]

    # -- conflicts ---------------------------------------------------------

    def conflicts(
        self,
        subject: int,
        *,
        paths: Any = None,
        config: Any = None,
    ) -> list[Any]:
        """Conflicts for ``subject`` (agent index), cached for default calls."""
        idx = int(subject)
        if paths is None and config is None:
            cached = self._conflicts.get(idx)
            if cached is not None:
                return cached
        if self._find_conflicts_fn is not None:
            fn = self._find_conflicts_fn
        else:
            from womdmine import conflict  # lazy: other work stream

            fn = conflict.find_conflicts
        default_call = paths is None and config is None
        if paths is None and self._find_conflicts_fn is None:
            paths = self.future_paths
        if paths is None and config is None:
            result = fn(
                self.scenario,
                idx,
                lane_tracks=self.lane_track,
                graph=self.lane_graph,
            )
            if default_call:
                self._conflicts[idx] = result
            return result
        if paths is None:
            return fn(
                self.scenario,
                idx,
                config=config,
                lane_tracks=self.lane_track,
                graph=self.lane_graph,
            )
        if config is None:
            result = fn(
                self.scenario,
                idx,
                paths=paths,
                lane_tracks=self.lane_track,
                graph=self.lane_graph,
            )
            if default_call:
                self._conflicts[idx] = result
            return result
        return fn(
            self.scenario,
            idx,
            paths=paths,
            config=config,
            lane_tracks=self.lane_track,
            graph=self.lane_graph,
        )

    def find_conflicts(
        self,
        subject: int,
        *,
        paths: Any = None,
        config: Any = None,
    ) -> list[Any]:
        return self.conflicts(subject, paths=paths, config=config)

    def near_intersection_lane(self, agent_index: int, radius: float = 5.5) -> bool:
        """Whether any valid position of an agent is near an intersection lane."""
        key = ("context.near_intersection_all", float(radius))

        def compute() -> np.ndarray:
            interp = self.interp
            xy = np.asarray(interp.xy, dtype=np.float64)
            valid = self.valid_xy_mask()
            if not bool(np.any(valid)):
                return np.zeros(xy.shape[0], dtype=np.bool_)
            hit = np.zeros_like(valid)
            hit[valid] = self.lane_graph.near_intersection_mask(
                np.ascontiguousarray(xy[valid]), float(radius)
            )
            return hit.any(axis=1)

        mask = self.memo(key, compute)
        idx = int(agent_index)
        if idx < 0 or idx >= len(mask):
            return False
        return bool(mask[idx])

    # -- signals -----------------------------------------------------------

    @property
    def signal_view(self) -> SignalView:
        if self._signal_view is None:
            imputed = self._imputed_signals
            if imputed is None and self._load_signals:
                imputed = load_imputed_signals(
                    self.scenario.split,
                    self.scenario.shard,
                    build_if_missing=False,
                )
            self._signal_view = SignalView(self.scenario, imputed)
        return self._signal_view

    @signal_view.setter
    def signal_view(self, value: SignalView | None) -> None:
        self._signal_view = value
        self._clear_memo()

    # -- subjects ----------------------------------------------------------

    def subject_indices(self) -> list[int]:
        if self._subjects is None:
            self._subjects = subject_indices(self.scenario)
        return list(self._subjects)

    @property
    def subjects(self) -> list[int]:
        return self.subject_indices()
