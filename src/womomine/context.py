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

from womomine.kinematics import InterpolationResult, interpolate_agents
from womomine.signals import ImputedSignals, SignalView, load_imputed_signals
from womomine.types import AgentType, Scenario, subject_indices

_ARRAY_KEY_CACHE: dict[int, tuple[weakref.ReferenceType[Any], tuple[Any, ...]]] = {}
_ARRAY_KEY_CACHE_LIMIT = 512


def _array_key_cleanup(ref: weakref.ReferenceType[Any], key: int) -> None:
    current = _ARRAY_KEY_CACHE.get(key)
    if current is not None and current[0] is ref:
        _ARRAY_KEY_CACHE.pop(key, None)


def _memo_key(value: Any) -> Any:
    """Turn a memo key into a hashable, content-based value.

    Arrays are keyed by their shape, dtype and bytes so two equal arrays with
    different identities share a cached answer, and changed contents never do.
    A read-only array cannot change, so its key (and the hash of its bytes) is
    remembered for the array's lifetime and not rebuilt on every lookup.
    Lists/tuples/dicts are normalised recursively; other hashable values
    (including frozen config dataclasses) are kept as they are.
    """
    if isinstance(value, np.ndarray):
        writable = bool(value.flags.writeable)
        cache_key = id(value)
        if not writable:
            hit = _ARRAY_KEY_CACHE.get(cache_key)
            if hit is not None and hit[0]() is value:
                return hit[1]
        arr = np.ascontiguousarray(value)
        result = ("ndarray", arr.dtype.str, arr.shape, arr.tobytes())
        if not writable:
            if len(_ARRAY_KEY_CACHE) >= _ARRAY_KEY_CACHE_LIMIT:
                _ARRAY_KEY_CACHE.clear()
            try:
                ref = weakref.ref(
                    value, lambda r, k=cache_key: _array_key_cleanup(r, k)
                )
            except TypeError:  # pragma: no cover - ndarray normally supports weakrefs
                return result
            _ARRAY_KEY_CACHE[cache_key] = (ref, result)
        return result
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return tuple(_memo_key(item) for item in value)
    if isinstance(value, list):
        return tuple(_memo_key(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((_memo_key(k), _memo_key(v)) for k, v in value.items()))
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return value
    try:
        hash(value)
    except TypeError:
        return ("unhashable", type(value).__qualname__, repr(value))
    return value


def _readonly_arrays(value: Any, seen: set[int] | None = None) -> None:
    """Mark every ndarray reachable from a cached result read-only."""
    if seen is None:
        seen = set()
    if isinstance(value, np.ndarray):
        if id(value) in seen:
            return
        seen.add(id(value))
        value.setflags(write=False)
        return
    if value is None or isinstance(value, (str, bytes, int, float, bool, np.generic)):
        return
    obj_id = id(value)
    if obj_id in seen:
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        seen.add(obj_id)
        for item in value:
            _readonly_arrays(item, seen)
        return
    if isinstance(value, dict):
        seen.add(obj_id)
        for item in value.values():
            _readonly_arrays(item, seen)
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        seen.add(obj_id)
        for field in dataclasses.fields(value):
            _readonly_arrays(getattr(value, field.name), seen)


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

    # -- per-scene fact cache ----------------------------------------------

    def memo(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Return the cached result for ``key``, computing it on first use.

        The cache lives only as long as this context. Arrays in the key are
        compared by content; a different config object/value in the key gives
        a separate entry. Arrays in the returned result are marked read-only.
        """
        cache_key = _memo_key(key)
        if cache_key in self._memo:
            return self._memo[cache_key]
        result = compute()
        _readonly_arrays(result)
        self._memo[cache_key] = result
        return result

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
        self._memo.clear()

    # -- lane graph --------------------------------------------------------

    @property
    def lane_graph(self) -> Any:
        if self._lane_graph is None:
            if self._lane_graph_factory is not None:
                self._lane_graph = self._lane_graph_factory(self.scenario.map)
            else:
                from womomine import lanes  # lazy: other work stream

                self._lane_graph = lanes.LaneGraph(self.scenario.map)
        return self._lane_graph

    @lane_graph.setter
    def lane_graph(self, value: Any) -> None:
        self._lane_graph = value
        self._lane_tracks.clear()
        self._lane_tracks_all = None
        self._memo.clear()

    # -- lane assignments --------------------------------------------------

    def lane_track(self, agent_index: int) -> Any:
        """Return the cached ``LaneTrack`` for an agent index."""
        idx = int(agent_index)
        track = self._lane_tracks.get(idx)
        if track is not None:
            return track
        if self._match_lanes_fn is not None:
            track = self._match_lanes_fn(self.scenario, idx)
        else:
            from womomine import lanes  # lazy: other work stream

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
            from womomine import lanes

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
            from womomine import conflict  # lazy: other work stream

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
        self._memo.clear()

    # -- subjects ----------------------------------------------------------

    def subject_indices(self) -> list[int]:
        if self._subjects is None:
            self._subjects = subject_indices(self.scenario)
        return list(self._subjects)

    @property
    def subjects(self) -> list[int]:
        return self.subject_indices()
