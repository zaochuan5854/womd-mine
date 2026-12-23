"""Per-scenario shared context with lazy, cached derived data.

``lanes`` and ``conflict`` are implemented by other work streams; they are
imported only when a default computation is actually requested. Tests and
callers can inject fakes through the constructor (or the property setters so
no import is needed).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from womomine.kinematics import InterpolationResult, interpolate_agents
from womomine.signals import ImputedSignals, SignalView, load_imputed_signals
from womomine.types import Scenario, subject_indices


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

            track = lanes.match_lanes(self.scenario, idx, graph=self.lane_graph)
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

            self._future_paths[key] = lanes.future_paths(
                self.scenario, self.lane_graph, self.lane_track(key[0]), key[0], key[1]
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

    # -- subjects ----------------------------------------------------------

    def subject_indices(self) -> list[int]:
        if self._subjects is None:
            self._subjects = subject_indices(self.scenario)
        return list(self._subjects)

    @property
    def subjects(self) -> list[int]:
        return self.subject_indices()
