"""Performance and equivalence bench for optimisation work.

Usage::

    uv run python -m womomine.bench time --split training --shards 20 \
        --detectors a1,a3,b2 [--limit N] [--repeat R] [--no-layers]
    uv run python -m womomine.bench compare OLD_RUN NEW_RUN \
        [--split training] [--atol 1e-6] [--summary-only]

``time`` reports per-scene averages for loading, context/interpolation,
each detector, and (optionally) profiled self time per layer. Initial Numba
conversion/loading is warmed up before scene timing and reported separately.

``compare`` compares ``$WOMOMINE_DATA/events/<run>/<split>`` outputs event by
event and near-miss by near-miss, with floats allowed to differ by ``--atol``.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from womomine import geometry, kinematics
from womomine.context import ScenarioContext
from womomine.detectors import get_detector, run_detect, run_near_misses
from womomine.io.build_cache import parse_shard_spec
from womomine.io.cache import cache_path, data_root, load_scenario
from womomine.signals import load_imputed_signals

DEFAULT_DETECTORS = "a1,a3,b2"


# ---------------------------------------------------------------------------
# Warmup


def warmup_kernels() -> float:
    """Compile/load Numba kernels through the public geometry/kinematics API.

    Kept tolerant of older revisions (where ``kernels`` is only a placeholder)
    so the same bench compares before and after optimisation.
    """
    t0 = time.perf_counter()
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]], dtype=np.float64)
    q = np.array([[0.5, 0.5], [1.5, 0.2]], dtype=np.float64)
    geometry.polyline_project(pts, q[0])
    geometry.polyline_arclengths(pts, q)
    geometry.polyline_distances(q, pts)
    geometry.polyline_sample_positions(pts, np.array([0.2, 1.5], dtype=np.float64))
    if hasattr(geometry, "prepare_polyline"):
        prep = geometry.prepare_polyline(pts)
        geometry.prepared_locate_sd(prep, q)
        geometry.prepared_locate_xy(prep, 0.5, 0.5)
        geometry.prepared_locate_values(prep, q[0])
        geometry.prepared_locate_full_many(prep, q)
        geometry.prepared_sample_values(prep, 0.5)
        geometry.prepared_sample_position_xy(prep, 0.5)
        geometry.prepared_sample_positions(prep, np.array([0.2, 1.5], dtype=np.float64))
        geometry.prepared_tangent_values(prep, 0.5)
        geometry.prepared_distance(prep, q[0])
        geometry.prepared_distances(prep, q)
        geometry.prepared_headings(prep, np.array([0.2, 1.5], dtype=np.float64))
        geometry.prepared_relative_heading(
            prep,
            np.array([[0.5, 0.5], [1.5, 0.2]], dtype=np.float64),
            np.array([0.0, 0.1], dtype=np.float64),
            np.array([True, True], dtype=np.bool_),
            8.0,
            3,
        )
        geometry.prepared_relation_check(prep, 0.5, prep, 1.0, 0.7, 0.5, 8.0)
        geometry.prepared_relation_check_many(
            prep, np.array([0.5], dtype=np.float64), prep, 1.0, 0.7, 0.5, 8.0
        )
        geometry.prepared_beside_candidate(
            prep, 0.5, 0.5, 1.0, 0.0, 1.0, 0.7, 0.5, 8.0
        )
        geometry.prepared_extended_locate(prep, q[0])
        geometry.prepared_extended_locate_many(prep, q)
        geometry.prepared_tangents(prep, np.array([0.2, 1.5], dtype=np.float64))
        geometry.prepared_branch_score(prep, 1.0, pts)
        geometry.project_polyline_many_within(pts, q, 5.0)
        geometry.polyline_total_length(pts)
        geometry.polyline_distances_multi(
            pts, np.array([0, 3], dtype=np.int64), np.array([0], dtype=np.int64), 0.5, 0.5
        )
        flat_tables = geometry.prepare_lane_index_flat(
            pts, np.array([0, pts.shape[0]], dtype=np.int64)
        )
        flat_all = (pts, np.array([0, pts.shape[0]], dtype=np.int64), *flat_tables)
        geometry.lane_index_candidates(
            np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([1.0]), 0.5, 0.5, 2.0
        )
        geometry.beside_candidates_many_flat(
            flat_all,
            np.array([0], dtype=np.int64),
            0.5,
            0.5,
            1.0,
            0.0,
            1.0,
            0.7,
            0.5,
            8.0,
        )
        geometry.min_ttc_steps(
            np.ones(1, dtype=np.bool_),
            np.ones(1, dtype=np.bool_),
            np.zeros((1, 2)),
            np.ones((1, 2)),
            np.ones((1, 2)),
            np.ones((1, 2)),
            np.zeros(1),
            np.zeros(1),
            0,
            0,
            1.0,
            0.5,
            1.0,
            0.5,
            5.0,
        )
        geometry.beside_pick_candidate(
            np.array([1.0], dtype=np.float64),
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            0.1,
        )
        geometry.prepared_point_tangent(prep, 0.5)
        geometry.leader_directions(
            np.ones((1, 1, 2), dtype=np.float64),
            np.zeros((1, 1), dtype=np.float64),
        )
        geometry.leader_geometric_masks(
            q.reshape(2, 1, 2),
            np.ones((2, 1, 2), dtype=np.float64),
            np.ones((2, 1), dtype=np.bool_),
            np.ones((2, 1), dtype=np.bool_),
            q[:1],
            np.ones((1, 2), dtype=np.float64),
            np.ones(1, dtype=np.bool_),
            np.ones(1, dtype=np.float64),
            0.5,
            20.0,
            3.0,
            2.0,
            1.0,
            0.5,
        )
        kinematics.segment_dp_endpoints(np.array([[0.0, 1.0], [np.inf, 0.0]]))
        spline_pref = tuple(np.zeros(5, dtype=np.float64) for _ in range(7))
        kinematics.continuous_spline_solve(
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            np.ones(4, dtype=np.bool_),
            [[0, 3, False]],
            spline_pref,
        )
        kinematics.segment_cost_matrix(4, spline_pref, 1.0, 0.5, 1.0)
        kinematics.continuous_spline_fit(
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            np.ones(4, dtype=np.bool_),
            [[0, 3, False]],
            spline_pref,
        )
        kinematics.continuous_spline_objective(
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            np.ones(4, dtype=np.bool_),
            [[0, 3, False]],
            spline_pref,
            1.0,
            0.5,
            10.0,
            0.1,
            0,
        )
        geometry.extract_heading_swings(
            np.array([0.0, 0.1, 0.0], dtype=np.float64), 0.012, 0.015, 0
        )
        geometry.heading_turn_delta(
            np.array([True, True, True], dtype=np.bool_),
            np.array([0.0, 0.1, 0.2], dtype=np.float64),
            0,
            2,
            1.0,
            3,
        )
    if hasattr(geometry, "polyline_dedupe"):
        geometry.polyline_dedupe(np.vstack([pts, pts[:1], pts[1:]]))
    if hasattr(geometry, "project_polyline_many"):
        geometry.project_polyline_many(pts, q)
    if hasattr(geometry, "prepare_polygon"):
        poly = geometry.box_at_pose(np.array([2.0, 2.0]), 0.0, 1.0, 1.0)
        rings = geometry.prepare_polygon(poly)
        if rings is not None:
            geometry.polygon_box_geometry(rings, np.array([2.0, 2.0]), 0.0, 0.5, 0.5)
            geometry.polygon_boxes_geometry(
                rings, np.array([[2.0, 2.0]]), np.array([0.0]), 0.5, 0.5
            )
            geometry.polygon_boxes_area(
                rings, np.array([[2.0, 2.0]]), np.array([0.0]), 0.5, 0.5
            )
            geometry.polygon_box_area(rings, np.array([2.0, 2.0]), 0.0, 0.5, 0.5)
            geometry.polygon_boxes_geometry_limited(
                rings,
                np.array([[2.0, 2.0]]),
                np.array([0.0]),
                0.5,
                0.5,
                np.array([100.0]),
            )
            geometry.boundary_fraction(
                np.array([[2.0, 2.0], [2.5, 2.0]], dtype=np.float64),
                np.zeros(2, dtype=np.float64),
                0,
                1,
                rings,
                0.5,
                0.5,
                1e-4,
                True,
            )
            geometry.condition_mask_series(
                np.ones(1, dtype=np.bool_),
                np.zeros(1, dtype=np.bool_),
                np.ones(1, dtype=np.float64),
                np.ones(1, dtype=np.float64),
                np.zeros((1, 2), dtype=np.float64),
                np.zeros((1, 2), dtype=np.float64),
                False,
                0.0,
                False,
                0.0,
                0.0,
                0.0,
                30.0,
                3.0,
                0.1,
                0.1,
                True,
            )
            geometry.route_region_span(
                np.array([[0.0, 0.0], [4.0, 0.0]], dtype=np.float64),
                0.0,
                4.0,
                rings,
                1.0,
                0.5,
                0.5,
                1e-4,
            )
            geometry.free_motion_profile(
                np.array([0.0, 5.0]),
                np.zeros(2),
                np.array([[0.0, 0.0], [5.0, 0.0]]),
                np.array([0.0, 5.0]),
                None,
                False,
                5.0,
                8.9,
                1.8,
                1.0,
                1.0,
                2.0,
                1.0,
                0.1,
                0.01,
                2,
            )
            geometry.points_polygon_distances(rings, np.array([[2.0, 2.0]]))
            if hasattr(geometry, "points_polygon_nearest"):
                geometry.points_polygon_nearest(rings, q)
            if hasattr(geometry, "polyline_intersects_polygon"):
                geometry.polyline_intersects_polygon(pts, rings)
    if hasattr(geometry, "polylines_within_distance"):
        geometry.polylines_within_distance(pts, q, 5.0)
    if hasattr(geometry, "clip_polyline_near"):
        geometry.clip_polyline_near(pts, q, 5.0)
    if hasattr(geometry, "approach_heading_from_speeds"):
        geometry.approach_heading_from_speeds(
            np.array([1.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([0], dtype=np.int64),
            0.3,
        )
        geometry.relative_progress_degrees(
            np.array([0.0, 0.1], dtype=np.float64),
            np.array([0, 1], dtype=np.int64),
            0.0,
        )
    if hasattr(geometry, "first_moving_heading"):
        geometry.first_moving_heading(
            np.array([True], dtype=np.bool_),
            np.zeros((1, 2), dtype=np.float64),
            np.zeros((1, 2), dtype=np.float64),
            np.zeros(1, dtype=np.float64),
            0.3,
        )
    if hasattr(geometry, "consecutive_runs"):
        geometry.consecutive_runs(np.array([0, 1, 2], dtype=np.int64))
        geometry.direction_intervals(
            np.array([1, 1, 0], dtype=np.int8),
            np.array([10, 10, 10], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([2], dtype=np.int64),
        )
        geometry.trailing_below_count(
            np.array([0, 1], dtype=np.int64),
            np.array([1.0, 0.5], dtype=np.float64),
            1.0,
        )
    obs = np.array([[True, False, True]], dtype=np.bool_)
    xy = np.array([[[0.0, 0.0], [np.nan, np.nan], [2.0, 0.0]]], dtype=np.float32)
    h = np.array([[0.0, np.nan, 0.0]], dtype=np.float32)
    vel = np.array([[[0.0, 0.0], [np.nan, np.nan], [1.0, 0.0]]], dtype=np.float32)
    from types import SimpleNamespace

    kinematics.interpolate_agents(
        SimpleNamespace(valid=obs, xy=xy, heading=h, vel=vel), max_gap_s=0.5
    )
    vel_l = np.ones((1, 91, 2), dtype=np.float32)
    kinematics.longitudinal_acceleration(vel_l, window_s=0.5)
    # Lane matching kernels (candidate mask, observed heading change, Viterbi).
    from womomine import lanes, synth

    lane_scn = synth.crossing_two_vehicles()
    lane_graph = lanes.LaneGraph(lane_scn.map)
    if lane_graph._lane_ids:
        lane_graph.is_intersection_lane(int(lane_graph._lane_ids[0]))
    track = lanes.match_lanes(lane_scn, 0, graph=lane_graph)
    lanes.future_paths(lane_scn, lane_graph, track, 0, 0, horizon_m=5.0)
    lanes.future_paths(lane_scn, lane_graph, track, 0, 0, horizon_m=60.0)
    if hasattr(geometry, "warm_perf_kernels"):
        geometry.warm_perf_kernels()
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Timing


def _layer_name(filename: str) -> str:
    if filename.startswith("<"):
        return "builtins/python"
    if "/womomine/" in filename:
        rel = filename.split("/womomine/", 1)[1]
        parts = rel.split("/")
        mod = parts[0].removesuffix(".py")
        if mod == "detectors" and len(parts) > 1:
            return "detector:" + parts[1].removesuffix(".py")
        if mod == "maneuvers" and len(parts) > 1:
            return "maneuvers." + parts[1].removesuffix(".py")
        if mod in (
            "geometry",
            "kernels",
            "kinematics",
            "lanes",
            "lane_paths",
            "lane_order",
            "conflict",
            "regions",
            "behavior",
            "evidence",
            "events",
            "signals",
            "context",
            "io",
        ):
            return mod
        return "other:" + mod
    if "shapely" in filename:
        return "shapely"
    if "numpy" in filename:
        return "numpy"
    if (
        filename in ("~", "<built-in>", "<frozen importlib._bootstrap>")
        or "lib/python" in filename
        or filename.endswith("<string>")
    ):
        return "builtins/python"
    return "other"


def _parse_indices(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


_PHASES = ("load", "context", "interp")


def measure(
    *,
    split: str,
    shards: list[int],
    detector_names: list[str],
    limit: int | None = None,
    indices: list[int] | None = None,
    repeat: int = 1,
    layers: bool = True,
    root: str | Path | None = None,
) -> dict[str, Any]:
    base = Path(root) if root is not None else data_root()
    specs = [get_detector(name) for name in detector_names]
    det_names = [spec.name for spec in specs]
    warmup_seconds = warmup_kernels()
    phase_totals: dict[str, float] = defaultdict(float)
    phase_totals.update({f"detector.{n}": 0.0 for n in det_names})
    phase_totals.update({f"detect.{n}": 0.0 for n in det_names})
    phase_totals.update({f"near_misses.{n}": 0.0 for n in det_names})
    total_time = 0.0
    layer_totals: dict[str, float] = defaultdict(float)
    scene_count = 0
    prof = cProfile.Profile() if layers else None
    for shard in shards:
        if not cache_path(split, int(shard), base).exists():
            raise FileNotFoundError(f"cache not found: {cache_path(split, int(shard), base)}")
    for _rep in range(max(1, int(repeat))):
        for shard in shards:
            index_list = indices
            if index_list is None:
                # Discover scene count from the cache layout without decoding.
                from womomine.io.cache import _open_layout

                layout = _open_layout(cache_path(split, int(shard), base))
                index_list = list(range(int(layout.scene_count)))
            if limit is not None:
                index_list = index_list[: int(limit)]
            for idx in index_list:
                t_scene = time.perf_counter()
                t0 = time.perf_counter()
                scenario = load_scenario(split, int(shard), int(idx), root=base)
                imputed = load_imputed_signals(split, int(shard), root=base, build_if_missing=False)
                phase_totals["load"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                ctx = ScenarioContext(scenario, imputed_signals=imputed, load_signals=False)
                phase_totals["context"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                _ = ctx.interp
                phase_totals["interp"] += time.perf_counter() - t0
                for spec, name in zip(specs, det_names, strict=True):
                    t0 = time.perf_counter()
                    run_detect(spec, ctx)
                    dt_detect = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    run_near_misses(spec, ctx)
                    dt_near = time.perf_counter() - t0
                    phase_totals[f"detect.{name}"] += dt_detect
                    phase_totals[f"near_misses.{name}"] += dt_near
                    phase_totals[f"detector.{name}"] += dt_detect + dt_near
                total_time += time.perf_counter() - t_scene
                scene_count += 1
                if prof is not None:
                    ctx2 = ScenarioContext(scenario, imputed_signals=imputed, load_signals=False)
                    prof.enable()
                    try:
                        for spec in specs:
                            run_detect(spec, ctx2)
                            run_near_misses(spec, ctx2)
                    finally:
                        prof.disable()
    per_scene: dict[str, Any] = {}
    denom = float(scene_count) if scene_count else 1.0
    for key in (
        *_PHASES,
        *(f"detector.{n}" for n in det_names),
        *(f"detect.{n}" for n in det_names),
        *(f"near_misses.{n}" for n in det_names),
    ):
        per_scene[key] = phase_totals[key] / denom
    per_scene["total"] = total_time / denom
    layers_per_scene: dict[str, float] = {}
    if prof is not None and scene_count:
        for entry in prof.getstats():
            code = entry.code
            filename = getattr(code, "co_filename", str(code))
            layer = _layer_name(filename)
            layer_totals[layer] += float(entry.inlinetime)
        layers_per_scene = {
            k: v / denom for k, v in sorted(layer_totals.items(), key=lambda kv: -kv[1])
        }
    return {
        "scenes": scene_count,
        "repeat": max(1, int(repeat)),
        "detectors": det_names,
        "warmup_seconds": warmup_seconds,
        "per_scene": per_scene,
        "layers_per_scene": layers_per_scene,
        "layer_profile_total_seconds": sum(layer_totals.values()) / denom if prof else None,
    }


def _print_time(result: dict[str, Any]) -> None:
    print(
        f"scenes: {result['scenes']} (repeat={result['repeat']}), "
        f"detectors: {', '.join(result['detectors'])}"
    )
    print(f"warmup/compile (excluded from per-scene): {result['warmup_seconds'] * 1000:.2f} ms")
    print("per-scene wall seconds:")
    per = result["per_scene"]
    order = ["load", "context", "interp"]
    order += [f"detector.{n}" for n in result["detectors"]]
    order += [f"detect.{n}" for n in result["detectors"]]
    order += [f"near_misses.{n}" for n in result["detectors"]]
    order += ["total"]
    for key in order:
        val = per.get(key)
        if val is None:
            continue
        print(f"  {key:22s} {val * 1000:9.2f} ms")
    layers = result.get("layers_per_scene") or {}
    if layers:
        total_self = sum(layers.values())
        print("profiled self time per-scene (seconds, percent of profiled self):")
        for key, val in layers.items():
            pct = (100.0 * val / total_self) if total_self > 0 else 0.0
            print(f"  {key:22s} {val * 1000:9.2f} ms  {pct:5.1f}%")


def _parse_csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def cmd_time(args: argparse.Namespace) -> int:
    shards = parse_shard_spec(args.shards)
    if not shards:
        print("error: no shards selected", file=sys.stderr)
        return 2
    result = measure(
        split=args.split,
        shards=shards,
        detector_names=_parse_csv(args.detectors),
        limit=args.limit,
        indices=_parse_indices(args.scenes),
        repeat=args.repeat,
        layers=not args.no_layers,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        _print_time(result)
    return 0


# ---------------------------------------------------------------------------
# Run comparison


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _rows_differ(a: Any, b: Any, atol: float, path: str = "") -> list[str]:
    """Return field descriptions where two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        keys = sorted(set(a) | set(b))
        for key in keys:
            sub = f"{path}.{key}" if path else str(key)
            if key not in a:
                out.append(f"{sub}: <missing> vs {b[key]!r}")
            elif key not in b:
                out.append(f"{sub}: {a[key]!r} vs <missing>")
            else:
                out.extend(_rows_differ(a[key], b[key], atol, sub))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: list length {len(a)} vs {len(b)} ({a!r} vs {b!r})"]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            out.extend(_rows_differ(x, y, atol, f"{path}[{i}]"))
        return out
    if _is_number(a) and _is_number(b):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            if math.isnan(fa) and math.isnan(fb):
                return []
            return [f"{path}: {a!r} vs {b!r}"]
        if math.isclose(fa, fb, rel_tol=atol, abs_tol=atol):
            return []
        return [f"{path}: {a!r} vs {b!r} (diff={fa - fb:g})"]
    if a == b:
        return []
    return [f"{path}: {a!r} vs {b!r}"]


def _event_base_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row.get("shard", 0)),
        str(row.get("scenario_id", "")),
        int(row.get("subject_id", 0)),
        str(row.get("type", "")),
    )


def _near_base_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row.get("shard", 0)),
        str(row.get("scenario_id", "")),
        int(row.get("subject_id", 0)),
        row.get("opponent_id"),
        str(row.get("type", "")),
    )


def _row_sort_key(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)


def _load_run_rows(run_dir: Path, split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    split_dir = run_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"run split directory not found: {split_dir}")
    events: list[dict[str, Any]] = []
    near_misses: list[dict[str, Any]] = []
    for path in sorted(split_dir.glob("*.jsonl")):
        if path.name in ("errors.jsonl", "near_misses.jsonl"):
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    events.append(json.loads(line))
    nm_path = split_dir / "near_misses.jsonl"
    if nm_path.exists():
        with nm_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    near_misses.append(json.loads(line))
    return events, near_misses


def _resolve_run_dir(run: str, root: str | Path | None) -> Path:
    p = Path(run)
    if p.exists() and p.is_dir():
        return p
    base = Path(root) if root is not None else data_root()
    return base / "events" / run


def compare_rows(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    kind: str,
    atol: float = 1e-6,
    base_key: Any = _event_base_key,
    ignore_fields: tuple[str, ...] = (),
) -> tuple[list[str], dict[str, int]]:
    """Compare two row lists and return human-readable item lines and counts."""
    lines: list[str] = []
    matches = 0
    mismatches = 0
    only_a = 0
    only_b = 0

    def _strip(row: dict[str, Any]) -> dict[str, Any]:
        if not ignore_fields:
            return row
        return {k: v for k, v in row.items() if k not in ignore_fields}

    groups_a: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    groups_b: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows_a:
        groups_a[base_key(row)].append(row)
    for row in rows_b:
        groups_b[base_key(row)].append(row)
    all_keys = sorted(set(groups_a) | set(groups_b), key=lambda k: json.dumps(k, default=str))
    for key in all_keys:
        ga = sorted(groups_a.get(key, []), key=_row_sort_key)
        gb = sorted(groups_b.get(key, []), key=_row_sort_key)
        used_b: set[int] = set()
        remaining_a: list[dict[str, Any]] = []
        for ra in ga:
            sa = _strip(ra)
            match_idx = None
            for j, rb in enumerate(gb):
                if j in used_b:
                    continue
                diffs = _rows_differ(sa, _strip(rb), atol)
                if not diffs:
                    match_idx = j
                    break
            if match_idx is None:
                remaining_a.append(ra)
            else:
                used_b.add(match_idx)
                matches += 1
                lines.append(f"MATCH    {kind} key={key} row={sa}")
        remaining_b = [rb for j, rb in enumerate(gb) if j not in used_b]
        pair_n = min(len(remaining_a), len(remaining_b))
        for i in range(pair_n):
            ra = _strip(remaining_a[i])
            rb = _strip(remaining_b[i])
            diffs = _rows_differ(ra, rb, atol)
            mismatches += 1
            lines.append(f"MISMATCH {kind} key={key} diffs={'; '.join(diffs)} | a={ra} | b={rb}")
        for ra in remaining_a[pair_n:]:
            only_a += 1
            lines.append(f"ONLY_A   {kind} key={key} row={_strip(ra)}")
        for rb in remaining_b[pair_n:]:
            only_b += 1
            lines.append(f"ONLY_B   {kind} key={key} row={_strip(rb)}")
    counts = {
        "a": len(rows_a),
        "b": len(rows_b),
        "matched": matches,
        "mismatched": mismatches,
        "only_a": only_a,
        "only_b": only_b,
    }
    return lines, counts


def compare_runs(
    run_a: str,
    run_b: str,
    *,
    split: str = "training",
    atol: float = 1e-6,
    root: str | Path | None = None,
    summary_only: bool = False,
) -> tuple[int, list[str]]:
    events_a, near_a = _load_run_rows(_resolve_run_dir(run_a, root), split)
    events_b, near_b = _load_run_rows(_resolve_run_dir(run_b, root), split)
    ev_lines, ev_counts = compare_rows(
        events_a,
        events_b,
        kind="event",
        atol=atol,
        base_key=_event_base_key,
        ignore_fields=("event_id",),
    )
    nm_lines, nm_counts = compare_rows(
        near_a,
        near_b,
        kind="near_miss",
        atol=atol,
        base_key=_near_base_key,
    )
    lines: list[str] = []
    if not summary_only:
        lines.extend(ev_lines)
        lines.extend(nm_lines)
    lines.append(
        f"events: a={ev_counts['a']} b={ev_counts['b']} "
        f"matched={ev_counts['matched']} mismatched={ev_counts['mismatched']} "
        f"only_a={ev_counts['only_a']} only_b={ev_counts['only_b']}"
    )
    lines.append(
        f"near_misses: a={nm_counts['a']} b={nm_counts['b']} "
        f"matched={nm_counts['matched']} mismatched={nm_counts['mismatched']} "
        f"only_a={nm_counts['only_a']} only_b={nm_counts['only_b']}"
    )
    ok = (
        ev_counts["mismatched"] == 0
        and ev_counts["only_a"] == 0
        and ev_counts["only_b"] == 0
        and nm_counts["mismatched"] == 0
        and nm_counts["only_a"] == 0
        and nm_counts["only_b"] == 0
    )
    return (0 if ok else 1), lines


def cmd_compare(args: argparse.Namespace) -> int:
    code, lines = compare_runs(
        args.run_a,
        args.run_b,
        split=args.split,
        atol=args.atol,
        summary_only=args.summary_only,
    )
    for line in lines:
        print(line)
    return code


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_time = sub.add_parser("time", help="measure per-scene load/layer/detector time")
    p_time.add_argument("--split", default="training")
    p_time.add_argument("--shards", default="20")
    p_time.add_argument("--detectors", default=DEFAULT_DETECTORS)
    p_time.add_argument("--limit", type=int, default=None, help="max scenes per shard")
    p_time.add_argument("--scenes", default=None, help="comma list/ranges of scene indices")
    p_time.add_argument("--repeat", type=int, default=1)
    p_time.add_argument("--no-layers", action="store_true", help="skip cProfile layer pass")
    p_time.add_argument("--json", action="store_true")
    p_time.set_defaults(func=cmd_time)

    p_cmp = sub.add_parser("compare", help="compare two run output directories")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--split", default="training")
    p_cmp.add_argument("--atol", type=float, default=1e-6)
    p_cmp.add_argument("--summary-only", action="store_true")
    p_cmp.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
