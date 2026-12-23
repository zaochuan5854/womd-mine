"""Compact per-shard scenario cache for WOMD (one ``.wmc`` file per shard).

File layout (all integers little-endian)::

    header:  b"WOMC" | uint16 version | uint16 reserved | uint32 scene_count
    scenes:  scene_count zstd-compressed scene payloads (back to back)
    index:   scene_count * struct("<QII")  (offset, compressed_length, raw_length)
    trailer: uint64 index_offset | uint32 scene_count | b"WMC1"

Each scene payload is compressed independently, so ``load_scenario`` reads only
the header, trailer, the small index, and the requested compressed frame.
Writes go to a temporary file in the same directory and are atomically renamed.

Coordinates are translated relative to ``Scenario.origin`` (already done by the
reader); storage quantizes:
- agent xy to 1 cm (or the smallest scale fitting the scene in int16),
- heading to 1e-4 rad (int16),
- velocity to 1 cm/s (int16),
- map polylines to 1 cm (or the smallest scale fitting the scene in int16).

Map polylines are simplified with Ramer-Douglas-Peucker at <= 3.5 cm before
quantization (combined error stays under 5 cm). All vertices referenced by
LaneNeighbor indices are force-retained, and neighbor indices are remapped to
the simplified polylines.
"""

from __future__ import annotations

import contextlib
import os
import struct
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard as zstd

from womomine.types import (
    Agents,
    Lane,
    LaneNeighbor,
    LaneType,
    MapData,
    RoadLine,
    Scenario,
    Signals,
    StopSign,
)

CACHE_MAGIC = b"WOMC"
CACHE_TRAILER_MAGIC = b"WMC1"
SCENE_MAGIC = b"SCN1"
CACHE_VERSION = 1
N_STEPS = 91

DEFAULT_DATA_ROOT = "/home/user/projects/womo_mine/data"


@dataclass(frozen=True)
class CacheConfig:
    # Bump CACHE_VERSION on incompatible changes.
    version: int = CACHE_VERSION
    zstd_level: int = 9
    # Int16 quantization scales (the stored scale is max(base, max_abs/32767)).
    agent_xy_base_scale: float = 0.01  # m
    map_xy_base_scale: float = 0.01  # m
    heading_scale: float = 1e-4  # rad
    vel_scale: float = 0.01  # m/s
    # RDP simplification tolerance before quantization. 0.035 m + <=1.1 cm
    # quantization keeps total geometric error under 5 cm.
    lane_simplify_tol_m: float = 0.035
    road_simplify_tol_m: float = 0.035


CONFIG = CacheConfig()


class CacheError(ValueError):
    """Raised for corrupt, truncated, or unsupported cache files."""


def data_root() -> Path:
    """Root directory for writable work data (``$WOMOMINE_DATA``)."""
    return Path(os.environ.get("WOMOMINE_DATA", DEFAULT_DATA_ROOT))


def cache_path(split: str, shard: int, root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else data_root()
    return base / "cache" / split / f"{int(shard):05d}.wmc"


# ---------------------------------------------------------------------------
# Binary reader / writer


class _Writer:
    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def raw(self, data: bytes) -> None:
        self.buf.extend(data)

    def u8(self, value: int) -> None:
        self.buf.extend(struct.pack("<B", int(value)))

    def i8(self, value: int) -> None:
        self.buf.extend(struct.pack("<b", int(value)))

    def i32(self, value: int) -> None:
        self.buf.extend(struct.pack("<i", int(value)))

    def u32(self, value: int) -> None:
        self.buf.extend(struct.pack("<I", int(value)))

    def u64(self, value: int) -> None:
        self.buf.extend(struct.pack("<Q", int(value)))

    def i64(self, value: int) -> None:
        self.buf.extend(struct.pack("<q", int(value)))

    def f32(self, value: float) -> None:
        self.buf.extend(struct.pack("<f", float(value)))

    def f64(self, value: float) -> None:
        self.buf.extend(struct.pack("<d", float(value)))

    def varint(self, value: int) -> None:
        if value < 0:
            raise CacheError(f"cannot encode negative varint {value}")
        while True:
            b = value & 0x7F
            value >>= 7
            if value:
                self.buf.append(b | 0x80)
            else:
                self.buf.append(b)
                return

    def string(self, value: str) -> None:
        encoded = value.encode("utf-8")
        self.varint(len(encoded))
        self.raw(encoded)

    def int_list(self, values: Iterable[int]) -> None:
        vals = [int(v) for v in values]
        self.varint(len(vals))
        for v in vals:
            self.varint(v)

    def array(self, arr: np.ndarray) -> None:
        self.raw(np.ascontiguousarray(arr).tobytes())


class _Reader:
    __slots__ = ("buf", "pos", "end")

    def __init__(self, data: bytes | memoryview) -> None:
        self.buf = memoryview(data)
        self.pos = 0
        self.end = len(self.buf)

    @property
    def remaining(self) -> int:
        return self.end - self.pos

    def _need(self, n: int) -> int:
        if n < 0 or self.pos + n > self.end:
            raise CacheError(
                f"unexpected end of scene payload at offset {self.pos}: need {n}, "
                f"have {self.remaining}"
            )
        start = self.pos
        self.pos += n
        return start

    def take(self, n: int) -> bytes:
        start = self._need(n)
        return bytes(self.buf[start : start + n])

    def u8(self) -> int:
        return struct.unpack_from("<B", self.buf, self._need(1))[0]

    def i8(self) -> int:
        return struct.unpack_from("<b", self.buf, self._need(1))[0]

    def i32(self) -> int:
        return struct.unpack_from("<i", self.buf, self._need(4))[0]

    def u32(self) -> int:
        return struct.unpack_from("<I", self.buf, self._need(4))[0]

    def u64(self) -> int:
        return struct.unpack_from("<Q", self.buf, self._need(8))[0]

    def i64(self) -> int:
        return struct.unpack_from("<q", self.buf, self._need(8))[0]

    def f32(self) -> float:
        return struct.unpack_from("<f", self.buf, self._need(4))[0]

    def f64(self) -> float:
        return struct.unpack_from("<d", self.buf, self._need(8))[0]

    def varint(self) -> int:
        shift = 0
        result = 0
        while True:
            if shift > 63:
                raise CacheError("varint too long in scene payload")
            byte = self.u8()
            result |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return result
            shift += 7

    def string(self) -> str:
        n = self.varint()
        return self.take(n).decode("utf-8")

    def int_list(self) -> list[int]:
        n = self.varint()
        return [self.varint() for _ in range(n)]

    def array(self, dtype: str, count: int) -> np.ndarray:
        dt = np.dtype(dtype)
        nbytes = int(dt.itemsize) * int(count)
        start = self._need(nbytes)
        return np.frombuffer(self.buf, dtype=dt, count=count, offset=start).copy()


# ---------------------------------------------------------------------------
# Geometry helpers


def _rdp_mask(pts: np.ndarray, eps: float) -> np.ndarray:
    """Return boolean mask of points retained by Ramer-Douglas-Peucker."""
    n = len(pts)
    if n <= 2:
        return np.ones(n, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p0 = pts[a]
        p1 = pts[b]
        seg = p1 - p0
        l2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        mid = pts[a + 1 : b]
        rel = mid - p0
        if l2 == 0.0:
            d = np.sqrt(rel[:, 0] * rel[:, 0] + rel[:, 1] * rel[:, 1])
        else:
            t = (rel[:, 0] * seg[0] + rel[:, 1] * seg[1]) / l2
            t = np.clip(t, 0.0, 1.0)
            dx = rel[:, 0] - t * seg[0]
            dy = rel[:, 1] - t * seg[1]
            d = np.sqrt(dx * dx + dy * dy)
        j = int(np.argmax(d))
        if float(d[j]) > eps:
            k = a + 1 + j
            keep[k] = True
            stack.append((a, k))
            stack.append((k, b))
    return keep


def _simplify_lane_points(pts: np.ndarray, forced: set[int], eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Simplify one lane centerline, retaining every index in ``forced``.

    Returns (simplified_points, old_index_to_new_index).
    """
    n = len(pts)
    if n == 0:
        if forced:
            raise CacheError("lane has no points but neighbor references indices")
        return pts.astype(np.float32), np.zeros((0,), dtype=np.int64)
    if n == 1:
        if forced - {0}:
            raise CacheError("lane has 1 point but neighbor references other indices")
        return pts.astype(np.float32), np.zeros((1,), dtype=np.int64)
    anchors = sorted({0, n - 1} | forced)
    if anchors[0] < 0 or anchors[-1] >= n:
        raise CacheError(f"neighbor index out of range for lane with {n} points")
    pts64 = np.asarray(pts, dtype=np.float64)
    keep = np.zeros(n, dtype=bool)
    for a, b in zip(anchors, anchors[1:], strict=False):
        if b <= a:
            keep[a] = True
            continue
        sub = _rdp_mask(pts64[a : b + 1], eps)
        keep[a : b + 1] |= sub
    new_idx = np.flatnonzero(keep)
    old_to_new = np.full(n, -1, dtype=np.int64)
    old_to_new[new_idx] = np.arange(len(new_idx))
    return np.asarray(pts[new_idx], dtype=np.float32), old_to_new


def simplify_lanes(lanes: dict[int, Lane], tol_m: float) -> tuple[dict[int, Lane], dict[int, np.ndarray]]:
    """Simplify lane centerlines and remap all LaneNeighbor indices.

    Every index referenced by any neighbor (self or neighbor side) is kept as an
    exact vertex, so the remapping is an exact correspondence even on collinear
    runs. Returns (new_lanes, old_to_new_maps).
    """
    forced: dict[int, set[int]] = {lid: set() for lid in lanes}
    for lid, lane in lanes.items():
        npts = len(lane.centerline)
        for side in (lane.left_neighbors, lane.right_neighbors):
            for nb in side:
                if not (0 <= nb.self_start <= nb.self_end < npts):
                    raise CacheError(
                        f"lane {lid}: invalid self neighbor indices "
                        f"{nb.self_start}..{nb.self_end} for {npts} points"
                    )
                forced[lid].update((nb.self_start, nb.self_end))
                if nb.lane_id not in lanes:
                    raise CacheError(f"lane {lid}: neighbor lane {nb.lane_id} not present")
                target = lanes[nb.lane_id]
                tnpts = len(target.centerline)
                if not (0 <= nb.nbr_start <= nb.nbr_end < tnpts):
                    raise CacheError(
                        f"lane {lid}: invalid neighbor indices {nb.nbr_start}..{nb.nbr_end} "
                        f"for lane {nb.lane_id} with {tnpts} points"
                    )
                forced[nb.lane_id].update((nb.nbr_start, nb.nbr_end))

    new_points: dict[int, np.ndarray] = {}
    maps: dict[int, np.ndarray] = {}
    for lid, lane in lanes.items():
        pts, mapping = _simplify_lane_points(lane.centerline, forced[lid], tol_m)
        new_points[lid] = pts
        maps[lid] = mapping

    out: dict[int, Lane] = {}
    for lid, lane in lanes.items():
        maps_self = maps[lid]
        left: list[LaneNeighbor] = []
        right: list[LaneNeighbor] = []
        for side_in, side_out in ((lane.left_neighbors, left), (lane.right_neighbors, right)):
            for nb in side_in:
                maps_nbr = maps[nb.lane_id]
                side_out.append(
                    LaneNeighbor(
                        lane_id=int(nb.lane_id),
                        self_start=int(maps_self[nb.self_start]),
                        self_end=int(maps_self[nb.self_end]),
                        nbr_start=int(maps_nbr[nb.nbr_start]),
                        nbr_end=int(maps_nbr[nb.nbr_end]),
                    )
                )
        out[lid] = Lane(
            id=int(lane.id),
            type=LaneType(int(lane.type)),
            speed_limit_mps=lane.speed_limit_mps,
            interpolating=bool(lane.interpolating),
            centerline=new_points[lid],
            entry_lanes=[int(v) for v in lane.entry_lanes],
            exit_lanes=[int(v) for v in lane.exit_lanes],
            left_neighbors=left,
            right_neighbors=right,
        )
    return out, maps


def _simplify_polyline(pts: np.ndarray, eps: float) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) <= 2:
        return arr.copy()
    keep = _rdp_mask(np.asarray(arr, dtype=np.float64), eps)
    return arr[keep].copy()


def _quantize_points(points: np.ndarray, scale: float) -> np.ndarray:
    if points.size == 0:
        return np.zeros((0, 2), dtype="<i2")
    q = np.rint(np.asarray(points, dtype=np.float64) / scale)
    q = np.clip(q, -32767, 32767)
    return q.astype("<i2")


def _dequantize_points(q: np.ndarray, scale: float) -> np.ndarray:
    if q.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return (q.astype(np.float32) * np.float32(scale)).reshape(-1, 2)


def _concat_offsets(lengths: Iterable[int]) -> np.ndarray:
    vals = [0]
    total = 0
    for n in lengths:
        total += int(n)
        vals.append(total)
    return np.asarray(vals, dtype="<u4")


# ---------------------------------------------------------------------------
# Scene payload encoding / decoding


def encode_scene(scn: Scenario, config: CacheConfig = CONFIG) -> bytes:
    """Serialize one Scenario to an uncompressed payload (without file magic)."""
    w = _Writer()
    w.raw(SCENE_MAGIC)
    w.string(scn.scenario_id)
    w.string(scn.split)
    w.i64(scn.shard)
    w.i64(scn.index)
    origin = np.asarray(scn.origin, dtype=np.float64).reshape(-1)
    if origin.shape != (3,):
        raise CacheError(f"origin must have shape (3,), got {origin.shape}")
    w.array(origin)
    w.i32(scn.current_time_index)
    w.i32(scn.sdc_index)
    w.int_list(scn.ttp_indices)
    w.int_list(scn.objects_of_interest)

    # --- Agents ---
    ag = scn.agents
    n = int(len(ag.ids))
    valid = np.asarray(ag.valid, dtype=bool)
    if valid.shape != (n, N_STEPS):
        raise CacheError(f"agents.valid must have shape ({n}, {N_STEPS}), got {valid.shape}")
    xy = np.asarray(ag.xy, dtype=np.float64)
    heading = np.asarray(ag.heading, dtype=np.float64)
    vel = np.asarray(ag.vel, dtype=np.float64)
    if xy.shape != (n, N_STEPS, 2) or heading.shape != (n, N_STEPS) or vel.shape != (n, N_STEPS, 2):
        raise CacheError("agent array shapes do not match agents.valid")
    xy_valid = xy[valid]
    if xy_valid.size and np.all(np.isfinite(xy_valid)):
        agent_max = float(np.max(np.abs(xy_valid)))
    elif xy_valid.size:
        finite = xy_valid[np.isfinite(xy_valid)]
        agent_max = float(np.max(np.abs(finite))) if finite.size else 0.0
    else:
        agent_max = 0.0
    agent_scale = max(config.agent_xy_base_scale, agent_max / 32767.0)
    map_scale = _map_scale(scn, config)
    heading_valid = heading[valid]
    if heading_valid.size and np.all(np.isfinite(heading_valid)):
        heading_max = float(np.max(np.abs(heading_valid)))
    elif heading_valid.size:
        finite_h = heading_valid[np.isfinite(heading_valid)]
        heading_max = float(np.max(np.abs(finite_h))) if finite_h.size else 0.0
    else:
        heading_max = 0.0
    heading_scale = max(config.heading_scale, heading_max / 32767.0)

    w.f64(agent_scale)
    w.f64(map_scale)
    w.f64(heading_scale)
    w.u32(n)
    w.array(np.asarray(ag.ids, dtype="<i8"))
    w.array(np.asarray(ag.types, dtype="<i1"))
    w.array(np.asarray(ag.size, dtype="<f4"))
    # valid bitmask (packbits needs uint8)
    bits = np.packbits(valid.reshape(-1).astype(np.uint8), bitorder="little")
    w.raw(bits.tobytes())
    xy_safe = np.where(valid[:, :, None], np.nan_to_num(xy), 0.0)
    xy_q = np.rint(xy_safe / agent_scale).clip(-32767, 32767).astype("<i2")
    w.array(xy_q)
    h_safe = np.where(valid, np.nan_to_num(heading), 0.0)
    h_q = np.rint(h_safe / heading_scale).clip(-32767, 32767).astype("<i2")
    w.array(h_q)
    v_safe = np.where(valid[:, :, None], np.nan_to_num(vel), 0.0)
    v_q = np.rint(v_safe / config.vel_scale).clip(-32767, 32767).astype("<i2")
    w.array(v_q)

    # --- Map ---
    lanes, _ = simplify_lanes(scn.map.lanes, config.lane_simplify_tol_m)
    _encode_map(w, scn, lanes, map_scale, config)

    # --- Signals ---
    sig = scn.signals
    k = int(len(sig.lane_ids))
    lane_ids = np.asarray(sig.lane_ids, dtype="<i8")
    state = np.asarray(sig.state, dtype="<i1")
    stop = np.asarray(sig.stop_point, dtype="<f4")
    if len(lane_ids) != k or state.shape != (k, N_STEPS) or stop.shape != (k, 2):
        raise CacheError("signals array shapes are inconsistent")
    w.u32(k)
    w.array(lane_ids)
    w.array(state)
    w.array(stop)

    return bytes(w.buf)


def _map_scale(scn: Scenario, config: CacheConfig) -> float:
    max_abs = 0.0
    arrays: list[np.ndarray] = []
    for lane in scn.map.lanes.values():
        arrays.append(np.asarray(lane.centerline, dtype=np.float64).reshape(-1))
    for edge in scn.map.road_edges:
        arrays.append(np.asarray(edge, dtype=np.float64).reshape(-1))
    for line in scn.map.road_lines:
        arrays.append(np.asarray(line.polyline, dtype=np.float64).reshape(-1))
    for poly in scn.map.crosswalks.values():
        arrays.append(np.asarray(poly, dtype=np.float64).reshape(-1))
    for poly in scn.map.driveways.values():
        arrays.append(np.asarray(poly, dtype=np.float64).reshape(-1))
    for ss in scn.map.stop_signs:
        arrays.append(np.asarray(ss.position, dtype=np.float64).reshape(-1))
    for arr in arrays:
        finite = arr[np.isfinite(arr)]
        if finite.size:
            max_abs = max(max_abs, float(np.max(np.abs(finite))))
    return max(config.map_xy_base_scale, max_abs / 32767.0)


def _encode_map(
    w: _Writer,
    scn: Scenario,
    lanes: dict[int, Lane],
    scale: float,
    config: CacheConfig,
) -> None:
    m = scn.map
    lane_list = list(lanes.values())
    n_lanes = len(lane_list)
    w.u32(n_lanes)
    w.array(np.asarray([lane.id for lane in lane_list], dtype="<i8"))
    w.array(np.asarray([int(lane.type) for lane in lane_list], dtype="<i1"))
    w.array(np.asarray([1 if lane.interpolating else 0 for lane in lane_list], dtype="<u1"))
    speed = np.asarray(
        [
            np.nan if lane.speed_limit_mps is None else float(lane.speed_limit_mps)
            for lane in lane_list
        ],
        dtype="<f4",
    )
    w.array(speed)

    all_lane_pts = [
        np.asarray(lane.centerline, dtype=np.float32).reshape(-1, 2) for lane in lane_list
    ]
    w.array(_concat_offsets(len(p) for p in all_lane_pts))
    if all_lane_pts:
        flattened = np.concatenate(all_lane_pts, axis=0)
    else:
        flattened = np.zeros((0, 2), dtype=np.float32)
    w.array(_quantize_points(flattened, scale))

    for attr in ("entry_lanes", "exit_lanes"):
        lists = [getattr(lane, attr) for lane in lane_list]
        w.array(_concat_offsets(len(x) for x in lists))
        flat = [int(v) for x in lists for v in x]
        w.array(np.asarray(flat, dtype="<i8"))

    for attr in ("left_neighbors", "right_neighbors"):
        lists = [getattr(lane, attr) for lane in lane_list]
        w.array(_concat_offsets(len(x) for x in lists))
        flat_nb = [nb for x in lists for nb in x]
        w.array(np.asarray([nb.lane_id for nb in flat_nb], dtype="<i8"))
        w.array(np.asarray([nb.self_start for nb in flat_nb], dtype="<i4"))
        w.array(np.asarray([nb.self_end for nb in flat_nb], dtype="<i4"))
        w.array(np.asarray([nb.nbr_start for nb in flat_nb], dtype="<i4"))
        w.array(np.asarray([nb.nbr_end for nb in flat_nb], dtype="<i4"))

    # Stop signs
    signs = m.stop_signs
    w.u32(len(signs))
    w.array(_concat_offsets(len(ss.lane_ids) for ss in signs))
    w.array(np.asarray([int(v) for ss in signs for v in ss.lane_ids], dtype="<i8"))
    if signs:
        sign_pos = np.stack([np.asarray(ss.position, dtype=np.float32).reshape(2) for ss in signs])
    else:
        sign_pos = np.zeros((0, 2), dtype=np.float32)
    w.array(_quantize_points(sign_pos, scale))

    # Polygon maps dict[int, poly]
    for name, poly_map in (("crosswalk", m.crosswalks), ("driveway", m.driveways)):
        items = list(poly_map.items())
        w.u32(len(items))
        w.array(np.asarray([int(k) for k, _ in items], dtype="<i8"))
        polys = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for _, p in items]
        w.array(_concat_offsets(len(p) for p in polys))
        flat = np.concatenate(polys, axis=0) if polys else np.zeros((0, 2), dtype=np.float32)
        w.array(_quantize_points(flat, scale))
        del name

    # Road edges
    edges = [_simplify_polyline(e, config.road_simplify_tol_m) for e in m.road_edges]
    w.u32(len(edges))
    w.array(_concat_offsets(len(e) for e in edges))
    flat = np.concatenate(edges, axis=0) if edges else np.zeros((0, 2), dtype=np.float32)
    w.array(_quantize_points(flat, scale))

    # Road lines
    lines = [
        (int(rl.type), _simplify_polyline(rl.polyline, config.road_simplify_tol_m))
        for rl in m.road_lines
    ]
    w.u32(len(lines))
    w.array(np.asarray([t for t, _ in lines], dtype="<i1"))
    w.array(_concat_offsets(len(p) for _, p in lines))
    flat = (
        np.concatenate([p for _, p in lines], axis=0)
        if lines
        else np.zeros((0, 2), dtype=np.float32)
    )
    w.array(_quantize_points(flat, scale))


def decode_scene(payload: bytes, config: CacheConfig = CONFIG) -> Scenario:
    """Decode an uncompressed scene payload produced by ``encode_scene``."""
    r = _Reader(payload)
    if r.take(4) != SCENE_MAGIC:
        raise CacheError("bad scene payload magic")
    scenario_id = r.string()
    split = r.string()
    shard = r.i64()
    index = r.i64()
    origin = r.array("<f8", 3)
    current_time_index = r.i32()
    sdc_index = r.i32()
    ttp_indices = r.int_list()
    objects_of_interest = r.int_list()
    agent_scale = r.f64()
    map_scale = r.f64()
    heading_scale = r.f64()
    if not (agent_scale > 0 and map_scale > 0 and heading_scale > 0):
        raise CacheError("invalid quantization scale in cache")
    n = r.u32()
    ids = r.array("<i8", n)
    types = r.array("<i1", n)
    size = r.array("<f4", n * 2).reshape(n, 2)
    n_bits = n * N_STEPS
    n_valid_bytes = (n_bits + 7) // 8
    valid_packed = np.frombuffer(r.take(n_valid_bytes), dtype=np.uint8)
    valid = np.unpackbits(valid_packed, bitorder="little")[:n_bits].astype(bool).reshape(n, N_STEPS)
    xy_q = r.array("<i2", n * N_STEPS * 2).reshape(n, N_STEPS, 2)
    h_q = r.array("<i2", n * N_STEPS).reshape(n, N_STEPS)
    v_q = r.array("<i2", n * N_STEPS * 2).reshape(n, N_STEPS, 2)
    xy = xy_q.astype(np.float32) * np.float32(agent_scale)
    heading = h_q.astype(np.float32) * np.float32(heading_scale)
    vel = v_q.astype(np.float32) * np.float32(config.vel_scale)
    xy[~valid] = np.nan
    heading[~valid] = np.nan
    vel[~valid] = np.nan
    agents = Agents(
        ids=ids,
        types=types,
        valid=valid,
        xy=xy,
        heading=heading,
        vel=vel,
        size=size,
    )

    map_data = _decode_map(r, map_scale)

    k = r.u32()
    sig_lane_ids = r.array("<i8", k)
    sig_state = r.array("<i1", k * N_STEPS).reshape(k, N_STEPS)
    sig_stop = r.array("<f4", k * 2).reshape(k, 2)
    signals = Signals(lane_ids=sig_lane_ids, state=sig_state, stop_point=sig_stop)

    if r.remaining != 0:
        raise CacheError(f"trailing {r.remaining} bytes in scene payload")

    return Scenario(
        scenario_id=scenario_id,
        split=split,
        shard=int(shard),
        index=int(index),
        origin=origin,
        current_time_index=current_time_index,
        sdc_index=sdc_index,
        ttp_indices=ttp_indices,
        objects_of_interest=objects_of_interest,
        agents=agents,
        map=map_data,
        signals=signals,
    )


def _decode_points(r: _Reader, offsets: np.ndarray, scale: float) -> tuple[list[np.ndarray], np.ndarray]:
    total = int(offsets[-1]) if len(offsets) else 0
    q = r.array("<i2", total * 2).reshape(total, 2)
    flattened = q.astype(np.float32) * np.float32(scale)
    polys = [
        flattened[int(offsets[i]) : int(offsets[i + 1])].copy() for i in range(len(offsets) - 1)
    ]
    return polys, flattened


def _decode_map(r: _Reader, scale: float) -> MapData:
    n_lanes = r.u32()
    lane_ids = r.array("<i8", n_lanes)
    lane_types = r.array("<i1", n_lanes)
    lane_interp = r.array("<u1", n_lanes)
    lane_speed = r.array("<f4", n_lanes)
    point_offsets = r.array("<u4", n_lanes + 1)
    lane_polys, _ = _decode_points(r, point_offsets, scale)

    entry_offsets = r.array("<u4", n_lanes + 1)
    entry_flat = r.array("<i8", int(entry_offsets[-1]) if n_lanes else 0)
    exit_offsets = r.array("<u4", n_lanes + 1)
    exit_flat = r.array("<i8", int(exit_offsets[-1]) if n_lanes else 0)

    neighbor_sides: list[list[list[LaneNeighbor]]] = []
    for _ in range(2):
        offsets = r.array("<u4", n_lanes + 1)
        b = int(offsets[-1]) if n_lanes else 0
        nb_lane = r.array("<i8", b)
        nb_ss = r.array("<i4", b)
        nb_se = r.array("<i4", b)
        nb_ns = r.array("<i4", b)
        nb_ne = r.array("<i4", b)
        per_lane: list[list[LaneNeighbor]] = []
        for i in range(n_lanes):
            a0, a1 = int(offsets[i]), int(offsets[i + 1])
            per_lane.append(
                [
                    LaneNeighbor(
                        lane_id=int(nb_lane[j]),
                        self_start=int(nb_ss[j]),
                        self_end=int(nb_se[j]),
                        nbr_start=int(nb_ns[j]),
                        nbr_end=int(nb_ne[j]),
                    )
                    for j in range(a0, a1)
                ]
            )
        neighbor_sides.append(per_lane)

    lanes: dict[int, Lane] = {}
    for i in range(n_lanes):
        lid = int(lane_ids[i])
        speed = float(lane_speed[i])
        lane = Lane(
            id=lid,
            type=LaneType(int(lane_types[i])),
            speed_limit_mps=None if np.isnan(speed) else speed,
            interpolating=bool(lane_interp[i]),
            centerline=lane_polys[i],
            entry_lanes=[int(v) for v in entry_flat[int(entry_offsets[i]) : int(entry_offsets[i + 1])]],
            exit_lanes=[int(v) for v in exit_flat[int(exit_offsets[i]) : int(exit_offsets[i + 1])]],
            left_neighbors=neighbor_sides[0][i],
            right_neighbors=neighbor_sides[1][i],
        )
        lanes[lid] = lane

    # Stop signs
    n_signs = r.u32()
    sign_lane_offsets = r.array("<u4", n_signs + 1)
    sign_lane_flat = r.array("<i8", int(sign_lane_offsets[-1]) if n_signs else 0)
    sign_q = r.array("<i2", n_signs * 2).reshape(n_signs, 2)
    sign_pos = sign_q.astype(np.float32) * np.float32(scale)
    stop_signs = [
        StopSign(
            lane_ids=[
                int(v)
                for v in sign_lane_flat[int(sign_lane_offsets[i]) : int(sign_lane_offsets[i + 1])]
            ],
            position=sign_pos[i].copy(),
        )
        for i in range(n_signs)
    ]

    # Crosswalks and driveways
    poly_dicts: list[dict[int, np.ndarray]] = []
    for _ in range(2):
        count = r.u32()
        ids = r.array("<i8", count)
        offsets = r.array("<u4", count + 1)
        polys, _ = _decode_points(r, offsets, scale)
        poly_dicts.append({int(ids[i]): polys[i] for i in range(count)})
    crosswalks, driveways = poly_dicts

    # Road edges
    n_edges = r.u32()
    edge_offsets = r.array("<u4", n_edges + 1)
    road_edges, _ = _decode_points(r, edge_offsets, scale)

    # Road lines
    n_lines = r.u32()
    line_types = r.array("<i1", n_lines)
    line_offsets = r.array("<u4", n_lines + 1)
    line_polys, _ = _decode_points(r, line_offsets, scale)
    road_lines = [
        RoadLine(type=int(line_types[i]), polyline=line_polys[i]) for i in range(n_lines)
    ]

    return MapData(
        lanes=lanes,
        stop_signs=stop_signs,
        crosswalks=crosswalks,
        driveways=driveways,
        road_edges=road_edges,
        road_lines=road_lines,
    )


# ---------------------------------------------------------------------------
# Cache file I/O


_HEADER_STRUCT = struct.Struct("<4sHHI")
_INDEX_STRUCT = struct.Struct("<QII")
_TRAILER_STRUCT = struct.Struct("<QI4s")
_HEADER_SIZE = _HEADER_STRUCT.size
_TRAILER_SIZE = _TRAILER_STRUCT.size


def write_cache_payloads(
    payloads: Iterable[bytes],
    path: str | Path,
    config: CacheConfig = CONFIG,
    before_commit: Callable[[], None] | None = None,
) -> int:
    """Compress already-encoded scene payloads into a cache file atomically.

    ``before_commit`` is called after the temporary file is fully written and
    fsynced, just before the atomic rename (used to enforce free-space limits).
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    compressor = zstd.ZstdCompressor(
        level=config.zstd_level, write_checksum=True, write_content_size=True
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    offsets: list[tuple[int, int, int]] = []
    count = 0
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(_HEADER_STRUCT.pack(CACHE_MAGIC, config.version, 0, 0))
            for payload in payloads:
                if payload[:4] != SCENE_MAGIC:
                    raise CacheError("scene payload does not start with scene magic")
                compressed = compressor.compress(payload)
                offset = fh.tell()
                fh.write(compressed)
                offsets.append((offset, len(compressed), len(payload)))
                count += 1
            index_offset = fh.tell()
            for off, clen, rlen in offsets:
                if clen > 0xFFFFFFFF or rlen > 0xFFFFFFFF:
                    raise CacheError("scene frame too large for cache index")
                fh.write(_INDEX_STRUCT.pack(off, clen, rlen))
            fh.write(_TRAILER_STRUCT.pack(index_offset, count, CACHE_TRAILER_MAGIC))
            fh.seek(0)
            fh.write(_HEADER_STRUCT.pack(CACHE_MAGIC, config.version, 0, count))
            fh.flush()
            os.fsync(fh.fileno())
        if before_commit is not None:
            before_commit()
        os.replace(tmp_path, target)
        # fsync the directory so the rename is durable as well.
        with contextlib.suppress(OSError):
            dir_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return count


def write_cache(
    scenarios: Iterable[Scenario],
    path: str | Path,
    config: CacheConfig = CONFIG,
    before_commit: Callable[[], None] | None = None,
) -> int:
    """Write scenarios to a cache file atomically and return the scene count."""
    payloads = (encode_scene(scn, config) for scn in scenarios)
    return write_cache_payloads(payloads, path, config, before_commit=before_commit)


@dataclass
class _CacheLayout:
    path: Path
    version: int
    scene_count: int
    index_offset: int
    file_size: int
    index: list[tuple[int, int, int]]


def _read_header_and_trailer(fh, path: Path, file_size: int) -> tuple[int, int, int]:
    if file_size < _HEADER_SIZE + _TRAILER_SIZE:
        raise CacheError(f"{path}: file too small to be a cache")
    fh.seek(0)
    header = fh.read(_HEADER_SIZE)
    if len(header) != _HEADER_SIZE:
        raise CacheError(f"{path}: truncated cache header")
    magic, version, _reserved, scene_count = _HEADER_STRUCT.unpack(header)
    if magic != CACHE_MAGIC:
        raise CacheError(f"{path}: bad magic {magic!r}")
    fh.seek(file_size - _TRAILER_SIZE)
    trailer = fh.read(_TRAILER_SIZE)
    if len(trailer) != _TRAILER_SIZE:
        raise CacheError(f"{path}: truncated cache trailer")
    index_offset, trailer_count, tmagic = _TRAILER_STRUCT.unpack(trailer)
    if tmagic != CACHE_TRAILER_MAGIC:
        raise CacheError(f"{path}: bad trailer magic {tmagic!r}")
    if trailer_count != scene_count:
        raise CacheError(
            f"{path}: scene count mismatch header={scene_count} trailer={trailer_count}"
        )
    return version, scene_count, index_offset


def _read_index(fh, path: Path, file_size: int, scene_count: int, index_offset: int) -> list[tuple[int, int, int]]:
    expected_index_bytes = scene_count * _INDEX_STRUCT.size
    if index_offset < _HEADER_SIZE or index_offset + expected_index_bytes != file_size - _TRAILER_SIZE:
        raise CacheError(f"{path}: invalid index offset/length")
    fh.seek(index_offset)
    raw = fh.read(expected_index_bytes)
    if len(raw) != expected_index_bytes:
        raise CacheError(f"{path}: truncated cache index")
    entries: list[tuple[int, int, int]] = []
    prev_end = _HEADER_SIZE
    for i in range(scene_count):
        off, clen, rlen = _INDEX_STRUCT.unpack_from(raw, i * _INDEX_STRUCT.size)
        if off < _HEADER_SIZE or clen == 0 or rlen < len(SCENE_MAGIC):
            raise CacheError(f"{path}: invalid index entry {i}")
        if off != prev_end:
            raise CacheError(f"{path}: non-contiguous scene frame at index {i}")
        if off + clen > index_offset:
            raise CacheError(f"{path}: scene frame {i} extends past index")
        entries.append((off, clen, rlen))
        prev_end = off + clen
    if prev_end != index_offset:
        raise CacheError(f"{path}: index does not start immediately after last scene")
    return entries


def _open_layout(path: str | Path, check_version: bool = True) -> _CacheLayout:
    p = Path(path)
    try:
        file_size = p.stat().st_size
    except OSError as exc:
        raise CacheError(f"cannot stat cache {p}: {exc}") from exc
    with p.open("rb") as fh:
        version, scene_count, index_offset = _read_header_and_trailer(fh, p, file_size)
        if check_version and version != CACHE_VERSION:
            raise CacheError(f"{p}: unsupported cache version {version}")
        index = _read_index(fh, p, file_size, scene_count, index_offset)
    return _CacheLayout(
        path=p,
        version=version,
        scene_count=scene_count,
        index_offset=index_offset,
        file_size=file_size,
        index=index,
    )


def _load_from_layout(
    layout: _CacheLayout,
    index: int,
    config: CacheConfig = CONFIG,
) -> Scenario:
    if index < 0 or index >= layout.scene_count:
        raise IndexError(f"scene index {index} out of range (0..{layout.scene_count - 1})")
    off, clen, rlen = layout.index[index]
    with layout.path.open("rb") as fh:
        fh.seek(off)
        compressed = fh.read(clen)
    if len(compressed) != clen:
        raise CacheError(f"{layout.path}: truncated scene frame {index}")
    try:
        dctx = zstd.ZstdDecompressor()
        payload = dctx.decompress(compressed, max_output_size=rlen)
    except zstd.ZstdError as exc:
        raise CacheError(f"{layout.path}: cannot decompress scene {index}: {exc}") from exc
    if len(payload) != rlen:
        raise CacheError(
            f"{layout.path}: scene {index} raw length mismatch: {len(payload)} != {rlen}"
        )
    return decode_scene(payload, config)


def iter_cache(path: str | Path, config: CacheConfig = CONFIG) -> Iterator[Scenario]:
    """Yield all scenarios from a cache file in order."""
    layout = _open_layout(path)
    # Open once for sequential reads of the frames.
    with layout.path.open("rb") as fh:
        dctx = zstd.ZstdDecompressor()
        for i, (off, clen, rlen) in enumerate(layout.index):
            fh.seek(off)
            compressed = fh.read(clen)
            if len(compressed) != clen:
                raise CacheError(f"{layout.path}: truncated scene frame {i}")
            try:
                payload = dctx.decompress(compressed, max_output_size=rlen)
            except zstd.ZstdError as exc:
                raise CacheError(f"{layout.path}: cannot decompress scene {i}: {exc}") from exc
            if len(payload) != rlen:
                raise CacheError(f"{layout.path}: scene {i} raw length mismatch")
            yield decode_scene(payload, config)


def load_scenario(
    split: str,
    shard: int,
    index: int,
    root: str | Path | None = None,
    config: CacheConfig = CONFIG,
) -> Scenario:
    """Load a single scenario quickly from ``$WOMOMINE_DATA/cache``."""
    path = cache_path(split, shard, root)
    layout = _open_layout(path)
    return _load_from_layout(layout, index, config)


def validate_cache(path: str | Path, config: CacheConfig = CONFIG) -> bool:
    """Return True if the cache header/trailer/index/frames are all healthy.

    Every compressed frame is decompressed (zstd checksum verified) and its
    length checked. Corruption, truncation, or wrong version returns False.
    """
    try:
        layout = _open_layout(path)
        with layout.path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            for i, (off, clen, rlen) in enumerate(layout.index):
                fh.seek(off)
                compressed = fh.read(clen)
                if len(compressed) != clen:
                    return False
                payload = dctx.decompress(compressed, max_output_size=rlen)
                if len(payload) != rlen or payload[:4] != SCENE_MAGIC:
                    return False
                del i
        return True
    except (CacheError, OSError, zstd.ZstdError):
        return False
