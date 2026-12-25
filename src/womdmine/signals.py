"""Traffic-signal views, imputed-signal loading, and signal-control classification.

Imputed traffic-signal data
---------------------------
Source: Yan et al. (2025), "Improving Traffic Signal Data Quality for the
Waymo Open Motion Dataset", arXiv:2506.07150 (https://arxiv.org/abs/2506.07150).
License: PolyForm Noncommercial 1.0.0. This project is non-commercial, so the
data may be used here; remove this feature before any commercial use. The
external data archive is never committed to the repository.

The archive ``$WOMDMINE_DATA/signals/<split>.zip`` contains TFRecord shards with
minimal ``Scenario`` records (only ``scenario_id`` and ``dynamic_map_states``).
It was derived from WOMD v1.2.0 and is *not* shard-aligned with v1.3.1: in the
evaluated shards the same-named file had almost no scenario IDs in common, and
the records are distributed across the split's files in a different order. We
therefore never extract the archive (about 29 GB uncompressed); we stream it
member by member and keep only records whose ``scenario_id`` belongs to a
requested cached shard. The filtered result is stored compressed as
``$WOMDMINE_DATA/signals/cache/<split>/<shard:05d>.wms``.

Coordinates and conventions follow docs/architecture.md. Time is a step index
0..90 at 10 Hz (91 steps).
"""

from __future__ import annotations

import contextlib
import os
import struct
import tempfile
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import google_crc32c
import numpy as np
import zstandard as zstd

from womdmine.io.cache import cache_path, iter_cache
from womdmine.paths import data_root
from womdmine.protos.waymo_open_dataset.protos import scenario_pb2
from womdmine.types import Scenario, SignalState

N_STEPS = 91
SIGNAL_CACHE_SUFFIX = ".wms"
SIGNAL_CACHE_MAGIC = b"WOMS"
SIGNAL_CACHE_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sHHIQ")  # magic, version, reserved, shard, raw_len
_MASK_DELTA = 0xA282EAD8
_DEFAULT_ZSTD_LEVEL = 9


class SignalDataError(ValueError):
    """Raised for malformed signal archives or cache files."""


class SignalControl(StrEnum):
    """Five control categories from docs/event_spec.md section 3.6."""

    PROTECTED = "protected"
    PERMISSIVE = "permissive"
    RED = "red"
    UNCONTROLLED = "uncontrolled"
    AMBIGUOUS = "ambiguous"


class SignalSource(StrEnum):
    """Evidence source for ``signal_control`` (section 3.6)."""

    RECORDED = "recorded"
    IMPUTED = "imputed"
    INFERRED = "inferred"


# ---------------------------------------------------------------------------
# TFRecord stream reader for zip members (validates CRC32C)


def _masked_crc32c(data: bytes | memoryview) -> int:
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + _MASK_DELTA) & 0xFFFFFFFF


def _read_exact(stream, n: int, what: str) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise SignalDataError(f"truncated signal record while reading {what}")
    return data


def _iter_tfrecord_stream(stream, label: str):
    """Yield raw protobuf payloads from a binary TFRecord stream."""
    record_no = 0
    while True:
        header = stream.read(8)
        if len(header) == 0:
            return
        if len(header) != 8:
            raise SignalDataError(f"{label}: truncated length header at record {record_no}")
        (length,) = struct.unpack("<Q", header)
        len_crc_bytes = _read_exact(stream, 4, f"length CRC at record {record_no}")
        (len_crc,) = struct.unpack("<I", len_crc_bytes)
        if len_crc != _masked_crc32c(header):
            raise SignalDataError(f"{label}: length CRC mismatch at record {record_no}")
        payload = _read_exact(stream, length, f"payload at record {record_no}")
        data_crc_bytes = _read_exact(stream, 4, f"payload CRC at record {record_no}")
        (data_crc,) = struct.unpack("<I", data_crc_bytes)
        if data_crc != _masked_crc32c(payload):
            raise SignalDataError(f"{label}: payload CRC mismatch at record {record_no}")
        record_no += 1
        yield payload


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    result = 0
    n = len(buf)
    while True:
        if pos >= n or shift > 63:
            raise SignalDataError("malformed protobuf varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _scan_scenario_id(payload: bytes) -> str | None:
    """Extract top-level Scenario.scenario_id (field 5) without full parse.

    Signal records contain only scenario_id (5) and dynamic_map_states (7).
    The latter is huge, so filtering skips it without constructing protobuf
    messages. Returns None if field 5 is absent.
    """
    pos = 0
    n = len(payload)
    while pos < n:
        key, pos = _read_varint(payload, pos)
        field = key >> 3
        wire = key & 7
        if wire == 0:
            _, pos = _read_varint(payload, pos)
        elif wire == 1:
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(payload, pos)
            end = pos + length
            if end > n:
                raise SignalDataError("length-delimited field exceeds payload")
            if field == 5:
                return payload[pos:end].decode("utf-8")
            pos = end
        elif wire == 5:
            pos += 4
        else:
            raise SignalDataError(f"unsupported protobuf wire type {wire}")
        if pos > n:
            raise SignalDataError("protobuf field exceeds payload")
    return None


# ---------------------------------------------------------------------------
# Compact per-shard signal cache


@dataclass
class ImputedScenario:
    """Imputed lane signals for one scenario (lane_id -> int8 array of 91)."""

    scenario_id: str
    lanes: dict[int, np.ndarray] = field(default_factory=dict)

    def state(self, lane_id: int, t: int) -> int:
        arr = self.lanes.get(int(lane_id))
        if arr is None:
            return -1
        return int(arr[t])


@dataclass
class ImputedSignals:
    """Imputed signals loaded for one split/shard."""

    split: str
    shard: int
    scenarios: dict[str, ImputedScenario] = field(default_factory=dict)
    path: Path | None = None

    def __len__(self) -> int:
        return len(self.scenarios)

    def __contains__(self, scenario_id: str) -> bool:
        return scenario_id in self.scenarios

    def get_scenario(self, scenario_id: str) -> ImputedScenario | None:
        return self.scenarios.get(scenario_id)


@dataclass
class SignalBuildResult:
    split: str
    shard: int
    status: str  # "built" or "skipped"
    scenes: int = 0
    requested: int = 0
    missing: int = 0
    size_bytes: int = 0
    seconds: float = 0.0


class _BufWriter:
    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def varint(self, value: int) -> None:
        if value < 0:
            raise SignalDataError(f"negative varint {value}")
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
        self.buf.extend(encoded)

    def raw(self, data: bytes | memoryview) -> None:
        self.buf.extend(data)


class _BufReader:
    __slots__ = ("buf", "pos")

    def __init__(self, data: bytes | memoryview) -> None:
        self.buf = memoryview(data)
        self.pos = 0

    def _take(self, n: int) -> memoryview:
        if n < 0 or self.pos + n > len(self.buf):
            raise SignalDataError("truncated signal cache payload")
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def varint(self) -> int:
        shift = 0
        result = 0
        while True:
            if shift > 63:
                raise SignalDataError("varint too long in signal cache")
            byte = int(self._take(1)[0])
            result |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                return result
            shift += 7

    def string(self) -> str:
        n = self.varint()
        return bytes(self._take(n)).decode("utf-8")

    def raw(self, n: int) -> bytes:
        return bytes(self._take(n))


def encode_signal_cache_payload(
    split: str,
    scenarios: Sequence[tuple[str, dict[int, np.ndarray]]],
) -> bytes:
    """Encode filtered imputed scenarios into the uncompressed cache payload."""
    w = _BufWriter()
    w.string(split)
    w.varint(len(scenarios))
    for sid, lanes in scenarios:
        w.string(sid)
        lane_ids = sorted(int(k) for k in lanes)
        w.varint(len(lane_ids))
        if lane_ids:
            w.raw(np.asarray(lane_ids, dtype="<i8").tobytes())
        for lid in lane_ids:
            arr = np.asarray(lanes[lid], dtype=np.int8)
            if arr.shape != (N_STEPS,):
                raise SignalDataError(f"scenario {sid}: lane {lid} state shape {arr.shape}")
            w.raw(arr.tobytes())
    return bytes(w.buf)


def decode_signal_cache_payload(
    payload: bytes, split: str, shard: int
) -> ImputedSignals:
    r = _BufReader(payload)
    cached_split = r.string()
    if cached_split != split:
        raise SignalDataError(f"signal cache split mismatch: {cached_split!r} != {split!r}")
    count = r.varint()
    scenarios: dict[str, ImputedScenario] = {}
    for _ in range(count):
        sid = r.string()
        k = r.varint()
        if k:
            lane_ids = np.frombuffer(r.raw(k * 8), dtype="<i8").copy()
        else:
            lane_ids = np.zeros((0,), dtype=np.int64)
        lanes: dict[int, np.ndarray] = {}
        for lid in lane_ids:
            arr = np.frombuffer(r.raw(N_STEPS), dtype=np.int8).copy()
            lanes[int(lid)] = arr
        scenarios[sid] = ImputedScenario(scenario_id=sid, lanes=lanes)
    if r.pos != len(r.buf):
        raise SignalDataError("trailing bytes in signal cache payload")
    return ImputedSignals(split=split, shard=int(shard), scenarios=scenarios)


def write_signal_cache(
    path: str | Path,
    split: str,
    shard: int,
    scenarios: Sequence[tuple[str, dict[int, np.ndarray]]],
    *,
    zstd_level: int = _DEFAULT_ZSTD_LEVEL,
) -> int:
    """Write one shard signal cache atomically and return its size in bytes."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = encode_signal_cache_payload(split, scenarios)
    compressed = zstd.ZstdCompressor(
        level=zstd_level, write_checksum=True, write_content_size=True
    ).compress(payload)
    header = _HEADER_STRUCT.pack(
        SIGNAL_CACHE_MAGIC, SIGNAL_CACHE_VERSION, 0, int(shard), len(payload)
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(header)
            fh.write(compressed)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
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
    return len(header) + len(compressed)


def _read_signal_cache_file(path: Path) -> ImputedSignals:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise SignalDataError(f"cannot read signal cache {path}: {exc}") from exc
    if len(raw) < _HEADER_STRUCT.size:
        raise SignalDataError(f"{path}: file too small to be a signal cache")
    magic, version, _reserved, shard, raw_len = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SIGNAL_CACHE_MAGIC:
        raise SignalDataError(f"{path}: bad signal cache magic {magic!r}")
    if version != SIGNAL_CACHE_VERSION:
        raise SignalDataError(f"{path}: unsupported signal cache version {version}")
    try:
        payload = zstd.ZstdDecompressor().decompress(
            raw[_HEADER_STRUCT.size :], max_output_size=int(raw_len)
        )
    except zstd.ZstdError as exc:
        raise SignalDataError(f"{path}: cannot decompress signal cache: {exc}") from exc
    if len(payload) != raw_len:
        raise SignalDataError(f"{path}: signal cache raw length mismatch")
    split = _split_from_cache_path(path)
    result = decode_signal_cache_payload(payload, split, int(shard))
    result.path = path
    return result


def _split_from_cache_path(path: Path) -> str:
    return path.parent.name


def signal_cache_path(
    split: str, shard: int, root: str | Path | None = None
) -> Path:
    base = Path(root) if root is not None else data_root()
    return base / "signals" / "cache" / split / f"{int(shard):05d}{SIGNAL_CACHE_SUFFIX}"


def signal_zip_path(split: str, root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else data_root()
    return base / "signals" / f"{split}.zip"


_LOADED_SIGNAL_CACHES: dict[tuple[str, str, int, int, int], ImputedSignals] = {}


def load_signal_cache_file(path: str | Path, split: str | None = None) -> ImputedSignals:
    p = Path(path)
    try:
        st = p.stat()
    except OSError as exc:
        raise SignalDataError(f"cannot stat signal cache {p}: {exc}") from exc
    key = (str(p.resolve()), split or _split_from_cache_path(p), st.st_mtime_ns, st.st_size, 0)
    cached = _LOADED_SIGNAL_CACHES.get(key)
    if cached is not None:
        return cached
    parsed = _read_signal_cache_file(p)
    if split is not None and parsed.split != split:
        raise SignalDataError(f"{p}: expected split {split!r}, got {parsed.split!r}")
    _LOADED_SIGNAL_CACHES[key] = parsed
    return parsed


def _iter_signal_zip_members(zf: zipfile.ZipFile, split: str) -> list[zipfile.ZipInfo]:
    members: list[zipfile.ZipInfo] = []
    for info in zf.infolist():
        name = info.filename
        if info.is_dir():
            continue
        if name.startswith("__MACOSX/") or "/__MACOSX/" in name:
            continue
        if not name.endswith("-new"):
            continue
        if not name.startswith(f"{split}/"):
            continue
        members.append(info)
    return members


def _decode_signal_proto(
    payload: bytes, proto: scenario_pb2.Scenario
) -> None:
    try:
        proto.ParseFromString(payload)
    except Exception as exc:  # protobuf DecodeError
        raise SignalDataError(f"invalid signal scenario protobuf: {exc}") from exc


def _extract_lanes(proto: scenario_pb2.Scenario, scenario_id: str) -> dict[int, np.ndarray]:
    dms = proto.dynamic_map_states
    if len(dms) != N_STEPS:
        raise SignalDataError(
            f"scenario {scenario_id}: expected {N_STEPS} dynamic_map_states, got {len(dms)}"
        )
    lanes: dict[int, np.ndarray] = {}
    for t, state in enumerate(dms):
        for ls in state.lane_states:
            lid = int(ls.lane)
            arr = lanes.get(lid)
            if arr is None:
                arr = np.full((N_STEPS,), -1, dtype=np.int8)
                lanes[lid] = arr
            arr[t] = int(ls.state)
    return lanes


def _cached_scenario_ids(split: str, shard: int, base: Path) -> list[str]:
    cache_file = cache_path(split, shard, base)
    if not cache_file.exists():
        raise FileNotFoundError(f"scenario cache not found for {split} shard {shard}: {cache_file}")
    return [scn.scenario_id for scn in iter_cache(cache_file)]


def _signal_cache_healthy(path: Path) -> bool:
    try:
        _read_signal_cache_file(path)
        return True
    except SignalDataError:
        return False


def build_signal_caches(
    split: str,
    shards: Sequence[int],
    root: str | Path | None = None,
    *,
    force: bool = False,
    progress: Callable[[SignalBuildResult], None] | None = None,
) -> list[SignalBuildResult]:
    """Build compact signal caches for one or more shards in a single zip pass.

    The imputation archive is not shard-aligned with v1.3.1, so all zip members
    are streamed and only records whose ``scenario_id`` is in the requested
    shards are retained. Records are never extracted to disk raw.
    """
    if split == "validation_interactive":
        return []
    base = Path(root) if root is not None else data_root()
    requested_shards = list(dict.fromkeys(int(s) for s in shards))
    results: dict[int, SignalBuildResult] = {}
    todo: list[int] = []
    for shard in requested_shards:
        path = signal_cache_path(split, shard, base)
        if path.exists() and not force and _signal_cache_healthy(path):
            cached = load_signal_cache_file(path, split)
            res = SignalBuildResult(
                split=split,
                shard=shard,
                status="skipped",
                scenes=len(cached),
                requested=len(cached),
                size_bytes=path.stat().st_size,
            )
            results[shard] = res
            if progress is not None:
                progress(res)
        else:
            todo.append(shard)
    if not todo:
        return [results[s] for s in requested_shards]

    zip_path = signal_zip_path(split, base)
    if not zip_path.exists():
        raise FileNotFoundError(f"signal archive not found: {zip_path}")

    started = time.perf_counter()
    target_ids: dict[int, list[str]] = {}
    wanted: dict[str, int] = {}
    for shard in todo:
        ids = _cached_scenario_ids(split, shard, base)
        target_ids[shard] = ids
        for sid in ids:
            wanted.setdefault(sid, shard)

    found: dict[int, dict[str, dict[int, np.ndarray]]] = {s: {} for s in todo}
    proto = scenario_pb2.Scenario()
    records_scanned = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = _iter_signal_zip_members(zf, split)
        for info in members:
            with zf.open(info) as stream:
                for payload in _iter_tfrecord_stream(stream, info.filename):
                    records_scanned += 1
                    sid = _scan_scenario_id(payload)
                    if sid is None:
                        continue
                    shard = wanted.get(sid)
                    if shard is None:
                        continue
                    _decode_signal_proto(payload, proto)
                    if str(proto.scenario_id) != sid:
                        raise SignalDataError(
                            f"scenario_id mismatch while scanning: {sid!r}"
                        )
                    found[shard][sid] = _extract_lanes(proto, sid)

    elapsed = time.perf_counter() - started
    for i, shard in enumerate(todo):
        records = [
            (sid, found[shard][sid])
            for sid in target_ids[shard]
            if sid in found[shard]
        ]
        path = signal_cache_path(split, shard, base)
        size = write_signal_cache(path, split, shard, records)
        res = SignalBuildResult(
            split=split,
            shard=shard,
            status="built",
            scenes=len(records),
            requested=len(target_ids[shard]),
            missing=len(target_ids[shard]) - len(records),
            size_bytes=size,
            seconds=elapsed if i == 0 else 0.0,
        )
        results[shard] = res
        if progress is not None:
            progress(res)
    return [results[s] for s in requested_shards]


def ensure_signal_caches(
    split: str,
    shards: Sequence[int],
    root: str | Path | None = None,
    *,
    progress: Callable[[SignalBuildResult], None] | None = None,
) -> list[SignalBuildResult]:
    """Build missing signal caches if the signal archive exists (no-op otherwise)."""
    if split == "validation_interactive":
        return []
    base = Path(root) if root is not None else data_root()
    if not signal_zip_path(split, base).exists():
        # If caches are already present we can still report them, otherwise skip.
        results: list[SignalBuildResult] = []
        for shard in shards:
            path = signal_cache_path(split, shard, base)
            if path.exists():
                cached = load_signal_cache_file(path, split)
                results.append(
                    SignalBuildResult(
                        split=split,
                        shard=int(shard),
                        status="skipped",
                        scenes=len(cached),
                        size_bytes=path.stat().st_size,
                    )
                )
        return results
    return build_signal_caches(split, shards, base, progress=progress)


def load_imputed_signals(
    split: str,
    shard: int,
    root: str | Path | None = None,
    *,
    build_if_missing: bool = False,
) -> ImputedSignals | None:
    """Load imputed signals for one shard; ``None`` if unavailable.

    ``validation_interactive`` is always treated as having no imputed signals
    (its clips are different 20 s windows of the validation data).
    """
    if split == "validation_interactive":
        return None
    base = Path(root) if root is not None else data_root()
    path = signal_cache_path(split, shard, base)
    if not path.exists():
        if not build_if_missing:
            return None
        if not signal_zip_path(split, base).exists():
            return None
        build_signal_caches(split, [shard], base)
        if not path.exists():
            return None
    return load_signal_cache_file(path, split)


# ---------------------------------------------------------------------------
# SignalView


def _lookup_imputed_scenario(imputed: object, scenario_id: str) -> ImputedScenario | None:
    if imputed is None:
        return None
    getter = getattr(imputed, "get_scenario", None)
    if callable(getter):
        return getter(scenario_id)
    if isinstance(imputed, dict):
        value = imputed.get(scenario_id)
    else:
        scenarios = getattr(imputed, "scenarios", None)
        value = scenarios.get(scenario_id) if isinstance(scenarios, dict) else None
    if value is None:
        return None
    if isinstance(value, ImputedScenario):
        return value
    if isinstance(value, dict):
        return ImputedScenario(scenario_id=scenario_id, lanes=dict(value))
    lanes = getattr(value, "lanes", None)
    if isinstance(lanes, dict):
        return ImputedScenario(scenario_id=scenario_id, lanes=lanes)
    return None


class SignalView:
    """Recorded signals with imputed fallback for one scenario.

    ``get(lane_id, t)`` returns ``(SignalState, source)`` where ``source`` is
    ``SignalSource.RECORDED`` (original WOMD value), ``SignalSource.IMPUTED``
    (imputation data used only because the original was UNKNOWN or absent), or
    ``None`` when no usable state exists. The recorded value always wins.
    """

    def __init__(
        self,
        scenario: Scenario,
        imputed: ImputedSignals | object | None = None,
        *,
        imputed_signals: ImputedSignals | object | None = None,
    ) -> None:
        if imputed is None:
            imputed = imputed_signals
        self.scenario = scenario
        self.split = scenario.split
        self.lane_ids = scenario.signals.lane_ids
        self._recorded_index: dict[int, int] = {
            int(lid): i for i, lid in enumerate(scenario.signals.lane_ids.tolist())
        }
        self._imputed = None if scenario.split == "validation_interactive" else imputed
        self._imputed_scenario: ImputedScenario | None = None
        if self._imputed is not None:
            self._imputed_scenario = _lookup_imputed_scenario(
                self._imputed, scenario.scenario_id
            )

    @property
    def imputed_scenario(self) -> ImputedScenario | None:
        return self._imputed_scenario

    def get(self, lane_id: int, t: int) -> tuple[SignalState, SignalSource | None]:
        t_int = int(t)
        if not (0 <= t_int < N_STEPS):
            raise ValueError(f"time step {t} out of range 0..{N_STEPS - 1}")
        lid = int(lane_id)
        row = self._recorded_index.get(lid)
        if row is not None:
            value = int(self.scenario.signals.state[row, t_int])
            if value > 0:  # -1 = no record, 0 = UNKNOWN
                return SignalState(value), SignalSource.RECORDED
        if self._imputed_scenario is not None:
            arr = self._imputed_scenario.lanes.get(lid)
            if arr is not None:
                value = int(arr[t_int])
                if value > 0:
                    return SignalState(value), SignalSource.IMPUTED
        return SignalState.UNKNOWN, None

    def state(self, lane_id: int, t: int) -> SignalState:
        return self.get(lane_id, t)[0]

    def source(self, lane_id: int, t: int) -> SignalSource | None:
        return self.get(lane_id, t)[1]

    # Convenient aliases for callers that treat the view as a lookup.
    def __call__(self, lane_id: int, t: int) -> tuple[SignalState, SignalSource | None]:
        return self.get(lane_id, t)

    def lookup(self, lane_id: int, t: int) -> tuple[SignalState, SignalSource | None]:
        return self.get(lane_id, t)

    def at(self, lane_id: int, t: int) -> tuple[SignalState, SignalSource | None]:
        return self.get(lane_id, t)

    def series(
        self, lane_id: int, t_start: int = 0, t_end: int = N_STEPS - 1
    ) -> tuple[np.ndarray, list[SignalSource | None]]:
        """States (int8 array) and sources for a lane over an inclusive range."""
        if not (0 <= t_start <= t_end < N_STEPS):
            raise ValueError(f"invalid time range {t_start}..{t_end}")
        states = np.empty((t_end - t_start + 1,), dtype=np.int8)
        sources: list[SignalSource | None] = []
        for j, t in enumerate(range(t_start, t_end + 1)):
            state, source = self.get(lane_id, t)
            states[j] = int(state)
            sources.append(source)
        return states, sources

    def has_recorded_lane(self, lane_id: int) -> bool:
        return int(lane_id) in self._recorded_index

    def has_imputed_lane(self, lane_id: int) -> bool:
        return (
            self._imputed_scenario is not None
            and int(lane_id) in self._imputed_scenario.lanes
        )

    def has_lane(self, lane_id: int) -> bool:
        return self.has_recorded_lane(lane_id) or self.has_imputed_lane(lane_id)

    @property
    def recorded_lanes(self) -> set[int]:
        return set(self._recorded_index)

    @property
    def imputed_lanes(self) -> set[int]:
        if self._imputed_scenario is None:
            return set()
        return set(self._imputed_scenario.lanes)

    def has_other_lane_records(self, lane_id: int, t: int | None = None) -> bool:
        """True if another lane at the intersection has a signal record/state."""
        lid = int(lane_id)
        # Any recorded lane other than lane_id with at least one non-missing step.
        for other, row in self._recorded_index.items():
            if other == lid:
                continue
            if t is not None:
                if int(self.scenario.signals.state[row, int(t)]) > 0:
                    return True
            elif np.any(self.scenario.signals.state[row] > 0):
                return True
        if self._imputed_scenario is not None:
            for other, arr in self._imputed_scenario.lanes.items():
                if other == lid:
                    continue
                if t is not None:
                    if int(arr[int(t)]) > 0:
                        return True
                elif np.any(arr > 0):
                    return True
        return False


# ---------------------------------------------------------------------------
# Signal control classification (docs/event_spec.md section 3.6)


@dataclass(frozen=True)
class SignalClassification:
    control: SignalControl
    source: SignalSource
    state: SignalState | None = None


_YELLOW_STATES = frozenset({int(SignalState.CAUTION), int(SignalState.ARROW_CAUTION)})
_ROW_STATES = frozenset({int(SignalState.GO), int(SignalState.CAUTION)})
_STOP_STATES = frozenset({int(SignalState.STOP), int(SignalState.ARROW_STOP)})
_ARROW_GO = int(SignalState.ARROW_GO)
_GO = int(SignalState.GO)
_FLASHING = frozenset({int(SignalState.FLASHING_STOP), int(SignalState.FLASHING_CAUTION)})


def _normalize_sources(
    sources: Sequence[str | SignalSource | None] | None, n: int
) -> list[SignalSource | None]:
    if sources is None:
        return [None] * n
    out: list[SignalSource | None] = []
    vals = list(sources)
    if len(vals) != n:
        raise ValueError(f"sources length {len(vals)} does not match states length {n}")
    for s in vals:
        if s is None:
            out.append(None)
        elif isinstance(s, SignalSource):
            out.append(s)
        else:
            out.append(SignalSource(str(s)))
    return out


def _resolve_effective_states(
    raw_states: Sequence[int], raw_sources: list[SignalSource | None]
) -> list[tuple[int, SignalSource | None, bool]]:
    """Resolve yellow states to their preceding (or next) non-yellow state.

    Returns per-step ``(effective_state, source, yellow_unresolved)``.
    A yellow step (CAUTION / ARROW_CAUTION) inherits the closest previous
    known non-yellow state; if none precedes it, the closest following known
    non-yellow state is used; if neither exists the yellow is unresolved.
    """
    n = len(raw_states)
    non_yellow_known: list[bool] = []
    for s in raw_states:
        v = int(s)
        known_non_yellow = v > 0 and v not in _YELLOW_STATES
        non_yellow_known.append(known_non_yellow)
    result: list[tuple[int, SignalSource | None, bool]] = []
    for i in range(n):
        v = int(raw_states[i])
        if v <= 0:
            result.append((int(SignalState.UNKNOWN), None, False))
            continue
        if v not in _YELLOW_STATES:
            result.append((v, raw_sources[i], False))
            continue
        anchor: int | None = None
        for j in range(i - 1, -1, -1):
            if non_yellow_known[j]:
                anchor = j
                break
        if anchor is None:
            for j in range(i + 1, n):
                if non_yellow_known[j]:
                    anchor = j
                    break
        if anchor is None:
            result.append((int(SignalState.UNKNOWN), raw_sources[i], True))
        else:
            result.append(
                (int(raw_states[anchor]), raw_sources[anchor], False)
            )
    return result


def classify_signal_control(
    states: Sequence[int] | np.ndarray | None,
    t_start: int = 0,
    t_end: int | None = None,
    *,
    sources: Sequence[str | SignalSource | None] | None = None,
    t_decision: int | None = None,
    is_left_turn: bool = False,
    waited_before_stop_line: bool = False,
    waited_beyond_stop_line: bool = False,
    accepted_oncoming_gap: bool = False,
    other_lane_has_signal: bool = False,
    opposing_through_go: bool | None = None,
    opposing_recorded: bool = False,
) -> SignalClassification:
    """Classify signal control and evidence source per event_spec 3.6.

    Parameters
    ----------
    states:
        Subject lane signal series indexed by step (0..90). ``-1``/``0`` mean
        no record / UNKNOWN. May be ``None`` when no series exists.
    t_start, t_end:
        Inclusive range of steps relevant to the decision. Defaults to the
        full series (or 0..90 when ``states`` is ``None``).
    sources:
        Optional per-step provenance (``recorded`` / ``imputed`` / ``None``),
        parallel to ``states``. When omitted, known states are attributed to
        ``recorded``.
    t_decision:
        Optional step at which the choice became visible. If given, the
        effective signal state at exactly that step is decisive; if it is
        unknown, inference rules are used. If omitted, the latest known
        effective state within ``[t_start, t_end]`` is decisive.
    is_left_turn:
        Whether the subject is turning left (or waiting in a left-turn lane).
    waited_before_stop_line:
        Subject waited/stopped before the stop line.
    waited_beyond_stop_line:
        Subject crossed the stop line and waited (e.g. inside the intersection).
    accepted_oncoming_gap:
        Subject turned left through a gap in oncoming straight traffic.
    other_lane_has_signal:
        Another lane at the intersection has a signal record or state.
    opposing_through_go:
        Whether the opposing through movement is green at the decision step
        (``None`` when unknown). Only used for left turns with an *imputed*
        green: the imputed data agrees with recorded colors (~89 %) but does not
        reproduce arrow versus round signals, so an imputed green alone cannot
        separate protected from permissive turns.
    opposing_recorded:
        ``opposing_through_go`` comes from recorded, not imputed, data. A
        recorded red for opposing through traffic makes a left turn protected
        even on a round green (split phasing), because nobody has to be
        yielded to.

    Yellow states inherit the closest previous known non-yellow state, or the
    next one when yellow starts the series. When a range contains a change
    (e.g. GO -> CAUTION -> STOP, or ARROW_GO -> GO), the decisive step is
    ``t_decision`` if provided, otherwise the latest known state in the range.
    """
    if states is None:
        n = 0
        raw_states: list[int] = []
        raw_sources: list[SignalSource | None] = []
    else:
        raw_states = [int(v) for v in np.asarray(states).reshape(-1).tolist()]
        n = len(raw_states)
        raw_sources = _normalize_sources(sources, n)
    if states is None:
        if t_end is None:
            t_end = N_STEPS - 1
        if t_start < 0 or t_end < t_start:
            raise ValueError(f"invalid time range {t_start}..{t_end}")
    else:
        if t_end is None:
            t_end = n - 1
        if not (0 <= t_start <= t_end < n):
            raise ValueError(f"invalid time range {t_start}..{t_end} for series of {n}")
    if t_decision is not None:
        if states is not None:
            if not (0 <= t_decision < n):
                raise ValueError(f"t_decision {t_decision} out of range for series of {n}")
        elif t_decision < 0:
            raise ValueError(f"invalid t_decision {t_decision}")

    no_oncoming = is_left_turn and opposing_through_go is False and opposing_recorded
    decisive: tuple[int, SignalSource | None, bool] | None = None
    if raw_states:
        effective = _resolve_effective_states(raw_states, raw_sources)
        if t_decision is not None:
            cand = effective[int(t_decision)]
            if cand[0] > 0 or cand[2]:
                decisive = cand
        else:
            for i in range(int(t_end), int(t_start) - 1, -1):
                cand = effective[i]
                if cand[0] > 0 or cand[2]:
                    decisive = cand
                    break

    if decisive is not None:
        state_value, src, yellow_unresolved = decisive
        if src in (SignalSource.RECORDED, SignalSource.IMPUTED):
            source = src
        elif src is None:
            source = SignalSource.RECORDED
        else:  # pragma: no cover - StrEnum exhaustive
            source = SignalSource.RECORDED
        if yellow_unresolved:
            return SignalClassification(
                SignalControl.AMBIGUOUS, source, SignalState.UNKNOWN
            )
        state_enum = SignalState(state_value)
        if (
            is_left_turn
            and source is SignalSource.IMPUTED
            and state_value in (_ARROW_GO, _GO)
        ):
            if no_oncoming:
                control = SignalControl.PROTECTED
            elif opposing_through_go is True or accepted_oncoming_gap or waited_beyond_stop_line:
                control = SignalControl.PERMISSIVE
            elif opposing_through_go is False:
                control = SignalControl.PROTECTED
            else:
                control = SignalControl.AMBIGUOUS
            return SignalClassification(control, source, state_enum)
        if state_value == _GO and no_oncoming:
            return SignalClassification(SignalControl.PROTECTED, source, state_enum)
        if state_value == _ARROW_GO:
            return SignalClassification(SignalControl.PROTECTED, source, state_enum)
        if state_value == _GO:
            return SignalClassification(SignalControl.PERMISSIVE, source, state_enum)
        if state_value in _STOP_STATES:
            return SignalClassification(SignalControl.RED, source, state_enum)
        if state_value in _FLASHING:
            return SignalClassification(SignalControl.AMBIGUOUS, source, state_enum)
        # UNKNOWN was filtered above; defensive fallback.
        return SignalClassification(SignalControl.AMBIGUOUS, source, state_enum)

    # No usable recorded/imputed state: infer from trajectory / signal presence.
    if no_oncoming and not waited_before_stop_line:
        return SignalClassification(SignalControl.PROTECTED, SignalSource.INFERRED, None)
    control = _infer_control(
        is_left_turn=is_left_turn,
        waited_before_stop_line=waited_before_stop_line,
        waited_beyond_stop_line=waited_beyond_stop_line,
        accepted_oncoming_gap=accepted_oncoming_gap,
        other_lane_has_signal=other_lane_has_signal,
    )
    return SignalClassification(control, SignalSource.INFERRED, None)


def _infer_control(
    *,
    is_left_turn: bool,
    waited_before_stop_line: bool,
    waited_beyond_stop_line: bool,
    accepted_oncoming_gap: bool,
    other_lane_has_signal: bool,
) -> SignalControl:
    if is_left_turn:
        # A left-turn-only red arrow may be recorded as missing; waiting before
        # the stop line without a signal is therefore ambiguous (spec 3.6).
        if waited_before_stop_line:
            return SignalControl.AMBIGUOUS
        if accepted_oncoming_gap or waited_beyond_stop_line:
            return SignalControl.PERMISSIVE
        return (
            SignalControl.AMBIGUOUS
            if other_lane_has_signal
            else SignalControl.UNCONTROLLED
        )
    if waited_beyond_stop_line:
        return SignalControl.PERMISSIVE
    if other_lane_has_signal:
        return SignalControl.AMBIGUOUS
    return SignalControl.UNCONTROLLED


def classify_signal_control_from_view(
    view: SignalView,
    lane_id: int,
    t_start: int = 0,
    t_end: int = N_STEPS - 1,
    *,
    other_lane_has_signal: bool | None = None,
    **kwargs,
) -> SignalClassification:
    """Convenience wrapper that reads states and provenance from ``SignalView``."""
    states, sources = view.series(lane_id, 0, N_STEPS - 1)
    if other_lane_has_signal is None:
        # Use the centre/end step of the decision range for other-lane records.
        t_probe = kwargs.get("t_decision")
        if t_probe is None:
            t_probe = t_end
        other_lane_has_signal = view.has_other_lane_records(lane_id, int(t_probe))
    return classify_signal_control(
        states,
        t_start,
        t_end,
        sources=sources,
        other_lane_has_signal=other_lane_has_signal,
        **kwargs,
    )
