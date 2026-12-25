"""Build per-shard WOMD cache files.

Usage:
    uv run python -m womdmine.io.build_cache --split training --shards 100,104
    uv run python -m womdmine.io.build_cache --split training --shards 0-4
    uv run python -m womdmine.io.build_cache --split training --list-shards

Local raw files under ``$WOMDMINE_DATA/raw/<split>/`` take precedence over the
read-only root under ``$WOMDMINE_RAW/<split>/``. At most ``--nas-workers``
(default 2) shards are read from disk concurrently; protobuf decoding and cache
encoding run in a process pool (``--decode-workers``). Existing healthy caches
are skipped. Building stops with an error if free space would fall below the
configured minimum (default 15 GB).
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import shutil
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from womdmine.io.cache import (
    CONFIG,
    CacheConfig,
    cache_path,
    encode_scene,
    validate_cache,
    write_cache_payloads,
)
from womdmine.io.womd import decode_scenario, iter_tfrecord_bytes
from womdmine.paths import data_root, raw_root

DEFAULT_MIN_FREE_BYTES = 15 * 1024**3
DEFAULT_NAS_WORKERS = 2
# Conservative cache-size estimate relative to raw TFRecord size for pre-checks.
_CACHE_SIZE_ESTIMATE_RATIO = 0.25


class InsufficientSpaceError(RuntimeError):
    """Raised before writing when free space would drop below the limit."""


@dataclass
class BuildResult:
    split: str
    shard: int
    status: str  # "built" or "skipped"
    scenes: int = 0
    size_bytes: int = 0
    seconds: float = 0.0


def _raw_filename_pattern(split: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(split)}\.tfrecord-(\d+)-of-(\d+)$")


def _scan_raw_dir(directory: Path, split: str) -> dict[int, Path]:
    pattern = _raw_filename_pattern(split)
    found: dict[int, Path] = {}
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return found
    for entry in entries:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        match = pattern.match(entry.name)
        if match:
            found[int(match.group(1))] = Path(entry.path)
    return found


def raw_file_map(split: str, root: str | Path | None = None) -> dict[int, Path]:
    """Map available shard number -> raw TFRecord path, local overriding NAS."""
    base = Path(root) if root is not None else data_root()
    files = _scan_raw_dir(base / "raw" / split, split)
    external = raw_root()
    if external is not None:
        external_files = _scan_raw_dir(external / split, split)
        for shard, path in external_files.items():
            files.setdefault(shard, path)
    return files


def available_shards(split: str, root: str | Path | None = None) -> list[int]:
    """Sorted list of shard numbers for which a raw file exists locally or on NAS."""
    return sorted(raw_file_map(split, root))


def parse_shard_spec(spec: str | None, available: list[int] | None = None) -> list[int]:
    """Parse comma-separated shard numbers and inclusive ranges ``a-b``.

    ``None``/empty/``all`` means all available shards (if ``available`` given).
    Duplicates are removed while preserving order.
    """
    if spec is None or spec.strip() == "" or spec.strip().lower() == "all":
        return list(available) if available is not None else []
    result: list[int] = []
    seen: set[int] = set()
    for token in spec.split(","):
        tok = token.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(f"invalid shard range {tok!r}")
            start = int(parts[0])
            end = int(parts[1])
            if start < 0 or end < start:
                raise ValueError(f"invalid shard range {tok!r}")
            values = range(start, end + 1)
        else:
            value = int(tok)
            if value < 0:
                raise ValueError(f"negative shard number {tok!r}")
            values = (value,)
        for value in values:
            if value not in seen:
                seen.add(value)
                result.append(value)
    return result


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            break
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_free_space(path: Path, min_free_bytes: int, extra_bytes: int = 0) -> None:
    free = _free_bytes(path)
    if free - extra_bytes < min_free_bytes:
        raise InsufficientSpaceError(
            f"free space {free / 2**30:.2f} GiB minus estimated write "
            f"{extra_bytes / 2**30:.2f} GiB is below required "
            f"{min_free_bytes / 2**30:.2f} GiB at {path}"
        )


def _decode_encode_task(
    payload: bytes, split: str, shard: int, index: int, config: CacheConfig
) -> bytes:
    scn = decode_scenario(payload, split, shard, index)
    return encode_scene(scn, config)


def _encoded_payloads(
    raw_path: Path,
    split: str,
    shard: int,
    executor: ProcessPoolExecutor | None,
    decode_workers: int,
    config: CacheConfig,
    window: int = 16,
) -> Iterator[bytes]:
    if executor is None or decode_workers <= 1:
        for index, payload in enumerate(iter_tfrecord_bytes(raw_path)):
            scn = decode_scenario(payload, split, shard, index)
            yield encode_scene(scn, config)
        return
    pending: deque[Future[bytes]] = deque()
    for index, payload in enumerate(iter_tfrecord_bytes(raw_path)):
        pending.append(executor.submit(_decode_encode_task, payload, split, shard, index, config))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def build_shard(
    split: str,
    shard: int,
    raw_path: str | Path,
    target: str | Path,
    *,
    executor: ProcessPoolExecutor | None = None,
    decode_workers: int = 1,
    force: bool = False,
    config: CacheConfig = CONFIG,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    space_probe: str | Path | None = None,
) -> BuildResult:
    """Build one shard cache atomically (or return skipped if already healthy)."""
    target_path = Path(target)
    probe = Path(space_probe) if space_probe is not None else target_path.parent
    raw = Path(raw_path)
    started = time.perf_counter()
    if target_path.exists() and not force and validate_cache(target_path, config):
        return BuildResult(
            split=split,
            shard=shard,
            status="skipped",
            size_bytes=target_path.stat().st_size,
            seconds=time.perf_counter() - started,
        )

    raw_size = raw.stat().st_size
    check_free_space(probe, min_free_bytes, int(raw_size * _CACHE_SIZE_ESTIMATE_RATIO))

    def before_commit() -> None:
        check_free_space(probe, min_free_bytes, 0)

    payloads = _encoded_payloads(raw, split, shard, executor, decode_workers, config)
    count = write_cache_payloads(payloads, target_path, config, before_commit=before_commit)
    elapsed = time.perf_counter() - started
    return BuildResult(
        split=split,
        shard=shard,
        status="built",
        scenes=count,
        size_bytes=target_path.stat().st_size,
        seconds=elapsed,
    )


def build_shards(
    split: str,
    shards: list[int],
    *,
    nas_workers: int = DEFAULT_NAS_WORKERS,
    decode_workers: int | None = None,
    force: bool = False,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    root: str | Path | None = None,
    config: CacheConfig = CONFIG,
    progress: Callable[[BuildResult], None] | None = None,
) -> list[BuildResult]:
    """Build caches for the requested shards with bounded NAS concurrency."""
    if nas_workers < 1:
        raise ValueError("nas_workers must be >= 1")
    if decode_workers is None:
        decode_workers = min(8, max(2, os.cpu_count() or 4))
    if decode_workers < 1:
        raise ValueError("decode_workers must be >= 1")

    base = Path(root) if root is not None else data_root()
    base.mkdir(parents=True, exist_ok=True)
    check_free_space(base, min_free_bytes, 0)

    raw_map = raw_file_map(split, base)
    missing = [s for s in shards if s not in raw_map]
    if missing:
        raise FileNotFoundError(
            f"raw shards not found for split {split!r}: {missing}; "
            f"available: {sorted(raw_map)}"
        )

    results_by_shard: dict[int, BuildResult] = {}
    to_build: list[int] = []
    for shard in shards:
        target = cache_path(split, shard, base)
        if not force and target.exists() and validate_cache(target, config):
            res = BuildResult(
                split=split,
                shard=shard,
                status="skipped",
                size_bytes=target.stat().st_size,
            )
            results_by_shard[shard] = res
            if progress is not None:
                progress(res)
        else:
            to_build.append(shard)

    if not to_build:
        return [results_by_shard[s] for s in shards]

    pool: ProcessPoolExecutor | None = None
    if decode_workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=decode_workers, mp_context=multiprocessing.get_context("spawn")
        )
    try:
        workers = min(nas_workers, len(to_build))
        with ThreadPoolExecutor(max_workers=workers) as thread_pool:
            futures: dict[Future[BuildResult], int] = {}
            for shard in to_build:
                fut = thread_pool.submit(
                    build_shard,
                    split,
                    shard,
                    raw_map[shard],
                    cache_path(split, shard, base),
                    executor=pool,
                    decode_workers=decode_workers,
                    force=force,
                    config=config,
                    min_free_bytes=min_free_bytes,
                    space_probe=base,
                )
                futures[fut] = shard
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                except BaseException:
                    for other in futures:
                        other.cancel()
                    raise
                results_by_shard[res.shard] = res
                if progress is not None:
                    progress(res)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    return [results_by_shard[s] for s in shards]


def _format_result(res: BuildResult) -> str:
    if res.status == "skipped":
        return (
            f"skipped split={res.split} shard={res.shard:05d} "
            f"size={res.size_bytes / 1024:.1f} KiB"
        )
    avg = res.size_bytes / res.scenes if res.scenes else 0.0
    return (
        f"built split={res.split} shard={res.shard:05d} scenes={res.scenes} "
        f"size={res.size_bytes / 1024:.1f} KiB avg={avg / 1024:.1f} KiB/scene "
        f"time={res.seconds:.1f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build WOMD per-shard cache files")
    parser.add_argument(
        "--split",
        required=True,
        choices=["training", "validation", "validation_interactive"],
    )
    parser.add_argument(
        "--shards",
        nargs="+",
        default=None,
        help="shard numbers/ranges, e.g. 100,104 or 0-4 or all (default: all available)",
    )
    parser.add_argument(
        "--list-shards",
        action="store_true",
        help="print available shard numbers (comma-separated) and exit",
    )
    parser.add_argument(
        "--nas-workers",
        type=int,
        default=DEFAULT_NAS_WORKERS,
        help="max concurrent raw-file readers (default 2)",
    )
    parser.add_argument(
        "--decode-workers",
        type=int,
        default=None,
        help="parallel decode/encode worker processes (default: min(8, cpu))",
    )
    parser.add_argument("--force", action="store_true", help="rebuild even if cache is healthy")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=15.0,
        help="stop if free space would fall below this many GiB (default 15)",
    )
    args = parser.parse_args(argv)

    if args.list_shards:
        print(",".join(str(s) for s in available_shards(args.split)))
        return 0

    shard_text = ",".join(args.shards) if args.shards else None
    try:
        if shard_text is None or shard_text.strip().lower() == "all":
            shards = available_shards(args.split)
        else:
            shards = parse_shard_spec(shard_text)
        if not shards:
            print(f"no shards selected for split {args.split}", file=sys.stderr)
            return 1
        min_free = int(args.min_free_gb * 2**30)
        results = build_shards(
            args.split,
            shards,
            nas_workers=args.nas_workers,
            decode_workers=args.decode_workers,
            force=args.force,
            min_free_bytes=min_free,
            progress=lambda res: print(_format_result(res), flush=True),
        )
    except (ValueError, FileNotFoundError, InsufficientSpaceError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    total_time = sum(r.seconds for r in results)
    built = sum(1 for r in results if r.status == "built")
    print(f"done: built={built} skipped={len(results) - built} sum_time={total_time:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
