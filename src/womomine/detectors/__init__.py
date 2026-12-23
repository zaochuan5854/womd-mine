"""Detector registry.

A detector is any object (usually a module ``womomine.detectors.<id>``) that
provides ``detect(ctx: ScenarioContext) -> list[Event]`` and optionally
``near_misses(ctx: ScenarioContext) -> list[NearMiss]``. Detector modules may
also register themselves with ``@register_detector("name")``; otherwise they
are imported lazily by name.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from womomine.events import Event, NearMiss


@dataclass(frozen=True)
class DetectorSpec:
    name: str
    detector: Any
    module: str

    @property
    def detect(self) -> Callable[[Any], list[Event]]:
        return self.detector.detect

    @property
    def near_misses(self) -> Callable[[Any], list[NearMiss]] | None:
        fn = getattr(self.detector, "near_misses", None)
        return fn if callable(fn) else None


_REGISTRY: dict[str, DetectorSpec] = {}


def _validate_detector(name: str, detector: Any) -> None:
    if not name or not isinstance(name, str):
        raise ValueError("detector name must be a non-empty string")
    detect = getattr(detector, "detect", None)
    if not callable(detect):
        raise TypeError(f"detector {name!r} has no callable detect(ctx)")
    nm = getattr(detector, "near_misses", None)
    if nm is not None and not callable(nm):
        raise TypeError(f"detector {name!r} has non-callable near_misses")


def register_detector(
    name: str,
    detector: Any = None,
    *,
    module: str | None = None,
    overwrite: bool = False,
):
    """Register a detector object, or return a decorator registering one.

    ``@register_detector("a1")`` registers the decorated module/object under
    that name. Passing ``detector`` directly also works.
    """

    def _do_register(obj: Any) -> Any:
        if name in _REGISTRY and not overwrite:
            raise ValueError(f"detector {name!r} is already registered")
        _validate_detector(name, obj)
        _REGISTRY[name] = DetectorSpec(
            name=name,
            detector=obj,
            module=module or getattr(obj, "__name__", name),
        )
        return obj

    if detector is None:
        return _do_register
    return _do_register(detector)


def unregister_detector(name: str) -> None:
    _REGISTRY.pop(name, None)


def clear_registry() -> None:
    _REGISTRY.clear()


def _import_detector_module(name: str) -> Any:
    module_name = name if "." in name else f"womomine.detectors.{name}"
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"cannot import detector {name!r} (tried module {module_name!r}): {exc}"
        ) from exc


def get_detector(name: str) -> DetectorSpec:
    """Return a registered or lazily imported detector spec."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    module = _import_detector_module(name)
    if not callable(getattr(module, "detect", None)):
        raise TypeError(f"detector module {module.__name__!r} has no callable detect(ctx)")
    if name not in _REGISTRY:
        _validate_detector(name, module)
        _REGISTRY[name] = DetectorSpec(
            name=name, detector=module, module=module.__name__
        )
    return _REGISTRY[name]


def load_detectors(names: Iterable[str]) -> list[DetectorSpec]:
    result: list[DetectorSpec] = []
    seen: set[str] = set()
    for raw in names:
        name = str(raw).strip()
        if not name:
            continue
        if name in seen:
            continue
        seen.add(name)
        result.append(get_detector(name))
    if not result:
        raise ValueError("no detectors selected")
    return result


def available_detectors() -> list[str]:
    names = set(_REGISTRY)
    package_dir = Path(__file__).resolve().parent
    for path in package_dir.glob("*.py"):
        stem = path.stem
        if stem == "__init__" or stem.startswith("_"):
            continue
        names.add(stem)
    return sorted(names)


def run_detect(spec: DetectorSpec, ctx: Any) -> list[Event]:
    events = spec.detect(ctx)
    if events is None:
        return []
    return list(events)


def run_near_misses(spec: DetectorSpec, ctx: Any) -> list[NearMiss]:
    fn = spec.near_misses
    if fn is None:
        return []
    result = fn(ctx)
    if result is None:
        return []
    return list(result)


__all__ = [
    "DetectorSpec",
    "available_detectors",
    "clear_registry",
    "get_detector",
    "load_detectors",
    "register_detector",
    "run_detect",
    "run_near_misses",
    "unregister_detector",
]
