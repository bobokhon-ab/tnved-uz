"""System registry.

Usage in a system module (research/systems/b1_bm25.py):

    from research.systems import register

    @register("b1_bm25")
    class BM25System:
        ...

get_system(name, **config) imports every module in this folder once (pkgutil), then builds
the system. A module that fails to import logs a warning and is skipped, so one broken
module does not stop the others.
"""
from __future__ import annotations

import importlib
import logging
import pkgutil
import threading

log = logging.getLogger(__name__)

REGISTRY: dict[str, type] = {}
FAILED: dict[str, str] = {}      # module name -> error text
_discovered = False
_lock = threading.RLock()


def register(name: str):
    """Class decorator: adds the class to REGISTRY under name and sets cls.name."""
    def deco(cls):
        old = REGISTRY.get(name)
        same = old is not None and (old.__module__, old.__qualname__) == (cls.__module__, cls.__qualname__)
        if old is not None and old is not cls and not same:   # same = module re-imported
            raise ValueError(f"system name {name!r} is already used by {old.__module__}.{old.__qualname__}")
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


def discover(force: bool = False) -> dict[str, type]:
    """Import every module in research/systems/ (once). Returns REGISTRY."""
    global _discovered
    with _lock:
        if _discovered and not force:
            return REGISTRY
        for m in pkgutil.iter_modules(__path__):
            if m.name.startswith("_"):
                continue
            full = f"{__name__}.{m.name}"
            try:
                importlib.import_module(full)
                FAILED.pop(full, None)
            except Exception as e:   # noqa: BLE001 - other modules may be half-written
                FAILED[full] = f"{type(e).__name__}: {e}"
                log.warning("skipped system module %s: %s", full, FAILED[full])
        _discovered = True
        return REGISTRY


def available() -> list[str]:
    return sorted(discover())


def get_system(name: str, **config):
    if name not in REGISTRY:
        discover()
    if name not in REGISTRY:
        msg = f"unknown system {name!r}. Known: {', '.join(sorted(REGISTRY)) or '(none)'}"
        if FAILED:
            msg += f". Modules that failed to import: {FAILED}"
        raise KeyError(msg)
    return REGISTRY[name](**config)
