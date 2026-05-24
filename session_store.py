"""
session_store.py — L0 in-process hazard result cache (SessionStore).

Cache hierarchy:
  tool call
    └─ kernel.compute_hazard_curve()
         ├─ L0  SessionStore.get()   ← this module  (<1 µs)
         ├─ L1  HazardCache.get()    ← msgpack disk  (1–300 ms)
         └─ L2  PSHA Engine          ← OpenQuake     (5 s – 20 min)

Key design:
  Key = (lat_r4, lon_r4, vs30_r1, imts_frozenset, knobs_frozenset).
  ``knobs`` carries every scientific parameter that affects the result
  (e.g. n_asm, n_fsm, gmpe_mode); it is hashed into the key so that two
  calls with different knob values never share a cache entry.

  HazardResult stored by reference — no copy, no serialisation.
  LRU eviction at max_entries (default 64).
  TTL (default 1800 s = 30 min).
  threading.Lock protects all mutations.

Public API:
  SessionStore(ttl_seconds, max_entries)
    .get(lat, lon, vs30, imts, knobs=None)         -> result | None
    .put(lat, lon, vs30, imts, result, knobs=None)
    .invalidate(...)  -> bool
    .clear()          -> int (entries removed)
    .stats()          -> dict
  session_store  — module-level singleton (TTL=1800 s = 30 min, max=64)
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


def _make_key(lat, lon, vs30, imts, knobs: Optional[dict]):
    knob_items = tuple(sorted((k, v) for k, v in (knobs or {}).items()))
    return (
        round(lat,  4),
        round(lon,  4),
        round(vs30, 1),
        frozenset(str(i) for i in imts),
        knob_items,
    )


@dataclass
class _Entry:
    result:     object
    expires_at: float
    hits:       int = 0


class SessionStore:
    def __init__(self, ttl_seconds: float = 3600.0, max_entries: int = 64):
        self._ttl   = ttl_seconds
        self._max   = max_entries
        self._store: OrderedDict = OrderedDict()
        self._lock  = threading.Lock()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "puts": 0}
        logger.info("SessionStore initialised: TTL=%.0fs, max=%d", ttl_seconds, max_entries)

    def get(self, lat, lon, vs30, imts, knobs: Optional[dict] = None):
        key = _make_key(lat, lon, vs30, imts, knobs)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            if now > entry.expires_at:
                del self._store[key]
                self._stats["misses"] += 1
                return None
            self._store.move_to_end(key)
            entry.hits += 1
            self._stats["hits"] += 1
            logger.debug("L0 hit: (%.3f,%.3f) vs30=%.1f", lat, lon, vs30)
            return entry.result

    def put(self, lat, lon, vs30, imts, result, knobs: Optional[dict] = None):
        key = _make_key(lat, lon, vs30, imts, knobs)
        now = time.monotonic()
        with self._lock:
            if key not in self._store and len(self._store) >= self._max:
                self._store.popitem(last=False)
                self._stats["evictions"] += 1
            self._store[key] = _Entry(result=result, expires_at=now + self._ttl)
            self._store.move_to_end(key)
            self._stats["puts"] += 1

    def invalidate(self, lat, lon, vs30, imts, knobs: Optional[dict] = None):
        key = _make_key(lat, lon, vs30, imts, knobs)
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self):
        with self._lock:
            n = len(self._store)
            self._store.clear()
            logger.info("SessionStore: cleared %d entries", n)
            return n

    def stats(self):
        with self._lock:
            total    = self._stats["hits"] + self._stats["misses"]
            hit_rate = (self._stats["hits"] / total * 100) if total > 0 else 0.0
            return {
                "hits"           : self._stats["hits"],
                "misses"         : self._stats["misses"],
                "puts"           : self._stats["puts"],
                "evictions"      : self._stats["evictions"],
                "hit_rate_pct"   : round(hit_rate, 1),
                "current_entries": len(self._store),
                "max_entries"    : self._max,
                "ttl_seconds"    : self._ttl,
                "available"      : True,
            }

    def __len__(self):
        with self._lock:
            return len(self._store)

    def __repr__(self):
        s = self.stats()
        return (f"SessionStore(entries={s['current_entries']}/{s['max_entries']}, "
                f"hit_rate={s['hit_rate_pct']:.1f}%, ttl={s['ttl_seconds']:.0f}s)")


session_store = SessionStore(ttl_seconds=3600.0, max_entries=64)
