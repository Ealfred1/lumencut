"""Strict single-slot memory governor for 8 GB unified-memory laptops."""

from __future__ import annotations

import asyncio
import gc
import resource
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


def current_rss_mb() -> float:
    """Return current resident set size in megabytes."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


@dataclass
class MemoryGovernor:
    """Ensures at most ONE heavy neural model is resident in RAM/VRAM at any time."""

    max_rss_budget_mb: float = 2400.0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    active_stage: str | None = None
    last_eviction_ts: float = 0.0
    eviction_count: int = 0
    _loaded_objects: list[Any] = field(default_factory=list)

    @asynccontextmanager
    async def acquire_stage(self, stage_name: str) -> AsyncIterator[MemoryGovernor]:
        async with self._lock:
            self.active_stage = stage_name
            try:
                yield self
            finally:
                self.evict_now()
                self.active_stage = None

    def register_transient(self, obj: Any) -> Any:
        self._loaded_objects.append(obj)
        return obj

    def evict_now(self) -> float:
        """Drop references, run GC, and flush Apple Metal / CUDA caches if loaded."""
        self._loaded_objects.clear()
        gc.collect()
        try:
            import torch  # type: ignore

            if hasattr(torch, "mps") and torch.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.eviction_count += 1
        self.last_eviction_ts = time.time()
        return current_rss_mb()

    def status(self) -> dict[str, Any]:
        return {
            "active_stage": self.active_stage,
            "rss_mb": round(current_rss_mb(), 1),
            "budget_mb": self.max_rss_budget_mb,
            "eviction_count": self.eviction_count,
        }


governor = MemoryGovernor()
