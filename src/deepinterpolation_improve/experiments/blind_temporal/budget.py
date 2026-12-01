from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


class BudgetExhausted(RuntimeError):
    pass


class GPUBudget:
    """Conservative GPU reservation wall time, including I/O, failures and warmup.

    An interrupted process is never silently reset. Manual recovery must charge
    elapsed wall time after verifying that the old process has stopped.
    Stage limits and the total limit are both enforced at safe batch boundaries.
    """

    def __init__(self, path: Path, limits: dict[str, float], total_hours: float = 24):
        self.path = Path(path)
        self.limits = {k: v * 3600 for k, v in limits.items()}
        self.total = total_hours * 3600
        self.active = None
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "schema_version": 1, "accounting": "GPU reservation wall seconds, including CPU/I-O within reservation",
            "total_limit_seconds": self.total, "stage_limits_seconds": self.limits, "sessions": [],
        }
        if self.data["total_limit_seconds"] != self.total or self.data["stage_limits_seconds"] != self.limits:
            raise ValueError("Existing budget limits cannot be changed or reset.")
        if any(s["status"] == "running" for s in self.data["sessions"]):
            raise RuntimeError("Unclosed GPU reservation: verify the old process stopped and recover conservatively.")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        temp.replace(self.path)

    def spent(self, stage=None):
        return sum(s.get("charged_seconds", 0.) for s in self.data["sessions"]
                   if stage is None or s["stage"] == stage)

    def remaining(self):
        elapsed = time.monotonic() - self.started if self.active is not None else 0.
        stage = self.active["stage"] if self.active is not None else None
        remaining = self.total - self.spent() - elapsed
        if stage is not None:
            remaining = min(remaining, self.limits[stage] - self.spent(stage) - elapsed)
        return remaining

    def check(self, reserve_seconds=120.):
        if self.remaining() <= reserve_seconds:
            raise BudgetExhausted("Stop before the next GPU batch; checkpoint and record budget_exhausted.")

    @contextmanager
    def reserve(self, stage: str, name: str):
        if self.active is not None:
            raise RuntimeError("Nested GPU reservations are not allowed.")
        # Exclusive lock prevents simultaneous runs from independently spending the same budget.
        lock = self.path.with_suffix(".lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
        try:
            # Another serial invocation may have updated the ledger after this
            # object was constructed. Read again only after acquiring the lock.
            if self.path.exists():
                fresh = GPUBudget(self.path, {k: v/3600 for k, v in self.limits.items()}, self.total/3600)
                self.data = fresh.data
            if stage not in self.limits:
                raise ValueError(f"Unknown budget stage: {stage}")
        except BaseException:
            lock.unlink()
            raise
        self.active = {"stage": stage, "name": name, "pid": os.getpid(),
                       "started_unix": time.time(), "status": "running"}
        self.started = time.monotonic()
        self.data["sessions"].append(self.active)
        self.save()
        try:
            self.check()
            yield self
            self.active["status"] = "completed"
        except BaseException as exc:
            self.active["status"] = "budget_exhausted" if isinstance(exc, BudgetExhausted) else "failed"
            self.active["error"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            self.active["charged_seconds"] = time.monotonic() - self.started
            self.active["finished_unix"] = time.time()
            self.save()
            self.active = None
            lock.unlink()
