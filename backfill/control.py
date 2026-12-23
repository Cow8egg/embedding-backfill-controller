"""Conservative admission over independently timestamped endpoint samples."""

import math
import time
from dataclasses import dataclass, field
from typing import Any

from .store import Row

TTL = 0.100
MAX_ACTIVE = 3
MAX_ROWS = 4
POLICIES = ("native", "fixed1", "fixed2", "priority", "latency", "token")


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank quantile. Empty windows contribute zero."""
    return sorted(values)[math.ceil(len(values) * fraction) - 1] if values else 0.0


def valid_metrics(sample: dict[str, Any]) -> bool:
    """Reject partial samples and non-finite values before evaluating thresholds."""
    for key in ("at", "deadline_ms", "p95_ms", "queue_ms", "oldest_ms"):
        value = sample.get(key)
        if (
            value is None
            or type(value) not in (int, float)
            or not 0 <= value < math.inf
        ):
            return False
    for key in ("busy", "misses"):
        if type(sample.get(key)) is not int or sample[key] < 0:
            return False
    return (
        sample["deadline_ms"] > 0
        and type(sample.get("resident")) is bool
        and type(sample.get("headroom")) is bool
    )


def shape(rows: list[Row]) -> int:
    """Round token lengths like the encoder and include all padding costs."""
    width = max(len(ids) for _, ids in rows)
    return len(rows) * next(n for n in (16, 32, 64, 128) if n >= width)


@dataclass
class Control:
    """Policy state scoped to a single run and a calibrated live-service baseline."""

    policy: str
    ceiling: int
    baseline_ms: float
    limit: int = 1
    next_raise: float = 0.0
    cost: dict[int, float] = field(default_factory=dict)
    reason: str = "starting"
    observed: dict[int, float] = field(default_factory=dict)

    def record(self, rows: list[Row], service_ms: float) -> None:
        """Track device service time by padded token volume with asymmetric smoothing."""
        key = shape(rows)
        self.observed[key] = time.monotonic()
        old = self.cost.get(key, service_ms)
        self.cost[key] = max(service_ms, 0.8 * old + 0.2 * service_ms)

    def plan(
        self, sample: dict[str, Any], now: float, rows: list[Row], active: int
    ) -> list[Row]:
        """Decide whether another dispatch fits. Never reclaim executing kernels."""

        def stop(reason: str) -> list[Row]:
            self.limit = 0
            self.next_raise = now + 0.15
            self.reason = reason
            return []

        if not valid_metrics(sample):
            return stop("invalid telemetry")
        if not 0 <= now - sample["at"] <= TTL:
            return stop("stale telemetry")
        if not sample["resident"] or not sample["headroom"]:
            return stop("memory or residency")
        deadline = sample["deadline_ms"]
        if self.policy in ("latency", "token"):
            if sample["p95_ms"] >= 0.8 * deadline or sample["misses"]:
                return stop("live latency")
            if (
                self.policy == "token"
                and max(sample["queue_ms"], sample["oldest_ms"]) >= deadline / 4
            ):
                return stop("inference queue")
            if now >= self.next_raise:
                self.limit = min(self.ceiling, self.limit + 1)
                self.next_raise = now + 0.20
        else:
            fixed = {"fixed1": 1, "fixed2": 2}
            self.limit = min(self.ceiling, fixed.get(self.policy, MAX_ACTIVE))
        if max(active, sample["busy"]) >= self.limit:
            if self.limit:
                self.reason = "capacity"
            return []
        batch = rows[:MAX_ROWS]
        if self.policy == "token":
            slack = (
                deadline - max(sample["p95_ms"], self.baseline_ms) - sample["queue_ms"]
            )
            while batch:
                # Forget transient cold-shape outliers after a quiet interval.
                if now - self.observed.get(shape(batch), now) > 1:
                    self.cost.pop(shape(batch), None)
                predicted = self.cost.get(
                    shape(batch), self.baseline_ms * (1 + shape(batch) / 512)
                )
                if predicted * (1 + max(active, sample["busy"])) < 0.7 * slack:
                    break
                batch = batch[:-1]
            if not batch:
                return stop("service estimate")
        self.reason = "admitted"
        return batch
