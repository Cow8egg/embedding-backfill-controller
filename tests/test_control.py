"""Policy boundary and recovery tests over explicit input values."""

import time
import unittest
from typing import Any

from backfill.control import Control, shape


class Admission(unittest.TestCase):
    def setUp(self) -> None:
        self.sample: dict[str, Any] = dict(
            at=0.0,
            headroom=True,
            resident=True,
            busy=0,
            queue_ms=1.0,
            p95_ms=5.0,
            oldest_ms=0.0,
            deadline_ms=50,
            misses=0,
        )
        self.rows = [(i, [1] * width) for i, width in enumerate((16, 16, 64, 65))]
        self.policy = Control("token", 2, 5.0)

    def test_padding_and_service(self) -> None:
        self.assertEqual(shape(self.rows), 512)
        self.policy.record(self.rows, 48)
        self.assertEqual(
            self.policy.plan(self.sample, 0.01, self.rows, 0), self.rows[:3]
        )
        now = time.monotonic() + 1.1
        self.assertEqual(
            self.policy.plan(dict(self.sample, at=now), now, self.rows, 0), self.rows
        )

    def test_stale(self) -> None:
        for now in (-0.001, 0.101):
            self.assertEqual(self.policy.plan(self.sample, now, self.rows, 0), [])

    def test_memory(self) -> None:
        for policy in ("fixed1", "native", "latency", "token"):
            for key in ("resident", "headroom"):
                self.assertFalse(
                    Control(policy, 2, 3).plan(
                        dict(self.sample, **{key: False}), 0.01, self.rows, 0
                    )
                )

    def test_invalid_telemetry(self) -> None:
        for bad in (
            {"queue_ms": float("nan")},
            {"p95_ms": -1},
            {"headroom": "false"},
            {"busy": -1},
            {"misses": False},
            {"deadline_ms": float("inf")},
            {"resident": None},
        ):
            with self.subTest(bad=bad):
                sample = {**self.sample, **bad}
                self.assertEqual(self.policy.plan(sample, 0.01, self.rows, 0), [])
                self.assertEqual(self.policy.reason, "invalid telemetry")

    def test_partial_telemetry(self) -> None:
        self.assertFalse(self.policy.plan({}, 0.01, self.rows, 0))

    def test_inflight(self) -> None:
        self.assertFalse(self.policy.plan(self.sample, 0.01, self.rows, 2))
        self.assertFalse(
            self.policy.plan(dict(self.sample, busy=2), 0.01, self.rows, 0)
        )

    def test_pressure_and_recovery(self) -> None:
        for item in (
            dict(misses=1),
            dict(p95_ms=41),
            dict(queue_ms=13),
            dict(oldest_ms=15),
        ):
            self.assertFalse(
                self.policy.plan({**self.sample, **item}, 0.01, self.rows, 0)
            )
        self.assertFalse(self.policy.plan(self.sample, 0.08, self.rows, 0))
        self.assertTrue(self.policy.plan(dict(self.sample, at=0.2), 0.2, self.rows, 0))
        self.assertEqual(self.policy.limit, 1)
        self.assertFalse(
            self.policy.plan(dict(self.sample, at=0.21), 0.21, self.rows, 1)
        )
        self.assertTrue(
            self.policy.plan(dict(self.sample, at=0.41), 0.41, self.rows, 1)
        )
