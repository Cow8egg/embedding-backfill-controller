"""Exercise both serving topologies through real HTTP requests and SQLite writes."""

import asyncio
import json
import math
import struct
import tempfile
import time
import unittest
from pathlib import Path

from backfill.control import Control
from backfill.models import L6, L3
from backfill.lab import configure_native
from backfill.server import Endpoint, serving
from backfill.store import collection, ingest, progress
from backfill.worker import connect, run
from tests.test_collection import MODELS


class Inference(unittest.TestCase):
    def test_reference(self) -> None:
        endpoint = Endpoint(MODELS, "cross", "cpu", 300, 2048)
        # Leading components from independent BertModel forward passes (CPU).
        for model, expected in [
            (endpoint.live, [-0.05991856, 0.05006983, -0.02413479]),
            (endpoint.back, [0.03493834, -0.03798267, 0.05613228]),
        ]:
            short, long = model.encode([[101, 111, 102], [101] + [111] * 126 + [102]])
            self.assertLess(math.dist(short[:3], expected), 1e-5)
            self.assertLess(math.dist(short, model.encode([[101, 111, 102]])[0]), 1e-5)
            self.assertGreater(math.dist(short, long), 0.01)

    def test_no_capacity(self) -> None:
        with self.assertRaises(ValueError):
            Endpoint(MODELS, "cross", "cpu", 100, 500)

    def test_both_modes(self) -> None:
        for mode, model in (("shared", L6), ("cross", L3)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                asyncio.run(self._check(mode, model, Path(d)))

    async def _check(self, mode: str, model: str, root: Path) -> None:
        endpoint = Endpoint(MODELS, mode, "cpu", 500, 2048)
        self.assertEqual(endpoint.live is endpoint.back, mode == "shared")
        source = root / "docs"
        source.write_text(json.dumps(dict(id="a", text="List files")) + "\n")
        sock = root / "socket"
        with collection(root / "v1.sqlite") as db:
            ingest(db, source, "one", MODELS, model)
            with self.assertRaisesRegex(TimeoutError, "missing telemetry"):
                await run(db, sock, Control("fixed1", 1, 10), stall=0.04)
            self.assertEqual(progress(db)["attempts"], 0)
            async with serving(endpoint, sock), connect(sock) as client:
                if mode == "cross":
                    await configure_native(endpoint, sock, "auto")
                    self.assertLessEqual(endpoint.sample()["native_ms"], 475)
                    self.assertEqual(endpoint.computed, 0)
                body = dict(
                    ids=[[101, 102]],
                    at=time.monotonic() - 1,
                    digest=endpoint.back.digest,
                )
                for data, status in (
                    (body, 429),
                    (dict(body, digest="old"), 409),
                    (dict(body, ids=[[-1, 0]]), 400),
                ):
                    async with client.post("/backfill", json=data) as reply:
                        self.assertEqual(reply.status, status)
                async with client.post("/live", json=dict(text="List files")) as live:
                    query = (await live.json())["vectors"][0]
                result = await run(db, sock, Control("token", 1, 10))
                self.assertEqual(result["vectors"], 1)
                saved = struct.unpack(
                    "<384f", db.execute("SELECT vector FROM parts").fetchone()[0]
                )
                self.assertEqual(math.dist(query, saved) < 1e-4, mode == "shared")
                await run(db, sock, Control("token", 1, 10))
                self.assertEqual(endpoint.computed, 1)
