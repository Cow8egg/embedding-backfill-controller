"""Local inference endpoint with native adaptive batching and independent live traffic."""

import asyncio
import math
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from aiohttp import web

from .control import MAX_ROWS, MAX_ACTIVE, TTL, percentile
from .models import Encoder, L3, L6

MIB = 1024**2
RESERVE = 256 * MIB
PER_CALL = 128 * MIB


@dataclass
class Request:
    """One bounded client call; mixed live and background calls may share a forward pass."""

    ids: list[list[int]]
    arrival: float
    live: bool


class Endpoint:
    """Own model residency, per-model inference lanes and server-side safety checks."""

    def __init__(
        self, models: Path, mode: str, device: str, deadline_ms: int, budget_mib: int
    ):
        import torch

        torch.set_num_threads(2)
        self.device = device
        self.deadline_ms = deadline_ms
        self.native_ms = deadline_ms
        self.prime_both = False
        self.budget = budget_mib * MIB
        if device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS unavailable. Select --device cpu explicitly.")
            self.budget = min(
                self.budget, int(torch.mps.recommended_max_memory() * 0.8)
            )
        names = [L6] if mode == "shared" else [L6, L3]
        required = sum(
            (models / name / "model.safetensors").stat().st_size for name in names
        )
        if self.allocated() + required + RESERVE + PER_CALL > self.budget:
            raise ValueError("Budget cannot hold resident weights and working reserves")
        self.live = Encoder(models, L6, device)
        self.back = self.live if mode == "shared" else Encoder(models, L3, device)
        self.encoders = list(dict.fromkeys((self.live, self.back)))
        self.weight_bytes = sum(e.weight_bytes for e in self.encoders)
        self.busy = self.running = self.computed = 0
        self.high_water = self.peak_busy = 0
        self.samples: deque[tuple[float, float, float, bool]] = deque(maxlen=4096)
        self.outstanding: dict[int, float] = {}
        self.delay = 0.0
        self.priority = False
        self.lanes: dict[Encoder, Any] = {}
        self.dispatchers: list[Any] = []
        for encoder in self.encoders:
            for n in (1, 4):
                encoder.encode([[101] + [111] * (14 if n == 1 else 126) + [102]] * n)
        self.reset()

    def allocated(self) -> int:
        """Read process driver bytes on MPS. CPU mode accounts only for weights."""
        import torch

        if self.device == "mps":
            return int(torch.mps.driver_allocated_memory())
        return getattr(self, "weight_bytes", 0)

    def reset(self, priority: bool = False) -> None:
        """Start an independent comparison only after old requests have drained."""
        if self.busy or self.outstanding:
            raise RuntimeError("Endpoint has not drained")
        self.priority = priority
        self.samples.clear()
        self.high_water = self.allocated()
        self.peak_busy = self.computed = 0
        for dispatcher in self.dispatchers:
            dispatcher.shutdown()
        self.dispatchers.clear()
        for encoder in self.encoders:
            self.lanes[encoder] = self._lane(encoder)

    def _lane(self, encoder: Encoder) -> Any:
        from bentoml._internal.marshal.dispatcher import CorkDispatcher

        dispatcher: Any = CorkDispatcher(
            max_latency_in_ms=self.native_ms,
            max_batch_size=8,
            fallback=lambda: None,
            get_batch_size=lambda request: 1,
        )
        self.dispatchers.append(dispatcher)

        async def run(calls: Sequence[Request]) -> list[dict[str, Any]]:
            start = time.monotonic()
            rows = [row for call in calls for row in call.ids]
            offline = sum(len(c.ids) for c in calls if not c.live)
            self.running += offline
            try:
                vectors = await asyncio.to_thread(encoder.encode, rows)
                self.computed += offline
                self.high_water = max(self.high_water, self.allocated())
            finally:
                self.running -= offline
            elapsed = (time.monotonic() - start) * 1000
            results = []
            pos = 0
            for call in calls:
                end = pos + len(call.ids)
                results.append(
                    dict(
                        vectors=vectors[pos:end],
                        queue_ms=(start - call.arrival) * 1000,
                        service_ms=elapsed,
                        digest=encoder.digest,
                    )
                )
                pos = end
            return results

        return dispatcher(run)

    def sample(self) -> dict[str, Any]:
        """Observe the trailing 350 ms and include unfinished live requests."""
        now = time.monotonic()
        while self.samples and now - self.samples[0][0] > 0.35:
            self.samples.popleft()
        allocated = self.allocated()
        return dict(
            at=now,
            deadline_ms=self.deadline_ms,
            native_ms=self.native_ms,
            p95_ms=percentile([s[1] for s in self.samples], 0.95),
            queue_ms=percentile([s[2] for s in self.samples], 0.95),
            misses=sum(s[3] for s in self.samples),
            oldest_ms=(now - min(self.outstanding.values(), default=now)) * 1000,
            busy=self.busy,
            running=self.running,
            computed=self.computed,
            resident=all(
                e.weights["embeddings.word_embeddings.weight"].device.type
                == self.device
                for e in self.encoders
            ),
            headroom=allocated + RESERVE + (self.busy + 1) * PER_CALL <= self.budget,
            allocated=allocated,
            budget=self.budget,
            weights=self.weight_bytes,
            model=self.back.digest,
            live_model=self.live.digest,
            device=self.device,
        )

    async def metrics(self, request: web.Request) -> web.Response:
        """Sample before transport delay, so consumers can reject old data."""
        data = self.sample()
        if self.delay:
            await asyncio.sleep(self.delay)
        return web.json_response(data)

    async def embed(self, request: web.Request) -> web.Response:
        """Serve the live route directly. Check model and lease at background admission."""
        arrival = time.monotonic()
        live = request.path == "/live"
        encoder = self.live if live else self.back
        try:
            data = await request.json()
            if live:
                text = data["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError()
                ids = [encoder.tokenizer.encode(text).ids]
            else:
                ids = data["ids"]
                if data["digest"] != encoder.digest:
                    raise web.HTTPConflict()
                stamp = float(data["at"])
            if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_ROWS:
                raise ValueError()
            if any(
                not isinstance(row, list)
                or not 2 <= len(row) <= 128
                or any(type(i) is not int or not 0 <= i < 30522 for i in row)
                for row in ids
            ):
                raise ValueError()
        except (ValueError, TypeError, KeyError):
            raise web.HTTPBadRequest() from None
        call = Request(ids, arrival, live)
        if live:
            if len(self.outstanding) >= 64:
                self.samples.append((arrival, 0.0, 0.0, True))
                raise web.HTTPTooManyRequests()
            self.outstanding[id(call)] = arrival
        else:
            # Priority variant holds new work outside the native batcher.
            if self.priority and self.outstanding:
                raise web.HTTPTooManyRequests()
            status = self.sample()
            if (
                not math.isfinite(stamp)
                or not 0 <= status["at"] - stamp <= TTL
                or self.busy >= MAX_ACTIVE
                or not status["headroom"]
                or not status["resident"]
            ):
                raise web.HTTPTooManyRequests()
            self.busy += 1
            self.peak_busy = max(self.busy, self.peak_busy)
        result = None
        try:
            result = await self.lanes[encoder](call)
            if result is None:
                raise web.HTTPServiceUnavailable()
            return web.json_response(result)
        finally:
            if live:
                del self.outstanding[id(call)]
                end = time.monotonic()
                ms = (end - arrival) * 1000
                self.samples.append(
                    (
                        end,
                        ms,
                        result["queue_ms"] if result else 0.0,
                        result is None or ms >= self.deadline_ms,
                    )
                )
            else:
                self.busy -= 1


@asynccontextmanager
async def serving(endpoint: Endpoint, socket: Path) -> AsyncIterator[None]:
    """Bind only inside a private directory. Never replace another listener's socket."""
    if socket.exists() or socket.parent.stat().st_mode & 0o077:
        raise ValueError(
            "Choose an unused socket inside a private directory (mode 700)"
        )
    app = web.Application(client_max_size=65536)
    app.router.add_get("/metrics", endpoint.metrics)
    app.router.add_post("/live", endpoint.embed)
    app.router.add_post("/backfill", endpoint.embed)
    runner = web.AppRunner(app, handler_cancellation=False)
    await runner.setup()
    try:
        await web.UnixSite(runner, str(socket)).start()
        yield
    finally:
        await runner.cleanup()
        for dispatcher in endpoint.dispatchers:
            dispatcher.shutdown()
