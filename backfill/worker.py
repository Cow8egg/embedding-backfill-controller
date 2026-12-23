"""One local worker, with backpressure independent of the interactive request path."""

import asyncio
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp

from .control import Control
from .store import Row, finish, pending, progress


def connect(socket: Path) -> aiohttp.ClientSession:
    """Connect only to a local Unix socket. Disable ambient proxy and credential lookup."""
    return aiohttp.ClientSession(
        "http://localhost",
        connector=aiohttp.UnixConnector(path=str(socket)),
        timeout=aiohttp.ClientTimeout(total=5),
        trust_env=False,
    )


async def _submit(
    client: aiohttp.ClientSession, target: str, rows: list[Row], stamp: float
) -> dict[str, Any] | None:
    data = dict(ids=[ids for _, ids in rows], digest=target, at=stamp)
    async with client.post("/backfill", json=data, allow_redirects=False) as response:
        if response.status in (429, 503):
            return None
        if response.status != 200:
            raise ValueError(f"Background endpoint returned {response.status}")
        body: dict[str, Any] = await response.json()
        if body["digest"] != target:
            raise ValueError("Wrong embedding model")
        return body


async def run(
    db: sqlite3.Connection,
    socket: Path,
    control: Control,
    stall: float = 15.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Drain a sealed collection; leave durable progress for restart on failure."""
    target = db.execute("SELECT model FROM identity").fetchone()[0]
    active: dict[asyncio.Task[Any], list[Row]] = {}
    stats: Counter[str] = Counter()
    sample: dict[str, Any] = {}
    started = last = time.monotonic()
    report = refresh = retry = 0.0
    done = 0
    async with connect(socket) as client:
        try:
            while True:
                for task in list(active):
                    if task.done():
                        batch = active.pop(task)
                        result = task.result()
                        if result is None:
                            stats["rejected"] += 1
                            retry = time.monotonic() + 0.008
                        else:
                            finish(db, batch, result["vectors"])
                            control.record(batch, result["service_ms"])
                            last = time.monotonic()
                            done += len(batch)
                rows = pending(
                    db, {seq for batch in active.values() for seq, _ in batch}
                )
                now = time.monotonic()
                if not rows and not active:
                    return dict(
                        **progress(db),
                        seconds=round(now - started, 4),
                        events=dict(stats),
                    )
                if now >= refresh:
                    try:
                        async with client.get(
                            "/metrics",
                            allow_redirects=False,
                            timeout=aiohttp.ClientTimeout(total=0.25),
                        ) as r:
                            if r.status != 200:
                                sample = {}
                            else:
                                sample = await r.json()
                    except (TimeoutError, aiohttp.ClientError, ValueError):
                        sample = {}
                    if not isinstance(sample, dict) or not sample.get("model"):
                        sample = {}
                    if sample and sample["model"] != target:
                        raise ValueError(
                            "Model changed. Check endpoint and destination."
                        )
                    now = time.monotonic()
                    refresh = now + 0.020
                if not sample:
                    control.reason = "missing telemetry"
                    control.limit = 0
                    control.next_raise = now + 0.15
                if rows and sample and now >= retry:
                    batch = control.plan(sample, now, rows, len(active))
                    if batch:
                        with db:
                            db.executemany(
                                "UPDATE parts SET attempts=attempts+1 WHERE seq=?",
                                [(seq,) for seq, _ in batch],
                            )
                        active[
                            asyncio.create_task(
                                _submit(client, target, batch, sample["at"])
                            )
                        ] = batch
                        stats["sent"] += 1
                        continue
                stats[control.reason] += 1
                if verbose and now >= report:
                    remaining = progress(db)["remaining"]
                    eta = (
                        round(remaining * (now - started) / done, 1)
                        if done and control.limit
                        else None
                    )
                    print(
                        json.dumps(
                            dict(
                                reason=control.reason,
                                remaining=remaining,
                                eta_seconds=eta,
                                status=(
                                    "running" if control.limit and active else "delayed"
                                ),
                            )
                        ),
                        flush=True,
                    )
                    report = now + 1
                if now - last > stall:
                    raise TimeoutError(
                        f"Completion delayed ({control.reason}). Resume this collection."
                    )
                if active:
                    await asyncio.wait(
                        active, timeout=0.01, return_when=asyncio.FIRST_COMPLETED
                    )
                else:
                    await asyncio.sleep(0.008)
        finally:
            # Unknown outcomes are retried on restart. Never mark them complete.
            await asyncio.gather(*active, return_exceptions=True)
