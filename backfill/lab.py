"""Reproducible open-loop comparison and real worker failure drills."""

import ast
import asyncio
import json
import math
import random
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any, Callable

import aiohttp

from .control import Control, percentile
from .models import L3, L6, digest
from .server import Endpoint, serving, MIB, PER_CALL, RESERVE
from .store import collection, ingest, progress
from .worker import connect, run

QUERIES = (
    "Create a temporary directory",
    "How do I parse an email address?",
    "Run a command with a timeout",
    "Sort records in descending order",
    "How does a regular expression match a multiline string?",
)


def corpus(manifest: Path, count: int) -> None:
    """Extract docstrings from the local Python standard library without executing them."""
    docs = []
    root = Path(sysconfig.get_path("stdlib"))
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                text = ast.get_docstring(node)
                if text and text.strip():
                    docs.append(dict(id=f"{path.name}:{node.lineno}", text=text[:1800]))
    random.Random(137).shuffle(docs)
    if len(docs) < count:
        raise ValueError(f"Only {len(docs)} standard library documents available")
    with manifest.open("x") as stream:
        for doc in docs[:count]:
            print(json.dumps(doc), file=stream)


async def _live(
    client: aiohttp.ClientSession, target: float, i: int
) -> tuple[bool, float]:
    try:
        async with client.post(
            "/live", json=dict(text=QUERIES[i % len(QUERIES)]), allow_redirects=False
        ) as response:
            ok = (
                response.status == 200
                and len((await response.json())["vectors"][0]) == 384
            )
    except (TimeoutError, aiohttp.ClientError):
        ok = False
    return ok, (time.monotonic() - target) * 1000


async def trace(
    socket: Path,
    seconds: float,
    deadline: int,
    observe: Callable[[], int] | None = None,
    surge_rps: int = 300,
) -> dict[str, Any]:
    """Release every arrival at an absolute time; include late launches and rejections."""
    tasks = []
    async with connect(socket) as client:
        start = time.monotonic()
        index = 0
        while index / surge_rps < seconds:
            offset = index / surge_rps
            surge = 0.35 <= offset / seconds < 0.65
            target = start + offset
            await asyncio.sleep(max(0.0, target - time.monotonic()))
            tasks.append(asyncio.create_task(_live(client, target, index)))
            index += 1 if surge else 10
        await asyncio.sleep(max(0.0, start + seconds - time.monotonic()))
        horizon = observe() if observe else 0
        outcomes = await asyncio.gather(*tasks)
    accepted = [ms for ok, ms in outcomes if ok]
    return dict(
        trace_vectors=horizon,
        arrivals=len(tasks),
        on_time=sum(ms < deadline for ms in accepted),
        rejects=len(tasks) - len(accepted),
        p95=round(percentile(accepted, 0.95), 2),
        p99=round(percentile(accepted, 0.99), 2),
    )


async def baseline(socket: Path, surge_rps: int) -> float:
    """Measure live p95 against the built-in trace, refusing a busy or failing baseline."""
    async with connect(socket) as client:
        async with client.get("/metrics", allow_redirects=False) as response:
            before = await response.json()
        if before["busy"]:
            raise ValueError("Stop backfill before measuring")
        stats = await trace(socket, 3.0, before["deadline_ms"], surge_rps=surge_rps)
        async with client.get("/metrics", allow_redirects=False) as response:
            after = await response.json()
    if after["busy"] or before["computed"] != after["computed"]:
        raise ValueError("Backfill overlapped baseline")
    if stats["on_time"] < 0.99 * stats["arrivals"]:
        raise ValueError(
            f"Live-only objective missed ({stats['on_time']}/{stats['arrivals']}). "
            "Check capacity before backfilling."
        )
    return float(stats["p95"])


async def _prime(server: Endpoint, socket: Path, policy: str) -> None:
    server.reset(policy == "priority")
    async with connect(socket) as client:
        for i in range(24):
            await _live(client, time.monotonic(), i)
        if server.prime_both and server.back is not server.live:
            # Give the independent rebuild scheduler the same number of
            # priming calls. Exclude these from scored device and HTTP counts.
            for _ in range(24):
                payload = dict(
                    ids=[[101, 111, 102]],
                    at=time.monotonic(),
                    digest=server.back.digest,
                )
                async with client.post(
                    "/backfill", json=payload, allow_redirects=False
                ) as response:
                    if response.status != 200:
                        raise RuntimeError("Cannot warm resident background scheduler")
                    await response.read()
            server.computed = server.peak_busy = 0
    server.samples.clear()


async def configure_native(server: Endpoint, socket: Path, setting: str) -> None:
    """Freeze a native latency target independently of the scored traffic."""
    if setting == "auto":
        await _prime(server, socket, "online")
        overhead = []
        async with connect(socket) as client:
            for index in range(32):
                start = time.monotonic()
                async with client.post(
                    "/live",
                    json=dict(text=QUERIES[index % len(QUERIES)]),
                    allow_redirects=False,
                ) as reply:
                    if reply.status != 200:
                        raise RuntimeError("Calibration rejected a single live request")
                    result = await reply.json()
                    ms = (time.monotonic() - start) * 1000
                    overhead.append(
                        max(0.0, ms - result["queue_ms"] - result["service_ms"])
                    )
        reserve = math.ceil(max(0.05 * server.deadline_ms, percentile(overhead, 0.95)))
        budget = server.deadline_ms - reserve
    else:
        budget = int(setting)
    if not 1 <= budget <= server.deadline_ms:
        raise ValueError(
            "Native budget must be positive and within the client deadline"
        )
    server.native_ms = budget
    server.prime_both = True
    await _prime(server, socket, "native")
    print(
        json.dumps(dict(native_ms=budget, deadline_ms=server.deadline_ms)), flush=True
    )


async def _case(
    server: Endpoint,
    socket: Path,
    models: Path,
    source: Path,
    mode: str,
    seconds: float,
    policy: str,
    baseline: float,
    label: str,
    surge_rps: int,
) -> dict[str, Any]:
    await _prime(server, socket, policy)
    with collection(source.parent / f"{label}.sqlite") as db:
        ingest(db, source, "stdlib-v1", models, L6 if mode == "shared" else L3)
        lengths = [
            r[0] for r in db.execute("SELECT json_array_length(tokens) FROM parts")
        ]
        if policy != "online":
            work = asyncio.create_task(
                run(db, socket, Control(policy, 3, baseline), stall=5)
            )
        live = await trace(
            socket,
            seconds,
            server.deadline_ms,
            lambda: progress(db)["vectors"],
            surge_rps,
        )
        at_end = live["trace_vectors"]
        after = None
        if policy != "online":
            try:
                after = await asyncio.wait_for(work, timeout=20.0)
            except TimeoutError:
                pass
            while server.busy:
                await asyncio.sleep(0.01)
        final = progress(db)
        return dict(
            case=label,
            **live,
            chunks=len(lengths),
            min_tokens=min(lengths),
            max_tokens=max(lengths),
            vectors_per_s=round(at_end / seconds, 2),
            finish_s=after["seconds"] if after else None,
            remaining=final["remaining"],
            computed=server.computed,
            duplicate=server.computed - final["vectors"],
            peak_calls=server.peak_busy,
            rejected_chunks=final["attempts"] - server.computed,
            peak_mib=round(server.high_water / MIB, 1),
        )


async def benchmark(
    server: Endpoint,
    models: Path,
    mode: str,
    scratch: Path,
    seconds: float,
    documents: int,
    seed: int,
    surge_rps: int,
    native_ms: str | None,
) -> None:
    """Select a static cap on a validation window, then score against the same trace."""
    source = scratch / "corpus.jsonl"
    corpus(source, documents)
    socket = scratch / "endpoint"
    print(
        json.dumps(
            dict(
                mode=mode,
                device=server.device,
                python=sys.version.split()[0],
                documents=documents,
                corpus=digest(source),
                seed=seed,
                surge_rps=surge_rps,
                deadline_ms=server.deadline_ms,
                seconds=seconds,
                weights=server.weight_bytes,
                budget=server.budget,
            )
        ),
        flush=True,
    )
    async with serving(server, socket):

        async def case(
            policy: str, baseline: float, calibrate: bool = False
        ) -> dict[str, Any]:
            result = await _case(
                server,
                socket,
                models,
                source,
                mode,
                seconds / 2 if calibrate else seconds,
                policy,
                baseline,
                ("tune-" if calibrate else "") + policy,
                surge_rps,
            )
            print(json.dumps(result), flush=True)
            return result

        # Pay cold-shape compilation before comparing policies, including
        # padding incurred when the native batcher mixes foreground and backfill.
        if server.device == "mps":
            for encoder in server.encoders:
                for width in (16, 32, 64, 128):
                    for rows in range(1, 18):
                        encoder.encode([[101] + [111] * (width - 2) + [102]] * rows)
        if native_ms is not None:
            await configure_native(server, socket, native_ms)
        online = await case("online", 0)
        feasible = online["on_time"] >= 0.99 * online["arrivals"]
        validation = [
            await case(p, online["p95"], True) for p in ("fixed1", "fixed2", "native")
        ]

        def rank(r: dict[str, Any]) -> tuple[float, float]:
            success = r["on_time"] / r["arrivals"]
            return min(success, 0.99), r["vectors_per_s"]

        best = max(validation, key=rank)["case"].removeprefix("tune-")
        print(
            json.dumps(dict(selected_cap=best, baseline_feasible=feasible)), flush=True
        )
        policies = list(
            dict.fromkeys(
                (best, "fixed1", "fixed2", "native", "priority", "latency", "token")
            )
        )
        random.Random(seed).shuffle(policies)
        for policy in policies:
            await case(policy, online["p95"])


async def drill(server: Endpoint, models: Path, mode: str, scratch: Path) -> None:
    """Delay telemetry, force memory pressure, kill an executing worker, then resume."""
    source, db_path, socket = (
        scratch / "source",
        scratch / "v1.sqlite",
        scratch / "endpoint",
    )
    corpus(source, 120)
    async with serving(server, socket):
        await _prime(server, socket, "native")
        baseline = await trace(socket, 0.5, server.deadline_ms)
        with collection(db_path) as db:
            ingest(db, source, "v1", models, L6 if mode == "shared" else L3)
            for reason in ("stale telemetry", "memory or residency"):
                saved = server.budget
                pressure = None
                if reason == "stale telemetry":
                    server.delay = 0.14
                else:
                    if server.device == "mps":
                        import torch

                        server.budget = (
                            server.allocated() + RESERVE + PER_CALL + 16 * MIB
                        )
                        pressure = torch.ones(64 * MIB, dtype=torch.uint8, device="mps")
                        torch.mps.synchronize()
                    else:
                        server.budget = server.allocated()
                try:
                    await run(
                        db, socket, Control("token", 1, baseline["p95"]), stall=0.35
                    )
                except TimeoutError as error:
                    if reason not in str(error):
                        raise
                else:
                    raise RuntimeError("Expected paused controller")
                finally:
                    server.delay = 0.0
                    del pressure
                    server.budget = saved
                if progress(db)["attempts"]:
                    raise RuntimeError("Unsafe dispatch")
                print(
                    json.dumps(
                        dict(
                            paused=reason,
                            attempts=0,
                            pressure_mib=(
                                64
                                if server.device == "mps"
                                and reason.startswith("memory")
                                else 0
                            ),
                        )
                    ),
                    flush=True,
                )
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "backfill",
            "run",
            "--models",
            str(models),
            "--mode",
            mode,
            "--socket",
            str(socket),
            "--source",
            str(source),
            "--revision",
            "v1",
            "--destination",
            str(db_path),
            "--baseline-ms",
            str(baseline["p95"]),
            "--policy",
            "fixed1",
            stdout=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(12):
                while not (server.computed >= 4 and server.running):
                    if child.returncode is not None:
                        raise RuntimeError("Worker exited before kill")
                    await asyncio.sleep(0.0005)
                killed = server.running
                child.kill()
                await child.wait()
                while server.busy:
                    await asyncio.sleep(0.001)
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()
        with collection(db_path) as db:
            before = progress(db)
            ingest(db, source, "v1", models, L6 if mode == "shared" else L3)
            result = await run(db, socket, Control("fixed1", 1, baseline["p95"]))
            partitions = db.execute("SELECT count(*) FROM completed").fetchone()[0]
            if (
                not before["vectors"]
                or not before["remaining"]
                or result["remaining"]
                or partitions != 120
                or server.computed <= result["vectors"]
            ):
                raise RuntimeError("Recovery invariant failed")
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        device=server.device,
                        baseline=baseline,
                        committed_before_kill=before["vectors"],
                        running=killed,
                        durable=result["vectors"],
                        documents=partitions,
                        duplicate=server.computed - result["vectors"],
                        resume_s=result["seconds"],
                    )
                ),
                flush=True,
            )
