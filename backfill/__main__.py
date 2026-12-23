"""Entry point for model preparation, serving, indexing and local experiments."""

import argparse
import asyncio
import json
import math
import os
import sqlite3
import tempfile
import sys
from pathlib import Path

import aiohttp

from .control import Control, MAX_ACTIVE, POLICIES
from .lab import benchmark, drill, baseline, configure_native
from .models import prepare, L3, L6
from .server import Endpoint, serving
from .store import collection, ingest
from .worker import run


def parser() -> argparse.ArgumentParser:
    """Describe the operations and their explicit state boundaries."""
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="action", required=True)
    for name, purpose in [
        ("fetch", "Download and verify the two pinned models"),
        ("baseline", "Measure three seconds of live load including a tenfold surge"),
        ("serve", "Host the live route and a bounded background endpoint"),
        ("run", "Build or resume an immutable vector collection"),
        ("benchmark", "Compare admission policies on a standard library snapshot"),
        ("demo", "Exercise stale telemetry, memory pressure and SIGKILL recovery"),
    ]:
        cmd = commands.add_parser(name, help=purpose, description=purpose)
        if name in ("baseline", "benchmark"):
            cmd.add_argument(
                "--surge-rps",
                default=300,
                type=int,
                help="peak arrivals/s (default 300), steady rate is one tenth",
            )
        if name == "baseline":
            cmd.add_argument(
                "--socket", type=Path, required=True, help="private Unix socket"
            )
            continue
        cmd.add_argument(
            "--models",
            type=Path,
            default=Path(".lab/models"),
            help="verified model cache (default .lab/models)",
        )
        if name == "fetch":
            continue
        cmd.add_argument(
            "--mode",
            choices=["shared", "cross"],
            default="shared",
            help="live L6 with L6 (shared) or L3 (cross) background",
        )
        if name in ("serve", "run"):
            cmd.add_argument(
                "--socket", type=Path, required=True, help="private Unix socket"
            )
        if name == "run":
            cmd.add_argument(
                "--source", type=Path, required=True, help="sealed id/text JSONL"
            )
            cmd.add_argument(
                "--revision", required=True, help="source revision identifier"
            )
            cmd.add_argument(
                "--destination", type=Path, required=True, help="collection SQLite path"
            )
            cmd.add_argument(
                "--baseline-ms", required=True, type=float, help="online-only p95"
            )
            cmd.add_argument(
                "--policy",
                choices=[p for p in POLICIES if p != "priority"],
                default="latency",
                help="latency (default) watches live pressure. Configure priority on the server",
            )
            cmd.add_argument(
                "--cap", type=int, choices=range(1, MAX_ACTIVE + 1), default=2
            )
            cmd.add_argument(
                "--stall", type=float, default=15, help="seconds without progress"
            )
        else:
            cmd.add_argument("--device", choices=["cpu", "mps"], default="cpu")
            cmd.add_argument("--deadline-ms", type=int, default=80)
            cmd.add_argument("--budget-mib", type=int, default=2048)
        if name in ("serve", "benchmark"):
            cmd.add_argument(
                "--native-ms",
                help="native latency target in ms or auto, primes both lanes",
            )
        if name == "serve":
            cmd.add_argument(
                "--priority", action="store_true", help="yield to pending live requests"
            )
        if name == "benchmark":
            cmd.add_argument(
                "--seconds", type=int, default=5, help="trace duration per policy"
            )
            cmd.add_argument("--documents", type=int, default=2200)
            cmd.add_argument("--seed", type=int, default=17, help="policy order seed")
    return root


async def main(args: argparse.Namespace) -> None:
    """Run a single operation. Only fetch has outbound network access."""
    if args.action in ("baseline", "benchmark") and not 10 <= args.surge_rps <= 1000:
        raise ValueError("Choose a peak rate between 10 and 1000 arrivals/s")
    if args.action == "fetch":
        for model in (L6, L3):
            prepare(args.models, model, True)
            print(f"Verified {model}")
    elif args.action == "baseline":
        print(await baseline(args.socket, args.surge_rps))
    elif args.action == "run":
        if not all(math.isfinite(x) and x > 0 for x in (args.stall, args.baseline_ms)):
            raise ValueError("Provide positive finite timings")
        if not args.revision.strip():
            raise ValueError("Empty revision")
        with collection(args.destination) as db:
            ingest(
                db,
                args.source,
                args.revision,
                args.models,
                L6 if args.mode == "shared" else L3,
            )
            result = await run(
                db,
                args.socket,
                Control(args.policy, args.cap, args.baseline_ms),
                args.stall,
                True,
            )
            print(json.dumps(result))
    else:
        if not 5 <= args.deadline_ms <= 10000:
            raise ValueError("Deadline outside 5 to 10000 ms")
        server = Endpoint(
            args.models, args.mode, args.device, args.deadline_ms, args.budget_mib
        )
        if args.action == "serve":
            async with serving(server, args.socket):
                if args.native_ms is not None:
                    await configure_native(server, args.socket, args.native_ms)
                server.priority = args.priority
                print("Ready", flush=True)
                await asyncio.Event().wait()
        else:
            with tempfile.TemporaryDirectory() as tmp:
                if args.action == "demo":
                    await drill(server, args.models, args.mode, Path(tmp))
                else:
                    if not 1 <= args.seconds <= 120 or args.documents < 1:
                        raise ValueError(
                            "Use 1 to 120 seconds and a positive document count"
                        )
                    await benchmark(
                        server,
                        args.models,
                        args.mode,
                        Path(tmp),
                        args.seconds,
                        args.documents,
                        args.seed,
                        args.surge_rps,
                        args.native_ms,
                    )


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["BENTOML_DO_NOT_TRACK"] = "True"
    os.environ.setdefault("BENTOML_HOME", str(Path(".lab/bento").absolute()))
    try:
        asyncio.run(main(parser().parse_args()))
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        ValueError,
        OSError,
        RuntimeError,
        sqlite3.Error,
        aiohttp.ClientError,
    ) as error:
        sys.exit(f"Stopped: {error}")
