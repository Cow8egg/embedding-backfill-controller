# Embedding backfill controller

A search index rebuild can monopolize the same accelerator that serves live queries. This worker reads an immutable JSONL snapshot, watches the inference queue and pauses new batches when search falls behind. A local SQLite collection holds the vectors and the restart checkpoint.

A **SIGKILL during a GPU forward pass** left four durable vectors and four unacknowledged ones in each deployment. Restart completed all 120 documents. The endpoint counted four repeated computations in each case.

| Apple M5 Pro, PyTorch MPS | Shared encoder | Separate encoders |
|---|---:|---:|
| Live / rebuild | MiniLM L6 / L6 | MiniLM L6 / L3 |
| Weight storage | 86.6 MiB | 153.0 MiB |
| Dispatch attempts with 140 ms telemetry delay | 0 | 0 |
| Dispatch attempts under memory pressure | 0 | 0 |
| Durable chunks after restart | 138 | 138 |
| Time from resuming the worker to completion | 0.67 s | 0.56 s |

In a [second comparison with warmed-up schedulers](docs/evidence.md#calibrated-gpu-comparison), a two-call cap in shared mode committed 304 vectors/s while all 84 live queries finished within 60 ms. In cross mode, giving pending live calls priority committed 349.5 vectors/s and met all 84 deadlines. Each observation lasted four seconds.

The earlier, heavily loaded runs missed the target even without a rebuild. Qualify live traffic first and defer if it fails. No policy won across both deployments. The worker requires an explicit policy choice, and token-aware admission remains experimental.

## Try the failure drill

Use uv 0.13.7 with CPython 3.12 on Linux x86-64 or Apple Silicon. The first command installs locked dependencies, then downloads and checks about 162 MB of model files from Hugging Face. The second runs offline on CPU and kills only its own child process.

```sh
uv run --locked python -m backfill fetch
uv run --locked python -m backfill demo --mode cross
```

Look for two pause records with zero attempts, then a summary with `documents` equal to 120 and a positive `duplicate` count. The corpus comes from local Python docstrings. Chunk counts and timings can vary. Add `--device mps` to require physical Metal inference. Run with `--mode shared` to exercise a single model instance.

## Where the worker sits

```text
interactive client ── /live ────────────────► L6 inference lane
                                                 ▲
snapshot ─► worker ── /backfill ────────────► L6 or L3 lane
              ▲ │                             same device
     /metrics ┘ └──► versioned SQLite collection
```

The interactive route stays independent of the worker. Every lane uses BentoML's adaptive batch dispatcher. In shared mode, foreground and background requests can join the same forward pass. In cross mode two resident encoders have separate queues and compete for one device.

Stopping dispatch cannot retract an executing kernel. The server keeps reservations until inference returns, even if a client disconnects. The worker commits returned vectors and completion state in one transaction. Trying to guarantee exactly one computation across an HTTP call and a local commit would require another coordination protocol. The smaller guarantee here is one durable result per chunk.

[Run a collection and inspect the controls](docs/operations.md) · [Compare policies](docs/evidence.md) · [Integration checks](ci/verify.sh)

## Troubleshooting

- **Stale telemetry or delayed completion.** Check the endpoint, its sample age and interactive queue. Restart the same command after recovery. Keep the revision and model unchanged.
- **Model download fails verification.** Check connectivity and free space. Rebuild a fresh cache with `fetch --models PATH`. Never disable the hash check.
- **Baseline fails.** Reduce concurrent load or increase actual inference capacity. A rebuild should wait when search alone misses its objective.
- **Cleanup.** The drill deletes its scratch directory. After stopping the server, remove the generated `.lab/models`, `.lab/bento` and `.venv` directories to reclaim local downloads and dependencies. Keep durable collections until their retention period ends.

This is a single-host reference deployment. It exposes no network listener, performs no index cutover and has no mutable-source mode. Model files retain their upstream licenses. The code is [MIT licensed](LICENSE).
