# Measured behavior

**Choose a policy per deployment.** Under heavy load, even the live-only service missed its objective in four comparisons. A [calibrated repeat](#calibrated-gpu-comparison) with the local test VM shut down passed both live-only checks. The best observed shared-model result used a static cap. The best observed cross-model result used the priority gate.

## Method

The physical device was an Apple M5 Pro with 24 GiB unified memory. Both variants ran PyTorch 2.16.0 on MPS with Python 3.12.16, a 2 GiB admission budget and one resident L6 interactive model. The cross-model test added an independent L3 encoder with its own inference lane on the same device. Different architectures have different costs. Compare policies **within** a topology.

The live objective was **at least 99% of all arrivals strictly before 60 ms**. Requests followed absolute timestamps. A tenfold surge occupied the middle 30% of each four-second trace. The generator never waited for one reply before scheduling the next. Five short search strings repeated in deterministic order. The deadline clock starts at scheduled arrival, so delayed event-loop scheduling counts against the objective. Interactive requests end at an embedding response. There is no retrieval or ranking stage.

Every request used real model weights and a Unix HTTP socket. One process hosted the benchmark generator, endpoint and worker tasks. The failure drill used a separate worker process. GPU inference ran in threads. Shape warmup covered widths 16, 32, 64 and 128 with 1 to 17 rows. Each case reset the native scheduler, primed it with 24 live requests, and began with a fresh, pre-tokenized snapshot. The workload is drawn from docstrings in top-level standard library Python modules, truncated to 1,800 characters for the lab and shuffled with seed 137. Chunks spanned 3 to 128 tokens in both corpora.

- **online** exercises just the live model. **fixed1** and **fixed2** feed one or two background calls. **native** feeds all three allowed calls. Every arm runs the same unmodified BentoML 1.4.40 adaptive dispatcher. These are separate static caps over native scheduling.
- **priority** adds a server-side gate ahead of that scheduler. The pinned dispatcher has no request-class priority option. This arm evaluates the additional gate separately from native behavior. It never interrupts kernels or changes the internal batch order.
- **latency** and **token** use the feedback rules in the [operator guide](operations.md). The same hard limits on concurrency, telemetry age and memory apply to all background arms.
- Static tuning used separate half-duration runs. Rank on-time fraction capped at 99% first, then useful vectors per second. A selected cap can still be infeasible. All caps are scored again on the full trace in shuffled order. No timing data from a scored background run feeds another policy.

**Read the tables.** On time includes all arrivals in the denominator. Refused counts unsuccessful live responses. Tail latencies are nearest-rank percentiles among successful responses. Vectors/s counts durable vectors at the trace horizon divided by four seconds. A smaller corpus can cap throughput. Finish measures time from worker start, including any drain after arrivals end. An em dash means there was no backfill or it did not finish. Stop after five seconds without progress or twenty seconds of post-trace drain. Open counts unfinished chunks. Repeated counts completed device work minus durable vectors, including uncommitted results at timeout. Peak calls counts outstanding background HTTP requests. Driver MiB is the largest observed MPS driver allocation sampled after warmup and at forward-pass returns. Caches are included. Transient peaks can be higher.

## Reproduce

After [model setup](../README.md), run on an isolated Apple Silicon host. The benchmark deliberately exercises overload even when live-only service is infeasible.

```sh
for mode in shared cross; do
  uv run --locked python -m backfill benchmark --device mps --mode "$mode" --seconds 4 --documents 2800 --deadline-ms 60 --seed 17
  uv run --locked python -m backfill benchmark --device mps --mode "$mode" --seconds 4 --documents 1200 --deadline-ms 60 --surge-rps 60 --seed 23
done
```

The command prints aggregate JSON lines including the manifest digest, model bytes, arrival count, selected cap, live-only feasibility and unfinished work. A different Python distribution can change the manifest.

## Stress trial, 30 to 300 arrivals/s

The 2,800-document snapshot yielded 3,241 chunks. Its SHA-256 was `44c854baa2f3c93e2a1b2d492399ce127bde0426f3afd057e79c661538d17dc1`. Both live-only baselines failed the objective. No policy qualifies. The token policy admitted zero chunks in both topologies, even after the burst, because its baseline-derived service estimate exceeded the available slack. The latency policy made progress but missed the target. Large changes in host load make the apparent cross-model improvement over online-only especially unreliable.

### Shared L6

Validation measured fixed1 at 96/222 on time and 106 vectors/s, fixed2 at 189/222 on time and 124 vectors/s, native at 219/222 on time and 252 vectors/s. The selected cap was **native**.

| Policy | On time | Refused | p95 / p99 ms | Vectors/s | Finish s | Open | Repeated | Peak calls | Driver MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | 421/444 | 23 | 33.66 / 37.2 | 0 | — | 3241 | 0 | 0 | 1223.3 |
| fixed1 | 130/444 | 221 | 146.66 / 180.16 | 47 | — | 853 | 0 | 1 | 1223.3 |
| fixed2 | 356/444 | 55 | 63.53 / 78.84 | 156 | 15.61 | 0 | 0 | 2 | 1223.3 |
| native | 84/444 | 263 | 151.47 / 167.6 | 128 | 18.21 | 0 | 0 | 3 | 1223.3 |
| priority | 186/444 | 133 | 87.76 / 118.4 | 43 | 20.79 | 0 | 0 | 3 | 1223.3 |
| latency | 420/444 | 22 | 43.12 / 55.93 | 67 | 15.73 | 0 | 0 | 3 | 1223.3 |
| token | 373/444 | 70 | 49.4 / 56.8 | 0 | — | 3241 | 0 | 0 | 1223.3 |

### L6 live and L3 backfill

Validation measured fixed1 at 149/222 on time and 102 vectors/s, fixed2 at 53/222 on time and 112 vectors/s, native at 11/222 on time and 92 vectors/s. The selected cap was **fixed1**.

| Policy | On time | Refused | p95 / p99 ms | Vectors/s | Finish s | Open | Repeated | Peak calls | Driver MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | 304/444 | 112 | 79.23 / 99.43 | 0 | — | 3241 | 0 | 0 | 1289.6 |
| fixed1 | 44/444 | 319 | 116.79 / 145.69 | 62 | — | 321 | 4 | 1 | 1289.6 |
| fixed2 | 13/444 | 332 | 327.92 / 947.91 | 63 | 19.88 | 0 | 0 | 2 | 1289.6 |
| native | 32/444 | 363 | 140.41 / 234.87 | 131 | 14.66 | 0 | 0 | 3 | 1289.7 |
| priority | 211/444 | 225 | 57.39 / 95.71 | 129 | 12.14 | 0 | 0 | 3 | 1289.6 |
| latency | 433/444 | 10 | 45.31 / 50.54 | 99 | 16.12 | 0 | 0 | 3 | 1289.6 |
| token | 308/444 | 86 | 82.66 / 117.79 | 0 | — | 3241 | 0 | 0 | 1289.6 |

## Lower offered load, 6 to 60 arrivals/s

The 1,200-document snapshot yielded 1,398 chunks. Its SHA-256 was `0cb9b950f8eb7c447700a1cf8547d4468f14c0ed0c924691a33c2532b1e099f3`. At only 84 arrivals, even one miss fails 99%. Both online-only baselines failed. In shared mode the two-call cap happened to hit all 84 deadlines with 214 vectors/s while the tuned cap missed two. A result above an already unstable baseline needs replication on a quiet machine. The token policy again withheld work. In cross mode the priority gate delivered 82/84 at 279 vectors/s, versus 70/84 at 337 vectors/s with native scheduling and 74/84 at 182 vectors/s with the selected one-call cap. There is no evidence here to promote it over native scheduling.

### Shared L6

Validation measured fixed1 at 29/38 on time and 94 vectors/s, fixed2 at 28/38 on time and 156 vectors/s, native at 38/38 on time and 300 vectors/s. The selected cap was **native**.

| Policy | On time | Refused | p95 / p99 ms | Vectors/s | Finish s | Open | Repeated | Peak calls | Driver MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | 69/84 | 4 | 77.33 / 98.78 | 0 | — | 1398 | 0 | 0 | 1223.3 |
| fixed1 | 62/84 | 6 | 84.2 / 129.07 | 114 | 11.56 | 0 | 0 | 1 | 1223.3 |
| fixed2 | 84/84 | 0 | 46.62 / 57.65 | 214 | 7.17 | 0 | 0 | 2 | 1223.3 |
| native | 82/84 | 0 | 48.66 / 66.9 | 283 | 5.06 | 0 | 0 | 3 | 1223.3 |
| priority | 77/84 | 0 | 70.94 / 88.22 | 202 | 6.28 | 0 | 0 | 3 | 1223.3 |
| latency | 66/84 | 8 | 103.36 / 120.68 | 42 | 8.7 | 0 | 0 | 3 | 1223.3 |
| token | 82/84 | 0 | 54.03 / 83.07 | 0 | — | 1398 | 0 | 0 | 1223.3 |

### L6 live and L3 backfill

Validation measured fixed1 at 24/38 on time and 114 vectors/s, fixed2 at 12/38 on time and 128 vectors/s, native at 21/38 on time and 284 vectors/s. The selected cap was **fixed1**.

| Policy | On time | Refused | p95 / p99 ms | Vectors/s | Finish s | Open | Repeated | Peak calls | Driver MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | 81/84 | 1 | 51.46 / 67.06 | 0 | — | 1398 | 0 | 0 | 1289.6 |
| fixed1 | 74/84 | 2 | 76.56 / 105.22 | 182 | 6.91 | 0 | 0 | 1 | 1289.6 |
| fixed2 | 47/84 | 3 | 101.68 / 118.66 | 275 | 4.97 | 0 | 0 | 2 | 1289.7 |
| native | 70/84 | 0 | 73.43 / 195.09 | 337 | 4.22 | 0 | 0 | 3 | 1289.7 |
| priority | 82/84 | 0 | 48.01 / 70.7 | 279 | 4.68 | 0 | 0 | 3 | 1289.6 |
| latency | 81/84 | 1 | 48.49 / 374.7 | 133 | 8.23 | 0 | 0 | 3 | 1289.6 |
| token | 84/84 | 0 | 15.23 / 29.79 | 0 | — | 1398 | 0 | 0 | 1289.6 |

## Decision and follow-up

**Defer the rebuild at these observed baselines.** Host load changed dramatically during these trials. A separate 80 ms attempt on the shared encoder delivered 213 of 329 live-only arrivals on time and was abandoned before the full comparison. No setting provides a reliable throughput guarantee. For another hardware or traffic mix, qualify the simplest static cap first. Keep token-aware admission experimental unless it commits more work at the same live objective.

The preceding tables used the full deadline as BentoML's internal target. The L3 scheduler was cold at the first background dispatch even though both encoders had completed device shape warmup. The follow-up below changes both the operating conditions and the scheduler setup, so its improvement cannot be attributed to calibration alone.

## Calibrated GPU comparison

A separate clean checkout repeated the smaller four-second workload with the lab VM stopped. The same 1,398 chunks and 84 live arrivals were used in each scored case. Both deployments selected a 57 ms internal target after independent round-trip calibration. Each scheduler was primed before scoring. The client objective stayed at 99% strictly before 60 ms. With this sample size all 84 requests must succeed. The priority gate stops new background calls while a live request is outstanding. It leaves native batching and already launched work untouched.

```sh
for mode in shared cross; do
  uv run --locked python -m backfill benchmark --device mps --mode "$mode" --native-ms auto --deadline-ms 60 --surge-rps 60 --seconds 4 --documents 1200 --seed 23
done
```

[Shared observations](shared.jsonl) · [Cross-model observations](cross.jsonl)

| Mode | Native ms | Policy | On time | Refused | p95 ms | p99 ms | Vectors/s | Finish s | Open | Repeated | Driver MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | 57 | online | 84/84 | 0 | 19.14 | 25.77 | 0.0 | — | 1398 | 0 | 1223.3 |
| shared | 57 | fixed1 (tuned) | 79/84 | 1 | 55.24 | 88.34 | 155.0 | 8.3006 | 0 | 0 | 1223.3 |
| shared | 57 | fixed2 | 84/84 | 0 | 28.96 | 39.8 | 304.0 | 4.5709 | 0 | 0 | 1223.3 |
| shared | 57 | native | 67/84 | 3 | 68.3 | 84.45 | 255.0 | 5.2818 | 0 | 0 | 1223.3 |
| shared | 57 | priority | 82/84 | 1 | 42.24 | 63.69 | 291.0 | 4.7532 | 0 | 0 | 1223.3 |
| shared | 57 | latency | 81/84 | 0 | 53.91 | 73.17 | 255.0 | 5.9436 | 0 | 0 | 1223.3 |
| shared | 57 | token | 83/84 | 0 | 38.08 | 63.66 | 69.0 | 22.9201 | 0 | 0 | 1223.3 |
| cross | 57 | online | 84/84 | 0 | 30.8 | 38.11 | 0.0 | — | 1398 | 0 | 1289.6 |
| cross | 57 | fixed1 | 84/84 | 0 | 47.94 | 54.63 | 271.0 | 5.2898 | 0 | 0 | 1289.6 |
| cross | 57 | fixed2 (tuned) | 76/84 | 2 | 62.37 | 87.02 | 349.5 | 3.8647 | 0 | 0 | 1289.7 |
| cross | 57 | native | 71/84 | 1 | 82.25 | 125.48 | 349.5 | 3.2706 | 0 | 0 | 1289.7 |
| cross | 57 | priority | 84/84 | 0 | 34.56 | 41.49 | 349.5 | 3.7473 | 0 | 0 | 1289.6 |
| cross | 57 | latency | 81/84 | 2 | 41.78 | 411.4 | 209.0 | 5.909 | 0 | 0 | 1289.7 |
| cross | 57 | token | 84/84 | 0 | 14.17 | 23.55 | 0.0 | — | 1398 | 0 | 1289.6 |

The tuned labels identify static caps chosen using the separate validation trace. In shared mode, one call led validation but missed five deadlines on the scored trace. In cross mode, no static cap passed validation. The highest-ranked two-call cap missed eight deadlines on the scored trace. An automated promotion from these validation traces would have been unsafe.

Among policies completing work at the live objective, two calls succeeded in shared mode. One call and the priority gate succeeded in cross mode. The gate finished 1,398 chunks in 3.75 seconds, versus 5.29 seconds for the one-call cap. The native three-call feed finished sooner but missed 13 deadlines. The token policy made no progress in the cross-model trial. Latency feedback missed the target in both. These comparisons were inspected after scoring. Repeat on longer independent traces before adopting any setting. No automatic policy selection is applied to an operational run.

## Interruption and safety checks

Run `uv run --locked python -m backfill demo --device mps --mode shared` and repeat with `--mode cross`. The two pause experiments use the token controller. The crash experiment fixes concurrency at one to isolate recovery.

| Check | Shared L6 | Separate L6 and L3 |
|---|---:|---:|
| Model bytes resident | 90,856,960 | 160,420,352 |
| Attempts with telemetry delayed by 140 ms | 0 | 0 |
| Attempts with a 64 MiB competing MPS allocation | 0 | 0 |
| Committed chunks before kill | 4 | 4 |
| Chunks executing at SIGKILL | 4 | 4 |
| Device computations beyond the final row count | 4 | 4 |
| Completed documents / chunks | 120 / 138 | 120 / 138 |
| Resume to completion | 0.6734 s | 0.5602 s |

For the memory test, the driver had 16 MiB of headroom above the configured reserves before the 64 MiB tensor was allocated and synchronized. This exercises a controlled budget boundary without exhausting physical memory. The server retained both model instances throughout the cross-model trial. Neither drill measured contention from another GPU process.

The CPU integration run also recovered 138 chunks across 120 documents, with four repeated computations. The following checks ran locally.

- `bash ci/verify.sh` built a fresh locked environment and ran Black, Flake8, mypy, 14 tests, nine isolated mutations and the CPU failure drill. Each mutation produced an assertion failure. Changes disabled malformed telemetry rejection, stale sample rejection, memory checks, endpoint occupancy accounting, missed-deadline handling, snapshot identity, stale write protection, model separation and the padding mask.
- Independent CPU BertModel reference passes covered short, intermediate and 128-token inputs for both snapshots. Maximum absolute error was below 0.0000002 on both CPU and MPS. A second implementation used unpadded PyTorch TransformerEncoderLayer passes on nine rows per model, including padding boundaries and 128 tokens. Maximum absolute error against the unpadded reference was below 0.00000023 across CPU and MPS. The reference library is excluded from the runtime. Integration tests freeze selected reference coordinates and check padding invariance.
- Trivy scanned the resolved runtime dependencies in `uv.lock` with zero reported vulnerabilities at measurement time. The scan is time-dependent.

One run per setting on a shared machine cannot establish sustained throughput, tight latency bounds or an advantage across accelerators. Host memory pressure and concurrent processes changed across runs. A local virtual machine restarted near the end of the lower-rate cross-model run. Treat the initial four comparisons and the calibrated follow-up as illustrative. Lower offered load also used a smaller snapshot and a different policy order. Avoid attributing the difference between trials to the controller alone.
