# Operator guide

## Build a new collection

Run `fetch` as shown in the [quick start](../README.md). Two private paths are needed, one for the HTTP socket and one for the versioned SQLite collection. They may share a directory on the same host. The server starts with a 2 GiB admission budget.

In the first terminal, start an isolated CPU service for this example. The example allows a 500 ms interactive deadline. Set a deadline that represents the real workload when evaluating a deployment.

```sh
mkdir -m 700 .lab/example
uv run --locked python -m backfill serve --socket .lab/example/inference --mode cross --deadline-ms 500
```

Wait for `Ready`. In a second terminal at the same checkout, prepare a snapshot, measure live latency and dispatch the worker.

```sh
set -eu
printf '%s\n' '{"id":"doc-1","text":"Build a queue with a deadline."}' > .lab/example/source.jsonl
p95=$(uv run --locked python -m backfill baseline --socket .lab/example/inference --surge-rps 60)
uv run --locked python -m backfill run --socket .lab/example/inference --mode cross \
  --source .lab/example/source.jsonl --revision v1 --destination .lab/example/v1.sqlite \
  --baseline-ms "$p95" --policy fixed1 --cap 1
```

The baseline command generates a three-second open-loop probe from 6 to 60 arrivals per second with the above settings. Use only on an isolated endpoint. It refuses overlapping backfill or a live-only on-time rate below 99%. The result is a p95 in milliseconds. On an existing service, supply an independently measured online-only p95 from representative traffic.

Choose a policy explicitly. This example uses a one-call cap on an isolated CPU service. Change the cap only after measuring the intended workload. The final record should show one vector and zero remaining chunks. Repeating the worker with identical inputs leaves the attempt count unchanged. Stop the service with Ctrl-C. A crash can leave a stale socket. Check for an active listener and pick a fresh socket path if necessary. After inspection the example directory can be removed as a unit. Never remove an active lock, journal or WAL file.

## Data contract

- UTF-8 JSON Lines. Each record requires a unique, nonempty string `id` up to 256 characters and a nonempty string `text`. Each line, including its delimiter, must fit in 64 KiB. Invalid input rolls back the import.
- The worker verifies pinned weights, configuration and tokenizer bytes. It streams the manifest into SQLite in one transaction. It compares the sealed manifest hash, the bytes actually parsed and a final hash. Input must remain immutable. A document becomes one or more non-overlapping chunks of 126 WordPieces between CLS and SEP. No content is silently truncated.
- Collection identity includes source SHA-256, revision, model and tokenizer digests, and the chunking/pooling version. New revisions, deleted records or changed models require new files. No updates, tombstones, alias changes or automatic promotions are implemented.
- `parts` contains document ID, zero-based chunk ordinal, token IDs, attempt count and one nullable 384-element little-endian float32 vector. The encoder mean-pools valid tokens then L2 normalizes. The `completed` view lists only fully materialized documents. Check `SELECT count(*) FROM parts WHERE vector IS NULL` before an independent cutover. Keep the query encoder matched to the collection. Equal vector dimensions do not make different models compatible.
- Only a single writer may own a destination. A private sidecar flock avoids conflicts with SQLite's native locks. WAL plus full synchronization protects committed batches. After an interruption uncommitted chunks return to the pending set. Attempts include retries and declined calls. Only endpoint counters can establish actual duplicate computation.
- Ensure disk space for source token IDs, 1,536 bytes per vector, indexes and transaction journals. Keep an immutable backup of the manifest. Use SQLite's backup interface or close the database before copying it.

## Admission

BentoML's internal latency target includes its service estimate. The default uses the client deadline. For `serve` or `benchmark`, `--native-ms auto` first primes the live scheduler with 24 requests, then collects 32 additional live responses. Subtract the endpoint queue and service durations from each client round trip. Reserve the larger of that residual p95 and 5% of the deadline, rounded up to whole milliseconds. Freeze the remaining positive budget across all lanes and scored policies. Pass an integer to specify the target directly. Both explicit modes prime every resident dispatcher with 24 calls before serving or scoring. Keep the socket private during calibration. A single-process calibration cannot account for external network latency.

The server runs the pinned [BentoML CorkDispatcher](https://github.com/bentoml/BentoML/blob/v1.4.40/src/bentoml/_internal/marshal/dispatcher.py) in each lane. This internal interface is version-sensitive. It adaptively groups up to eight HTTP calls per forward pass, admits one pass per lane and may reject requests whose estimated latency exceeds the deadline. The server caps outstanding live calls at 64 and background calls at three, each with at most four chunks. It copies results to CPU before releasing device reservations.

All modes enforce bounded calls, residency, memory and telemetry checks. An observation older than 100 ms, including transport time, closes admission. The endpoint checks the timestamp again on arrival. The monotonic clock is shared by processes on one host. The worker polls about every 20 ms while making progress. Missing responses pause admission. A server restart requires draining or restarting the worker. No distributed clock or replica coordination is assumed.

| Setting | Behavior |
|---|---|
| `run --policy fixed1` or `fixed2` | Fixed maximum outstanding requests. Comparison policies ignore live latency. |
| `run --policy native --cap 3` | Feed the native adaptive scheduler up to the server ceiling. |
| `serve --priority` | Additional server gate rejects new background calls while live requests are pending. It cannot reorder accepted work. |
| `run --policy latency` | Stop on a deadline miss, live rejection or p95 at 80% of deadline. |
| `run --policy token` | Also pause at queue p95 or oldest unfinished request age of one quarter deadline. Price proposed batches using padded token volume. |

Missing, malformed or non-finite telemetry stops admission. Both feedback modes use a trailing 350 ms window. After a stop they wait at least 150 ms, then restore one slot every 200 ms to the configured ceiling. Service estimates rise immediately and smooth decreases. A bucket unused for one second reverts to the baseline-derived estimate. The token policy shrinks a batch until its estimated service, multiplied by outstanding concurrency including the new call, fits 70% of remaining slack. Slack deducts the larger of measured p95 and the baseline plus the observed queue delay. This heuristic can be conservative because latency already includes queueing.

If progress stalls, the worker prints delayed status with an unknown ETA, then exits after `--stall` seconds without a commit (default 15). An active ETA extrapolates committed throughput. Retryable 429 and 503 responses leave rows pending. Transport failures with uncertain dispatch outcome leave the collection resumable. Timeouts bound metrics calls to 250 ms and inference calls to five seconds.

## Endpoint and trust boundary

`POST /live` takes a JSON object with `text` and returns one vector in `vectors`, a model digest, queue time and service time. `POST /backfill` takes token rows in `ids`, a model digest in `digest` and the timestamp `at` from `GET /metrics`. Metrics include live misses, queue and latency p95, oldest unfinished request age, accepted and running work, resident weights, device allocation and the memory budget.

- Run only in trusted private directories. Use mode 700 for socket and collection parents and mode 600 for existing database files. The process sets umask 077. Local processes able to reach the socket can submit requests. No remote authentication layer is provided.
- Treat token IDs as reversible source data. The database, WAL and manifest are sensitive. Protect them with filesystem permissions and volume encryption. Status records omit source text and raw vectors. The worker never sends documents outside the local socket.
- Setup contacts the Python package indexes and Hugging Face. `fetch` pins two [L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) and [L3](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc) snapshots. Only safetensors, model configuration and tokenizer JSON are read. Runtime inference is local.
- In MPS mode the effective budget is the lower of `--budget-mib` and 80% of the device's recommended working set. Startup checks projected residency. Admission checks current process driver allocation plus 256 MiB for live work and 128 MiB per outstanding background call including the proposed one. These engineering reserves provide no physical partitioning. Cached buffers count toward driver allocation. Other processes, host swapping and transient peaks between observations remain unmeasured. CPU mode accounts only for weights. Neither mode guarantees out-of-memory prevention.

Use `python -m backfill COMMAND --help` in the locked environment. Exit 0 indicates command completion, 1 indicates an operational error or deliberate delay, 2 indicates invalid arguments and 130 indicates keyboard interruption. Benchmark rows are measurements. Check the baseline and remaining work before interpreting a successful benchmark exit.
