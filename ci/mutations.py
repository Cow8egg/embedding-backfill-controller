"""Break a single invariant per private copy. Require assertion failures, never import errors."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

CASES = (
    (
        "control",
        "if not valid_metrics(sample):",
        "if False:",
        "control.Admission.test_invalid_telemetry",
    ),
    (
        "control",
        'if not 0 <= now - sample["at"] <= TTL:',
        "if False:",
        "control.Admission.test_stale",
    ),
    (
        "control",
        'if not sample["resident"] or not sample["headroom"]:',
        "if False:",
        "control.Admission.test_memory",
    ),
    (
        "control",
        'max(active, sample["busy"]) >= self.limit',
        "active >= self.limit",
        "control.Admission.test_inflight",
    ),
    (
        "control",
        'if sample["p95_ms"] >= 0.8 * deadline or sample["misses"]:',
        'if sample["p95_ms"] >= 0.8 * deadline:',
        "control.Admission.test_pressure_and_recovery",
    ),
    (
        "store",
        "if saved != identity:",
        "if False:",
        "collection.Collection.test_snapshot",
    ),
    (
        "store",
        "WHERE seq=? AND vector IS NULL",
        "WHERE seq=?",
        "collection.Collection.test_atomic",
    ),
    (
        "server",
        'self.live if mode == "shared" else Encoder(models, L3, device)',
        "self.live",
        "endpoint.Inference.test_both_modes",
    ),
    (
        "models",
        "attn_mask=valid[:, None, None, :]",
        "attn_mask=None",
        "endpoint.Inference.test_reference",
    ),
)


def main() -> None:
    """Fail if a targeted test survives its mutation or the mutation no longer applies."""
    os.environ.setdefault("BACKFILL_MODELS", str(Path(".lab/models").resolve()))
    for module, old, new, test in CASES:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("tests", "backfill"):
                shutil.copytree(
                    name, root / name, ignore=shutil.ignore_patterns("__pycache__")
                )
            path = root / "backfill" / f"{module}.py"
            code = path.read_text()
            if code.count(old) != 1:
                raise RuntimeError(f"Stale mutation in {module}")
            path.write_text(code.replace(old, new))
            result = subprocess.run(
                [sys.executable, "-m", "unittest", f"tests.test_{test}"],
                cwd=d,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode != 1 or "FAILED (failures=" not in result.stderr:
                raise RuntimeError(f"Mutation escaped or test errored: {test}")
            print(f"Detected {test}")


if __name__ == "__main__":
    main()
