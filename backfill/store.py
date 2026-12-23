"""An immutable local collection per destination. No implicit cutover."""

import fcntl
import json
import math
import os
import stat
import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .models import digest, PINS, prepare

CHUNKING = "wordpiece126-cls-sep-mean-l2-v1"
SCHEMA = """
CREATE TABLE IF NOT EXISTS identity(source, revision, model, tokenizer, chunking);
CREATE TABLE IF NOT EXISTS parts(
    seq INTEGER PRIMARY KEY, doc TEXT NOT NULL, part INTEGER NOT NULL,
    tokens TEXT NOT NULL, attempts INTEGER DEFAULT 0, vector BLOB,
    UNIQUE(doc,part), CHECK(vector IS NULL OR length(vector)=1536));
CREATE INDEX IF NOT EXISTS remaining ON parts(seq) WHERE vector IS NULL;
CREATE VIEW IF NOT EXISTS completed AS SELECT doc, count(*) AS chunks FROM parts
    GROUP BY doc HAVING count(*)=count(vector);
"""
Row = tuple[int, list[int]]


@contextmanager
def collection(destination: Path) -> Iterator[sqlite3.Connection]:
    """Fail fast on competing workers, retaining SQLite crash recovery."""
    if destination.parent.stat().st_mode & 0o077:
        raise ValueError("Create a private collection directory with mode 700")
    if destination.is_symlink():
        raise ValueError("Destination must not be a symlink")
    if destination.exists():
        info = destination.stat()
        if info.st_mode & 0o077 or info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected an unshared private file (mode 600)")
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    # flock on the database itself conflicts with SQLite locking on macOS.
    with os.fdopen(os.open(str(destination) + ".lock", flags, 0o600), "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.close(os.open(destination, flags, 0o600))
        db = sqlite3.connect(destination)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(SCHEMA)
            yield db
        finally:
            db.close()


def ingest(
    db: sqlite3.Connection, manifest: Path, revision: str, models: Path, model: str
) -> None:
    """Stream JSONL once into a sealed snapshot. A failed import exposes no rows."""
    tokenizer = prepare(models, model)
    identity = digest(manifest), revision, PINS[model][1], PINS[model][2], CHUNKING
    saved = db.execute("SELECT * FROM identity").fetchone()
    if saved:
        if saved != identity:
            raise ValueError("Snapshot changed. Choose a new destination.")
        return
    with db, manifest.open("rb") as lines:
        import hashlib

        streamed = hashlib.sha256()
        db.execute("INSERT INTO identity VALUES(?,?,?,?,?)", identity)
        for index, line in enumerate(iter(lambda: lines.readline(65537), b""), 1):
            streamed.update(line)
            if len(line) > 65536:
                raise ValueError(f"Line {index} exceeds 64 KiB")
            try:
                entry = json.loads(line.decode())
                key, value = entry["id"], entry["text"]
                if not isinstance(key, str) or not key.strip() or len(key) > 256:
                    raise ValueError()
                if not isinstance(value, str):
                    raise ValueError()
                tokens = tokenizer.encode(value, add_special_tokens=False).ids
                if not tokens:
                    raise ValueError()
            except (TypeError, KeyError, ValueError):
                raise ValueError(f"Invalid record on line {index}") from None
            for offset in range(0, len(tokens), 126):
                ids = [101, *tokens[offset : offset + 126], 102]
                db.execute(
                    "INSERT INTO parts(doc,part,tokens) VALUES(?,?,?)",
                    (key, offset // 126, json.dumps(ids)),
                )
        if not db.execute("SELECT 1 FROM parts LIMIT 1").fetchone():
            raise ValueError("Empty manifest")
        if streamed.hexdigest() != identity[0] or digest(manifest) != identity[0]:
            raise ValueError("Manifest changed during import")


def pending(db: sqlite3.Connection, busy: set[int]) -> list[Row]:
    """Read one bounded window without starving rows skipped by a previous batch."""
    rows = db.execute(
        "SELECT seq,tokens FROM parts WHERE vector IS NULL ORDER BY seq LIMIT 32"
    )
    return [(seq, json.loads(data)) for seq, data in rows if seq not in busy]


def finish(
    db: sqlite3.Connection, batch: list[Row], vectors: list[list[float]]
) -> None:
    """Commit a complete result atomically. Reject malformed or repeated writes."""
    with db:
        for (seq, _), vector in zip(batch, vectors, strict=True):
            if len(vector) != 384 or not math.isclose(
                math.hypot(*vector), 1, abs_tol=1e-4
            ):
                raise ValueError("Invalid embedding")
            count = db.execute(
                "UPDATE parts SET vector=? WHERE seq=? AND vector IS NULL",
                (struct.pack("<384f", *vector), seq),
            ).rowcount
            if count != 1:
                raise ValueError("Stale result")


def progress(db: sqlite3.Connection) -> dict[str, int]:
    """Report durable vectors, open chunks and dispatch attempts since import."""
    done, n, tries = db.execute(
        "SELECT count(vector),count(*),sum(attempts) FROM parts"
    ).fetchone()
    return dict(vectors=done, remaining=n - done, attempts=tries or 0)
