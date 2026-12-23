"""Exercise the sealed snapshot and vector destination with real tokenizers."""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from backfill.models import L3, L6
from backfill.store import collection, ingest, finish, pending, progress

MODELS = Path(os.environ.get("BACKFILL_MODELS", ".lab/models"))


class Collection(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.source = Path(scratch.name) / "manifest"
        self.dest = Path(scratch.name) / "dest.sqlite"
        self.source.write_text(json.dumps(dict(id="a", text="cloud " * 127)) + "\n")

    def test_lock(self) -> None:
        with collection(self.dest):
            self.assertFalse(self.dest.stat().st_mode & 0o077)
            with self.assertRaises(BlockingIOError), collection(self.dest):
                self.fail("Concurrent writer")
        self.dest.chmod(0o644)
        with self.assertRaises(ValueError), collection(self.dest):
            self.fail("World-readable collection")

    def test_snapshot(self) -> None:
        with collection(self.dest) as db:
            ingest(db, self.source, "r1", MODELS, L6)
            self.assertEqual([len(x) for _, x in pending(db, set())], [128, 3])
            for revision, model in [("r2", L6), ("r1", L3)]:
                with self.assertRaises(ValueError):
                    ingest(db, self.source, revision, MODELS, model)
            self.source.write_text("")
            with self.assertRaises(ValueError):
                ingest(db, self.source, "r1", MODELS, L6)

    def test_rollback(self) -> None:
        with collection(self.dest) as db:
            initial = self.source.read_text()
            for extra in (initial, "{}", "x" * 65537):
                self.source.write_text(initial + extra)
                with self.assertRaises((ValueError, sqlite3.IntegrityError)):
                    ingest(db, self.source, "r1", MODELS, L6)
                self.assertEqual(progress(db)["remaining"], 0)
                self.assertIsNone(db.execute("SELECT * FROM identity").fetchone())

    def test_atomic(self) -> None:
        with collection(self.dest) as db:
            ingest(db, self.source, "r1", MODELS, L6)
            rows = pending(db, set())
            unit = [1.0] + [0.0] * 383
            for vectors in ([unit], [unit, [float("nan")] * 384], [unit, [0.0]]):
                with self.assertRaises(ValueError):
                    finish(db, rows, vectors)
                self.assertEqual(progress(db)["vectors"], 0)
            finish(db, rows[:1], [unit])
            self.assertIsNone(db.execute("SELECT * FROM completed").fetchone())
            with self.assertRaises(ValueError):
                finish(db, rows[:1], [unit])
        with collection(self.dest) as db:
            ingest(db, self.source, "r1", MODELS, L6)
            self.assertEqual(pending(db, set()), rows[1:])
            finish(db, rows[1:], [unit])
            self.assertEqual(
                db.execute("SELECT * FROM completed").fetchall(), [("a", 2)]
            )
