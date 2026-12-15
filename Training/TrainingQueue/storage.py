"""Short transactions shared by Python, the dashboard and a detached worker."""
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import time

from .._locks import locked

ACTIVE = "status IN ('running','stopping')"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS state (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    revision INTEGER NOT NULL DEFAULT 0,
    paused INTEGER NOT NULL DEFAULT 0,
    waiting TEXT
);
INSERT OR IGNORE INTO state(singleton) VALUES(1);
CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, spec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, entry TEXT NOT NULL REFERENCES entries(id),
    kwargs TEXT NOT NULL, position INTEGER NOT NULL, status TEXT NOT NULL,
    created_at REAL NOT NULL, started_at REAL, finished_at REAL,
    run_dir TEXT, exit_code INTEGER, error TEXT
);
CREATE INDEX IF NOT EXISTS job_order ON jobs(status,position);
CREATE INDEX IF NOT EXISTS job_finished ON jobs(finished_at);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON jobs((1)) WHERE status IN ('running','stopping');
"""


class Conflict(RuntimeError):
    """An edit no longer applies to the displayed queue."""


def initialize(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "queue.sqlite", timeout=10)) as db:
        db.executescript(_SCHEMA)


@contextmanager
def transaction(folder, expected=None, *, changed=False):
    with closing(sqlite3.connect(folder / "queue.sqlite", timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        if expected is not None and db.execute("SELECT revision FROM state").fetchone()[0] != expected:
            raise Conflict("Queue changed. Review the latest order and try again.")
        yield db
        if changed or db.total_changes:
            db.execute("UPDATE state SET revision=revision+1")


def reconcile(db, folder):
    """A surviving child keeps its own lock even when its supervisor dies."""
    alive = locked(folder / "worker.lock")
    if not alive and db.execute(f"SELECT 1 FROM jobs WHERE {ACTIVE}").fetchone():
        if locked(folder / "child.lock"):
            db.execute("UPDATE state SET paused=1,waiting='Worker lost. Waiting for the training process to exit.' "
                       "WHERE paused=0 OR waiting IS NULL")
        else:
            db.execute(f"UPDATE jobs SET status='interrupted',finished_at=?,error=? WHERE {ACTIVE}",
                       (time.time(), "Worker disappeared. Check the log and outputs before resuming."))
            db.execute("UPDATE state SET paused=1,waiting='Training interrupted. Review the log before resuming.'")
    return alive


def attach_run(folder, job, run_dir):
    with transaction(Path(folder)) as db:
        db.execute(f"UPDATE jobs SET run_dir=? WHERE id=? AND {ACTIVE}", (str(Path(run_dir).resolve()), job))
