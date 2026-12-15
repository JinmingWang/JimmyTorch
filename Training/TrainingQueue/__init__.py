"""Persistent, single-machine training queue. No dashboard or PyTorch dependency."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

from . import calls
from .storage import ACTIVE, Conflict, initialize, reconcile, transaction


class TrainingQueue:
    def __init__(self, runs_root="Runs"):
        self.folder = Path(runs_root).resolve() / ".queue"
        initialize(self.folder)

    def register(self, train):
        """Expose an importable train function to the local dashboard."""
        spec = calls.describe(train)
        with transaction(self.folder) as db:
            db.execute("INSERT OR IGNORE INTO entries VALUES(?,?)", (spec["id"], calls.dumps(spec)))
        return spec["id"]

    def add(self, train, /, **kwargs):
        """Append a call and return immediately with its stable ID."""
        return self._change("add", spec=calls.describe(train, kwargs), kwargs=kwargs)

    def add_experiment(self, template=None, **kwargs):
        """Queue an Experiment from the current project, optionally overriding a named template."""
        from . import catalog, templates
        from .experiment import bind_experiment
        from ..ExperimentManager.constants import DEFAULT_SERVER_PORT

        project = Path.cwd()
        spec = catalog.describe(project, DEFAULT_SERVER_PORT)
        if not spec:
            raise ValueError("No supported Experiment found in the current project")
        base = templates.experiment(project, template, spec) if template is not None else {}
        args = bind_experiment(spec, kwargs, base)
        return self._change("add", spec=spec, kwargs=args)

    def move(self, job, index):
        """Move a pending job to a zero-based position among pending jobs."""
        self._change("move", job=job, index=index)

    def update(self, job, /, **kwargs):
        self._change("update", job=job, kwargs=kwargs)

    def remove(self, job):
        self._change("remove", job=job)

    def pause(self):
        self._change("pause")

    def resume(self):
        self._change("resume")

    def stop(self, job):
        """Ask the owning worker to interrupt this job and pause dispatch."""
        self._change("stop", job=job)

    def _change(self, action, *, job=None, index=None, spec=None, entry=None, kwargs=None, expected=None):
        """Apply one edit to the latest queue, or the exact revision shown in the GUI."""
        with transaction(self.folder, expected) as db:
            alive = reconcile(db, self.folder)
            if action in ("add", "duplicate"):
                job = _append(db, spec, entry, kwargs, job if action == "duplicate" else None)
            elif action in ("move", "update", "remove"):
                _edit(db, action, job, index, kwargs, browser=expected is not None)
            elif action == "stop":
                if not alive or not db.execute("UPDATE jobs SET status='stopping' "
                                               "WHERE id=? AND status='running'", (job,)).rowcount:
                    raise Conflict("This job is no longer running under the queue worker")
                db.execute("UPDATE state SET paused=1")
            elif action in ("pause", "resume"):
                active = db.execute(f"SELECT status FROM jobs WHERE {ACTIVE}").fetchone()
                if action == "resume" and active and (not alive or active[0] == "stopping"):
                    raise Conflict("Wait for the active process to exit before resuming")
                db.execute("UPDATE state SET paused=?,waiting=NULL", (action == "pause",))
            else:
                raise ValueError("Unknown queue operation")
            launch = (action in ("add", "duplicate", "resume") and not alive
                      and not db.execute("SELECT paused FROM state").fetchone()[0])
        if launch:
            self._launch()
        return job

    def _launch(self):
        flags = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
                 if os.name == "nt" else {"start_new_session": True})
        with (self.folder / "worker.log").open("ab") as log:
            worker = subprocess.Popen([sys.executable, "-I", "-u", str(Path(__file__).with_name("worker.py")),
                                       str(self.folder)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=log, cwd=self.folder, **flags)
        threading.Thread(target=worker.wait, daemon=True).start()
        # Wait only for lock election. A fast submission loop must not create
        # one candidate worker per job before the first Python process starts.
        with worker.stdout:
            if worker.stdout.readline().strip() != b"ready":
                raise RuntimeError(f"Queue saved. Check {self.folder / 'worker.log'} and call resume().")

    def _records(self, db, *, history=False, job=None):
        if job is not None:
            rows = db.execute("SELECT * FROM jobs WHERE id=?", (job,))
        elif history:
            rows = db.execute("SELECT * FROM jobs WHERE finished_at IS NOT NULL ORDER BY finished_at DESC")
        else:
            rows = db.execute("SELECT * FROM jobs WHERE finished_at IS NULL ORDER BY status='pending',position")
        entries = {}
        for row in rows:
            key = row["entry"]
            if key not in entries:
                entries[key] = calls.loads(db.execute("SELECT spec FROM entries WHERE id=?", (key,)).fetchone()[0])
            spec = entries[key]
            record = dict(row)
            record.pop("position")
            record.update(function=spec["module"] + "." + spec["function"], cwd=spec["cwd"],
                          python=spec["python"], kwargs=calls.loads(row["kwargs"]),
                          log_path=str(self.folder / (row["id"] + ".log")))
            yield record

    def jobs(self):
        with transaction(self.folder) as db:
            reconcile(db, self.folder)
            return list(self._records(db))

    def history(self):
        with transaction(self.folder) as db:
            reconcile(db, self.folder)
            return list(self._records(db, history=True))

    def _snapshot(self):
        with transaction(self.folder) as db:
            alive = reconcile(db, self.folder)
            state = db.execute("SELECT * FROM state").fetchone()
            entries = [calls.loads(row[0]) for row in db.execute("SELECT spec FROM entries ORDER BY rowid DESC")]
            # A failed launch may have no experiment record at all. Surface
            # only the diagnostic, never a second list of finished experiments.
            failure = db.execute("SELECT id,error FROM jobs WHERE status='failed' AND run_dir IS NULL "
                                 "AND finished_at=(SELECT MAX(finished_at) FROM jobs)").fetchone()
            return dict(revision=state["revision"] + bool(db.total_changes), paused=bool(state["paused"]),
                        worker=alive, waiting=state["waiting"], jobs=list(self._records(db)),
                        failure=dict(failure) if failure else None,
                        entries=[calls.public_entry(e) for e in entries])

    def __str__(self):
        snapshot = self._snapshot()
        status = "idle"
        if snapshot["jobs"]:
            status = "active" if snapshot["worker"] else "worker offline"
        if snapshot["paused"]:
            status = "paused"
        lines = [f"Training queue ({status})  {self.folder.parent}"]
        if snapshot["waiting"]:
            lines.append(snapshot["waiting"])
        for job in snapshot["jobs"]:
            name = job["kwargs"].get("run_name") or job["kwargs"].get("dir_name") or ""
            lines.append(f"{job['id']}  {job['status']:9}  {job['function']}  {name}".rstrip())
        return "\n".join(lines)


def _append(db, spec, entry, changes, source):
    previous = None
    if source is not None:
        row = db.execute("SELECT entry,kwargs FROM jobs WHERE id=?", (source,)).fetchone()
        if not row:
            raise Conflict("Original job no longer exists")
        entry, previous = row["entry"], calls.loads(row["kwargs"])
    # Dashboard calls always identify an entry, even when freshly discovered.
    browser = entry is not None
    if spec is None:
        row = db.execute("SELECT spec FROM entries WHERE id=?", (entry,)).fetchone()
        if not row:
            raise ValueError("Choose a registered training function")
        spec = calls.loads(row[0])
    else:
        db.execute("INSERT OR IGNORE INTO entries VALUES(?,?)", (spec["id"], calls.dumps(spec)))
    args = calls.bind(spec, changes, previous, browser=browser)
    job = uuid.uuid4().hex
    db.execute("INSERT INTO jobs(id,entry,kwargs,position,status,created_at) "
               "SELECT ?,?,?,COALESCE(MAX(position),-1)+1,'pending',? FROM jobs WHERE status='pending'",
               (job, spec["id"], calls.dumps(args), time.time()))
    return job


def _edit(db, action, job, index, changes, *, browser):
    row = db.execute("SELECT kwargs,spec FROM jobs JOIN entries ON jobs.entry=entries.id "
                     "WHERE jobs.id=? AND status='pending'", (job,)).fetchone()
    if row is None:
        raise Conflict("Only pending jobs can be changed")
    if action == "remove":
        db.execute("DELETE FROM jobs WHERE id=?", (job,))
    elif action == "update":
        args = calls.bind(calls.loads(row["spec"]), changes, calls.loads(row["kwargs"]), browser=browser)
        db.execute("UPDATE jobs SET kwargs=? WHERE id=?", (calls.dumps(args), job))
    else:
        ids = [r[0] for r in db.execute("SELECT id FROM jobs WHERE status='pending' ORDER BY position")]
        if type(index) is not int or not 0 <= index < len(ids):
            raise ValueError("Index must be a position in the pending queue")
        ids.remove(job)
        ids.insert(index, job)
        db.executemany("UPDATE jobs SET position=? WHERE id=?", enumerate(ids))
