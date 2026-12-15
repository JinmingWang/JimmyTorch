"""Detached supervisor and fresh-interpreter entry point. No HTTP service required."""
from __future__ import annotations

from contextlib import ExitStack
import importlib
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

if __name__ == "__main__":
    # Start from this checkout even when the submitting process is gone.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "Training.TrainingQueue"

from .._locks import exclusive_file, locked
from .calls import FILE_ENTRY, loads
from .storage import reconcile, transaction


def _execute(folder, job):
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # Never run a stale child if the supervisor died between claim and spawn.
    with exclusive_file(folder / "child.lock"):
        with transaction(folder) as db:
            row = db.execute("SELECT spec,kwargs FROM jobs JOIN entries ON jobs.entry=entries.id "
                             "WHERE jobs.id=? AND status='running'", (job,)).fetchone()
        if not row:
            return
        spec = loads(row["spec"])
        sys.path[:2] = [spec["root"], spec["cwd"]]
        sys.argv = [spec["source"]]
        os.environ.update(JIMMYTORCH_QUEUE_JOB=job, JIMMYTORCH_QUEUE_FOLDER=str(folder))
        if os.name == "nt":
            # A detached Windows process has no console for CTRL_C_EVENT.
            import threading
            import _thread
            def check_stop():
                while not _stopping(folder, job):
                    time.sleep(0.25)
                _thread.interrupt_main()
            threading.Thread(target=check_stop, daemon=True).start()
        # Load the exact file, including names like "baseline.v2.py". Explicit
        # Python registrations still need normal package import semantics.
        if spec["id"].startswith(FILE_ENTRY):
            source = Path(spec["source"])
            if source.is_symlink() or source.parent != Path(spec["cwd"]):
                raise ImportError(f"Training file moved outside the project: {source}")
            name = source.stem if source.stem.isidentifier() and source.stem not in sys.modules else "_queue_training"
            module_spec = importlib.util.spec_from_file_location(name, source)
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[name] = module
            module_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(spec["module"])
        if Path(module.__file__).resolve() != Path(spec["source"]):
            raise ImportError(f"Expected {spec['source']}, found {module.__file__}")
        target = getattr(module, spec["function"])
        args = loads(row["kwargs"])
        if "experiment" in spec:
            from .experiment import start
            start(target, spec, args)
        else:
            target(**args)


def _stopping(folder, job):
    with transaction(folder) as db:
        return db.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()[0] == "stopping"


def _run(folder, job, spec):
    env = os.environ.copy()
    for key, value in spec["env"].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    log = folder / (job + ".log")
    process = None
    code = None
    error = None
    try:
        with log.open("xb") as output:
            process = subprocess.Popen([spec["python"], "-u", str(Path(__file__).resolve()), str(folder), job],
                                       cwd=spec["cwd"], env=env, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT)
            sent = False
            while process.poll() is None:
                if os.name != "nt" and not sent and _stopping(folder, job):
                    process.send_signal(signal.SIGINT)
                    sent = True
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
            code = process.returncode
        if code:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                tail = stream.read().decode(errors="replace").strip().splitlines()
            error = f"Exit {code}" + (f" · {tail[-1][:500]}" if tail else "")
    except OSError as exc:
        # Losing supervision is different from a failed launch. Leave an active
        # claim for recovery if the child could still be using the device.
        if process is not None and process.poll() is None:
            raise
        error = str(exc)
        traceback.print_exc(file=sys.stderr)
        if process is None and log.is_file() and not log.is_symlink():
            with log.open("a", encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
    with transaction(folder) as db:
        db.execute("UPDATE jobs SET status=CASE WHEN status='stopping' THEN 'stopped' ELSE ? END,"
                   "finished_at=?,exit_code=?,error=CASE WHEN status='stopping' THEN NULL ELSE ? END WHERE id=?",
                   ("failed" if error else "done", time.time(), code, error, job))


def _writer_active(root):
    # The logger holds these locks through evaluation and post-training profiling.
    # Inspect the stable sibling locks, without opening historical run databases.
    for parent, dirs, files in os.walk(root):
        if ".monitor-locks" in dirs:
            locks = Path(parent) / ".monitor-locks"
            if any(locked(path) for path in locks.iterdir() if path.is_file()):
                return True
        # Custom output bases can have a different depth. Skip archives and
        # everything beneath a run database, including large artifact trees.
        dirs[:] = [] if "status_and_log.sqlite" in files else [d for d in dirs if not d.startswith(".")]
    return False


def _work(folder):
    with ExitStack() as owner:
        with transaction(folder) as db:
            elected = not reconcile(db, folder)
            if elected:
                owner.enter_context(exclusive_file(folder / "worker.lock"))
        try:
            print("ready", flush=True)
        except BrokenPipeError:
            pass  # The submitter may already have exited.
        if not elected:
            return
        while True:
            busy = _writer_active(folder.parent)
            with transaction(folder) as db:
                row = db.execute("SELECT jobs.id,spec FROM jobs JOIN entries ON jobs.entry=entries.id "
                                 "WHERE status='pending' ORDER BY position LIMIT 1").fetchone()
                if not row or db.execute("SELECT paused FROM state").fetchone()[0]:
                    db.execute("UPDATE state SET waiting=NULL WHERE paused=0 AND waiting IS NOT NULL")
                    # Release under the same transaction as the empty check. A racing
                    # add() will either be observed here or elect a fresh worker.
                    owner.close()
                    return
                if busy:
                    db.execute("UPDATE state SET waiting='Waiting for an existing training run to finish.' "
                               "WHERE waiting IS NULL")
                else:
                    db.execute("UPDATE state SET waiting=NULL")
                    db.execute("UPDATE jobs SET status='running',started_at=? WHERE id=?", (time.time(), row["id"]))
            if busy:
                time.sleep(1)
            else:
                _run(folder, row["id"], loads(row["spec"]))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        _work(Path(sys.argv[1]))
    else:
        _execute(Path(sys.argv[1]), sys.argv[2])
