"""Coordinate local run writers and deletion, even across monitor restarts."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import uuid

from . import storage
from .constants import RUN_DB_FILENAME


class RunBusy(RuntimeError):
    pass


def _lock_path(directory):
    # A stable sibling survives deletion or archival of the entire run. Never unlink
    # lock files, which could let concurrent openers lock two different inodes.
    path = Path(directory).resolve()
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return path.parent / ".monitor-locks" / key


@contextmanager
def exclusive_run(directory):
    path = _lock_path(directory)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RunBusy(f"Run in use: {directory}") from exc
        yield  # Closing the descriptor releases the lock, including on process exit.


def writer_active(directory):
    path = _lock_path(directory)
    if not path.exists():
        return False
    try:
        with exclusive_run(directory):
            return False
    except (RunBusy, OSError):
        return True


def legacy_active(meta):
    # Older clients do not participate in the filesystem lock.
    return meta.get("writer_protocol") != "lock-v1" and meta.get("status") in ("training", "evaluating")


def prepare_directories(stack, log_dir, save_dir, mode):
    """Reserve all output directories before any metadata or checkpoint write."""
    if mode not in ("new", "resume", "replace"):
        raise ValueError("run_mode must be new, resume or replace")
    log = Path(log_dir).resolve()
    paths = sorted({log, Path(save_dir or log_dir).resolve()})
    if len(paths) > 1 and paths[0] in paths[1].parents:
        raise ValueError("Run output directories must be independent or identical")
    for path in paths:
        stack.enter_context(exclusive_run(path))
    if mode == "resume" and not (log / RUN_DB_FILENAME).is_file():
        raise FileNotFoundError(f"Cannot resume without an experiment database in {log}")
    if mode != "new":
        db_path = log / RUN_DB_FILENAME
        if any(p.is_symlink() for p in (Path(log_dir), Path(save_dir or log_dir))):
            raise ValueError("Run output directories cannot be symbolic links")
        if db_path.is_file():
            conn = storage.open_db(str(db_path))
            try:
                if legacy_active(storage.all_meta(conn)):
                    raise RunBusy("Legacy run still marked active")
            finally:
                conn.close()
        elif any(p.is_dir() and any(p.iterdir()) for p in paths):
            raise FileExistsError("Cannot replace a directory without an experiment database")
        for path in paths:
            if path != log and path.is_dir() and any(path.iterdir()) and path.name != log.name:
                raise ValueError("Separate checkpoint and log folders must identify the same run")
    archive = uuid.uuid4().hex
    for path in paths:
        if path.is_dir() and any(path.iterdir()):
            if mode == "new":
                raise FileExistsError(f"Run already exists: {path}. Choose a fresh name or explicit run_mode.")
            if mode == "replace":
                # Archive instead of destroying earlier checkpoints and logs.
                saved = path.parent / ".monitor-archive" / archive / path.name
                saved.parent.mkdir(exist_ok=True, parents=True)
                path.rename(saved)
        path.mkdir(exist_ok=True, parents=True)
