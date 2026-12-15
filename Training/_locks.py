"""Process locks shared by experiment writers, deletion and queue workers."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path


class RunBusy(RuntimeError):
    pass


def _lock_path(directory):
    # A stable sibling survives deletion or archival of the entire run. Never unlink
    # lock files, which could let concurrent openers lock two different inodes.
    path = Path(directory).resolve()
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    return path.parent / ".monitor-locks" / key


def exclusive_run(directory):
    return exclusive_file(_lock_path(directory), message=f"Run in use: {directory}")


@contextmanager
def exclusive_file(path, *, message=None):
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
            raise RunBusy(message or f"Lock in use: {path}") from exc
        yield  # Closing the descriptor releases the lock, including on process exit.


def writer_active(directory):
    return locked(_lock_path(directory))


def locked(path):
    if not path.exists():
        return False
    try:
        with exclusive_file(path):
            return False
    except (RunBusy, OSError):
        return True
