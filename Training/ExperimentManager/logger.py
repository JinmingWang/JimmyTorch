"""ExperimentLogger — the training-side writer for a single run's SQLite log."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
import time
from typing import Any, Optional

from . import storage
from .ownership import prepare_directories
from .constants import (
    RUN_DB_FILENAME,
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_IDLE,
)


class ExperimentLogger:
    """Writes scalars, figures, and metadata to ``<run_dir>/status_and_log.sqlite``.

    All writes are local-first; the ExperimentManager server (Stage 2) reads
    this file and streams to the browser. Safe to use even when no server is running.
    """

    def __init__(
        self,
        run_dir: str,
        dataset_name: str,
        model_name: str,
        run_name: str,
        *,
        mode: str = "new",
        save_dir: Optional[str] = None,
    ) -> None:
        self._started = time.monotonic()
        self._last_training_step = None
        self.run_dir = run_dir
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.run_name = run_name

        self._closed = False
        self._managed = False
        self._locks = ExitStack()
        self.step_offset = 0
        self._db_path = os.path.join(run_dir, RUN_DB_FILENAME)
        try:
            prepare_directories(self._locks, run_dir, save_dir, mode)
            self._conn = storage.open_db(self._db_path)
            self._initialize(mode)
            job = os.environ.get("JIMMYTORCH_QUEUE_JOB")
            if job:
                from ..TrainingQueue.storage import attach_run
                attach_run(os.environ["JIMMYTORCH_QUEUE_FOLDER"], job, run_dir)
                self.set_meta("queue_job_id", job)
        except BaseException:
            if hasattr(self, "_conn"):
                self._conn.close()
            self._locks.close()
            raise

    def _initialize(self, mode):
        conn = self._conn
        storage.init_run_schema(conn)
        if mode == "resume":
            self.step_offset = max(conn.execute(f"SELECT COALESCE(MAX(step),0) FROM {table}").fetchone()[0]
                                   for table in ("scalars", "figures"))
        now = str(time.time())
        with conn:
            conn.execute("DELETE FROM meta WHERE key IN ('closed_at','error_message','model_profile','queue_job_id')")
            fields = dict(dataset_name=self.dataset_name, model_name=self.model_name, run_name=self.run_name,
                          created_at=storage.get_meta(conn, "created_at") or now, updated_at=now,
                          status=STATUS_IDLE, iterations_per_second="", writer_protocol="lock-v1",
                          step_offset=str(self.step_offset))
            conn.executemany("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", fields.items())

    def __enter__(self):
        # Experiments also hold the lease across initialization and post-training profiling.
        self._managed = True
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if error is None:
                self.close()
            else:
                self.close_with_error(str(error))
        finally:
            self._locks.close()

    # ---------- scalars ----------

    def log_scalar(self, tag: str, step: int, value: float) -> None:
        v = self._coerce(value)
        if v is None:
            return
        storage.record_scalar(self._conn, tag, self.step_offset + int(step), v)
        self._touch()

    def log_scalars(self, step: int, **values: float) -> None:
        if not values:
            return
        cleaned: dict[str, float] = {}
        for k, v in values.items():
            coerced = self._coerce(v)
            if coerced is not None:
                cleaned[k] = coerced
        if not cleaned:
            return
        storage.record_scalars_batch(self._conn, self.step_offset + int(step), cleaned)
        if "LR" in cleaned:
            self._last_training_step = int(step)
        self._touch()

    @staticmethod
    def _coerce(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        import math as _m
        return v if _m.isfinite(v) else None

    # ---------- figures ----------

    def log_figure(self, tag: str, step: int, fig: Any) -> None:
        """Encode a matplotlib ``Figure`` as PNG bytes and store it."""
        import io

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        blob = buf.getvalue()
        storage.record_figure(self._conn, tag, self.step_offset + int(step), blob, mime="image/png")
        self._touch()

    # ---------- metadata ----------

    def log_parameter_count(self, model) -> None:
        """Record a single count when parameters are already materialized."""
        self.set_meta("model_profile", "{}")
        try:
            count = sum(parameter.numel() for parameter in model.parameters())
        except (RuntimeError, ValueError, TypeError):
            # Lazy modules may materialize their shapes only on the first batch.
            self.set_meta("parameters", "")
            return
        self.set_meta("parameters", str(count))

    def log_hparams(self, hparams: dict) -> None:
        storage.set_meta(self._conn, "hparams", json.dumps(hparams, default=str))
        self._touch()

    def set_comments(self, comments: str) -> None:
        storage.set_meta(self._conn, "comments", comments)
        self._touch()

    def set_model_arch(self, arch_text: str) -> None:
        storage.set_meta(self._conn, "model_arch", arch_text)
        self._touch()

    def set_status(self, status: str) -> None:
        storage.set_meta(self._conn, "status", status)
        self._touch()

    def set_meta(self, key: str, value: str) -> None:
        storage.set_meta(self._conn, key, value)
        self._touch()

    def get_meta(self, key: str) -> Optional[str]:
        return storage.get_meta(self._conn, key)

    # ---------- lifecycle ----------

    def close(self, final_status: str = STATUS_DONE) -> None:
        self._finish(final_status, "")

    def close_with_error(self, message: str = "") -> None:
        self._finish(STATUS_ERROR, message)

    def _finish(self, status, message):
        if self._closed:
            return
        self._closed = True
        try:
            elapsed = time.monotonic() - self._started
            fields = {"status": status, "closed_at": str(time.time())}
            if status == STATUS_DONE and self._last_training_step and elapsed > 0:
                fields["iterations_per_second"] = str(self._last_training_step / elapsed)
            if message:
                fields["error_message"] = message
            with self._conn:
                self._conn.executemany("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", fields.items())
        finally:
            self._conn.close()
            if not self._managed:
                self._locks.close()

    # ---------- internals ----------

    def _touch(self) -> None:
        storage.set_meta(self._conn, "updated_at", str(time.time()))

    @property
    def db_path(self) -> str:
        return self._db_path
