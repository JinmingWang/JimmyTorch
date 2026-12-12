"""Run-directory safety tests. No real deletion or existing training data."""
import asyncio
from contextlib import closing
import os
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from Training.ExperimentManager import ExperimentLogger, RUN_DB_FILENAME, run_routes, server, storage
from Training.ExperimentManager.comparison import comparison_rows
from Training.ExperimentManager.ownership import RunBusy, exclusive_run, writer_active
from Training.ExperimentManager.run_scanner import scan_run


def test_live_writer_blocks_delete_and_replace(tmp_path):
    run = tmp_path / "D" / "M" / "A"
    save = tmp_path / "checkpoints" / "A"
    logger = ExperimentLogger(str(run), "D", "M", "A", save_dir=save)
    logger.set_status("evaluating")
    assert writer_active(save)
    with pytest.raises(RunBusy):
        ExperimentLogger(str(run), "D", "M", "A", mode="replace")

    async def exercise():
        app = server.build_app(tmp_path)
        async with TestClient(TestServer(app)) as http:
            path = "/api/runs/D/M/A"
            tok = await (await http.get(path + "/delete_token")).json()
            # Restarted server has no registration. Later it displays an unrelated run.
            with patch("shutil.rmtree") as remove:
                assert (await http.delete(path, json=tok)).status == 409
                await app["live_state"].register({"run_id": "B", "run_dir": "B"})
                assert (await http.delete(path, json=tok)).status == 409
                remove.assert_not_called()
                assert (await (await http.get(path + "/summary")).json())["node"]["writer_active"]
                logger.close()
                logger.close()
                assert not writer_active(save)
                assert (await http.delete(path, json=tok)).status == 200
                remove.assert_called_once_with(run)
    try:
        asyncio.run(exercise())
    finally:
        logger.close()
    with exclusive_run(run):
        with pytest.raises(RunBusy):
            ExperimentLogger(str(run), "D", "M", "A", mode="resume")


def test_crashed_writer_releases_os_lock(tmp_path):
    run = tmp_path / "D" / "M" / "A"
    subprocess.run([sys.executable, "-c", """
import os, sys
from Training.ExperimentManager import ExperimentLogger
logger = ExperimentLogger(sys.argv[1], "D", "M", "A")
logger.set_status("training")
os._exit(0)
""", str(run)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)
    assert not scan_run("D", "M", "A", tmp_path)["writer_active"]
    with patch("shutil.rmtree") as remove:
        run_routes._delete_inactive(run)
        remove.assert_called_once()
    with closing(storage.open_db(str(run / RUN_DB_FILENAME))) as conn:
        conn.execute("DELETE FROM meta WHERE key='writer_protocol'")
        conn.commit()
    assert scan_run("D", "M", "A", tmp_path)["writer_active"]
    with patch("shutil.rmtree") as remove, pytest.raises(RunBusy):
        run_routes._delete_inactive(run)
    remove.assert_not_called()


def test_reuse_resume_and_archive(tmp_path):
    run = tmp_path / "D" / "M" / "A"
    def begin(mode="new"):
        return ExperimentLogger(str(run), "D", "M", "A", mode=mode)

    with pytest.raises(FileNotFoundError):
        begin("resume")
    with begin() as logger:
        logger.log_scalars(10, LR=.1, loss=1)
        storage.record_figure(logger._conn, "vis", 10, b"old")
        (run / "last.pth").write_bytes(b"checkpoint")
        logger.close_with_error("interrupted")
        assert writer_active(run)
    with pytest.raises(FileExistsError):
        begin()
    with begin("replace") as fresh:
        assert fresh.get_meta("error_message") is None
        assert fresh.get_meta("closed_at") is None
        assert storage.list_figure_tags(fresh._conn) == []
        fresh.log_scalars(1, LR=.1, loss=8)
        assert comparison_rows(tmp_path, {"D":{"M":["A"]}})[0]["metrics"]["loss"]["last"] == 8
        fresh.close_with_error("stopped")
    archived = next((run.parent / ".monitor-archive").glob("*/A"))
    assert (archived / "last.pth").read_bytes() == b"checkpoint"
    with closing(sqlite3.connect(archived / RUN_DB_FILENAME)) as db:
        assert db.execute("SELECT blob FROM figures").fetchone() == (b"old",)
    (run / "model_profile.json").write_text('{"forward_flops":999}')
    with begin("resume") as resumed:
        assert resumed.step_offset == 1
        assert not resumed.get_meta("closed_at") and not resumed.get_meta("error_message")
        resumed.log_scalars(1, LR=.02, loss=6)
        measurements = comparison_rows(tmp_path, {"D": {"M": ["A"]}})[0]["measurements"]
        assert "iterations_per_second" not in measurements
        assert "forward_flops" not in measurements
        assert [(step, v) for step, _, v in storage.read_scalars(resumed._conn, "loss")] == [(1, 8), (2, 6)]
    assert scan_run("D", "M", "A", tmp_path)["status"] == "done"


def test_replace_requires_known_output(tmp_path):
    run = tmp_path / "unknown"
    run.mkdir()
    (run / "unrelated").write_text("keep")
    with pytest.raises(FileExistsError):
        ExperimentLogger(str(run), "D", "M", "unknown", mode="replace")
    assert (run / "unrelated").read_text() == "keep"


def test_conditional_settings_are_atomic_and_retryable(tmp_path):
    from Training.ExperimentManager.global_settings import GlobalSettings
    settings = GlobalSettings(tmp_path)
    try:
        settings.set("note", "first")
        change = {"note": "second", "theme": "dark"}
        expected = {"note": "first"}
        assert settings.merge(change, expected)
        assert settings.merge(change, expected)
        assert not settings.merge({"theme": "light", "note": "stale"}, {**expected, "theme": "dark"})
        assert settings.all() == change
        assert settings.merge({"theme": "light"})
    finally:
        settings.close()


def test_retention_at_cap_and_retained_extrema(tmp_path):
    import random

    run = tmp_path / "D" / "M" / "A"
    with ExperimentLogger(str(run), "D", "M", "A") as logger:
        conn = logger._conn
        # Simulate an existing log with no counters, including an early spike.
        conn.executemany("INSERT INTO scalars VALUES ('loss',?,?,?)",
                         ((i, i, 1e9 if i == 0 else i) for i in range(10000)))
        conn.commit()
        rng = random.getstate()
        with patch.object(storage._eviction_rng, "randrange", return_value=0) as sample:
            storage.record_scalar(conn, "loss", 10000, 10000)
            sample.assert_called_once_with(9801)
        for step in range(10001, 10021):
            storage.record_scalars_batch(conn, step, {"loss": step, "other": -step})
        assert rng == random.getstate()
        rows = storage.read_scalars(conn, "loss")
        assert len(rows) == 10000
        assert [s for s, _, _ in rows[-200:]] == list(range(9821, 10021))
        assert len(storage.read_scalars(conn, "other")) == 20
        assert comparison_rows(tmp_path, {"D": {"M": ["A"]}})[0]["metrics"]["loss"]["highest"] == 10020
        storage.record_scalar(conn, "other", 10020, -1, cap=4, recent_keep=4)
        assert [v for _, _, v in storage.read_scalars(conn, "other")] == [-10018, -10019, -10020, -1]
        with pytest.raises(ValueError):
            storage.record_scalars_batch(conn, 1, {"ok": .4, "bad": "invalid"})
        assert not storage.read_scalars(conn, "ok")
