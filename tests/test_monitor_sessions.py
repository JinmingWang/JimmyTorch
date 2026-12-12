"""Execution ownership and HTTP control tests on isolated event loops and ports."""
import asyncio
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from Training.ExperimentManager.client import ExperimentManagerClient
from Training.ExperimentManager.server import LiveState, build_app


def test_overlapping_trainers_and_stale_browser(tmp_path):
    async def exercise():
        async with TestClient(TestServer(build_app(tmp_path))) as http:
            for name in ("A", "B"):
                registration = {"run_id": name, "run_dir": name}
                assert (await http.post("/api/ingest/register", json=registration)).status == 200
                assert (await http.post("/api/ingest/update", json={**registration, "status":"training"})).status == 200
            for stale in ("A", None):
                payload = {"run_id": stale, "status": "done", "progress": {"overall": 99}}
                for action in ("update", "status", "finish"):
                    assert (await http.post("/api/ingest/" + action, json=payload)).status == 409
                assert (await http.post("/api/learning-rate", json={"run_id": stale, "learning_rate": .3})).status == 409
            assert (await http.post("/api/learning-rate", json={"run_id":"B", "learning_rate":.002})).status == 202
            assert (await http.get("/api/live/learning-rate?run_id=A")).status == 409
            result = await (await http.get("/api/live/learning-rate?run_id=B")).json()
            assert result["pending"] == .002
            current = await (await http.get("/api/status")).json()
            assert current["status"] == "training" and current["progress"]["overall"] == 0
            assert (await http.post("/api/ingest/register", json={"run_id":"A", "reconnect":True})).status == 409
    asyncio.run(exercise())


def test_legacy_telemetry_is_read_only_and_expires():
    async def exercise():
        state = LiveState()
        await state.register({"run_dir":"legacy"})
        await state.apply_update({"run_dir":"legacy", "status":"training"})
        with pytest.raises(web.HTTPConflict):
            await state.apply_update({"run_dir":"other"})
        with pytest.raises(web.HTTPConflict):
            await state.set_pending_lr(.1, {})
        state.last_update = time.time() - 100
        assert not (await state.get_snapshot())["connected"]
        await state.apply_finish("error", {"run_dir":"legacy"})
        with pytest.raises(web.HTTPConflict):
            await state.apply_update({"run_dir":"legacy","status":"training"})
    asyncio.run(exercise())


def test_single_process_client_reconnect_and_final_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(ExperimentManagerClient, "sampleSystem", lambda self: {})
    async def exercise():
        app = build_app(tmp_path)
        async with TestClient(TestServer(app)) as http:
            async def start(name):
                return await asyncio.to_thread(ExperimentManagerClient, 5, 1, run_name=name,
                    host=http.server.host, port=http.server.port, refresh_interval=.04)

            async def wait_for(predicate):
                for _ in range(100):
                    if predicate():
                        return
                    await asyncio.sleep(.025)
                pytest.fail("Reporter failed to reach expected state")

            a = await start("A")
            b = await start("B")
            try:
                assert a.run_id and b.run_id and a.run_id != b.run_id
                a.update(0, 0)
                b.update(0, 0)
                await wait_for(lambda: app["live_state"].snapshot["progress"]["overall"] == 1)
                await asyncio.to_thread(a.close)
                assert app["live_state"].snapshot["run"]["id"] == b.run_id
                app["live_state"] = LiveState()
                await wait_for(lambda: app["live_state"].snapshot["progress"]["overall"] == 1)
                state = app["live_state"]
                assert state.snapshot["run"]["id"] == b.run_id
                await state.set_pending_lr(.005, {"run_id": b.run_id})
                await wait_for(lambda: b.consume_learning_rate_request() == .005)
                b.mark_learning_rate_applied(.005)
                await wait_for(lambda: state.snapshot["learning_rate"]["applied"] == .005)
                assert state.snapshot["learning_rate"]["pending"] is None
                b.update(0, 1)
                b.set_status("error")
            finally:
                await asyncio.to_thread(a.close)
                await asyncio.to_thread(b.close)
            assert state.snapshot["status"] == "error"
            assert state.snapshot["progress"]["overall"] == 2
            with pytest.raises(web.HTTPConflict):
                await state.apply_status("training", {"run_id":b.run_id})
            with pytest.raises(web.HTTPConflict):
                await state.apply_finish("done", {"run_id":b.run_id})
    asyncio.run(exercise())
