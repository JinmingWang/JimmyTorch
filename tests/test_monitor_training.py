"""Short CPU runs exercising the real trainers with disposable monitor state."""
import asyncio
from contextlib import closing
import os
import sqlite3
import threading

from aiohttp.test_utils import TestClient, TestServer
import matplotlib.pyplot as plt
import pytest
import torch

from distributed_worker import TinyDataset, TinyModel
from Distributed.Trainer import DistributedJimmyTrainer
from test_legacy_compatibility import LegacyDataset, LegacyRegressor
from JimmyTrainer import JimmyTrainer
from Training.ExperimentManager import ExperimentLogger, server

TRAINERS = ["stock", "distributed"]
if os.getenv("JIMMYTORCH_TEETH_TRAINER"):
    TRAINERS.append("teeth")


def make_trainer(kind):
    if kind == "distributed":
        return DistributedJimmyTrainer, TinyDataset, TinyModel(optimizer_cls=torch.optim.SGD, optimizer_args={"lr": .1}), {}
    if kind == "teeth":
        import runpy
        import Datasets
        from unittest.mock import patch
        # Exercise the external training loop with the same small in-memory dataset.
        with patch.object(Datasets, "ToothSliceDataset", LegacyDataset, create=True):
            trainer = runpy.run_path(os.environ["JIMMYTORCH_TEETH_TRAINER"],
                                     init_globals={"ToothSliceDataset": LegacyDataset})["Trainer"]
        return trainer, LegacyDataset, LegacyRegressor(), {"comments": "Test"}
    return JimmyTrainer, LegacyDataset, LegacyRegressor(), {}


@pytest.mark.parametrize("kind", TRAINERS)
@pytest.mark.parametrize("scenario", ["failure", "offline", "restart", "early", "figure_failure"])
def test_trainer_lifecycle(tmp_path, kind, scenario, monkeypatch, request):
    trainer_type, dataset, model, extra = make_trainer(kind)
    if kind == "distributed":
        from Distributed.Context import DistributedContext
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
            monkeypatch.setenv(k, "1" if "SIZE" in k else "0")
        torch.distributed.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
        request.addfinalizer(torch.distributed.destroy_process_group)
        extra["distributed_context"] = DistributedContext("gloo")
    model.initialize()
    original = model.evalStep
    entered, resume = threading.Event(), threading.Event()
    before = plt.get_fignums()

    def evaluate(batch):
        if scenario == "restart" and not entered.is_set():
            entered.set()
            assert resume.wait(10)
        losses, output = original(batch)
        output["fig"] = plt.figure(figsize=(1, 1))
        return losses, output
    model.evalStep = evaluate
    if scenario == "failure":
        def fail(batch):
            raise ValueError("simulated failure")
        model.trainStep = fail

    async def exercise():
        app = server.build_app(tmp_path)
        async with TestClient(TestServer(app)) as client:
            port = client.server.port
            if scenario == "offline":
                await client.close()
            run = tmp_path / "D" / "M" / kind
            logger = ExperimentLogger(str(run), "D", "M", kind)
            if scenario == "figure_failure":
                def fail_save(*args):
                    raise ValueError("simulated failure")
                logger.log_figure = fail_save
            trainer = trainer_type(train_set=dataset("train"), eval_set=dataset("eval"), model=model,
                lr_scheduler=torch.optim.lr_scheduler.StepLR(model.optimizer, 1), log_dir=str(run),
                save_dir=str(run), n_epochs=2, moving_avg=1, eval_interval=1,
                early_stop_lr=2 if scenario == "early" else 0, progress_host="127.0.0.1", progress_port=port,
                progress_refresh_interval=.03, exp_logger=logger, enable_tensorboard=False, **extra)
            job = asyncio.create_task(asyncio.to_thread(trainer.start))
            if scenario == "restart":
                try:
                    assert await asyncio.to_thread(entered.wait, 8)
                    app["live_state"] = server.LiveState()
                    for _ in range(100):
                        if app["live_state"].snapshot["status"] == "evaluating":
                            break
                        await asyncio.sleep(.03)
                    assert app["live_state"].snapshot["status"] == "evaluating"
                finally:
                    resume.set()
            if scenario.endswith("failure"):
                with pytest.raises((RuntimeError, ValueError), match="simulated failure"):
                    await job
            else:
                await job
            expected = "error" if scenario.endswith("failure") else "done"
            with closing(sqlite3.connect(logger.db_path)) as conn:
                assert dict(conn.execute("SELECT key,value FROM meta"))["status"] == expected
                if expected == "done":
                    assert conn.execute("SELECT COUNT(*) FROM figures").fetchone()[0] > 0
                    count = conn.execute("SELECT COUNT(*) FROM scalars WHERE tag='LR'").fetchone()[0]
                    assert count == (1 if scenario == "early" else 4 if kind == "teeth" else 2)
            if scenario != "offline":
                snap = await app["live_state"].get_snapshot()
                assert snap["status"] == expected and not snap["connected"]
                if scenario == "early":
                    assert 0 < snap["progress"]["overall"] < snap["progress"]["total"]
                elif scenario == "restart":
                    assert snap["progress"]["overall"] == snap["progress"]["total"]
                    response = await client.get(f"/api/runs/D/M/{kind}/figures?tag=Visualization")
                    step = (await response.json())["entries"][-1]["step"]
                    image = await client.get(f"/api/runs/D/M/{kind}/figure_blob?tag=Visualization&step={step}")
                    assert (await image.read()).startswith(b"\x89PNG")
            assert plt.get_fignums() == before

    asyncio.run(exercise())
