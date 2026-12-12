"""Isolated Experiment Manager workload. Run from the repo root after building the SPA."""
import argparse
import asyncio
import statistics
import sys
import tempfile
import time
from pathlib import Path

from aiohttp import web

sys.path.insert(0, str(Path.cwd()))
from Training.ExperimentManager import ExperimentLogger, server

TAGS = ["Train/Main", "Train/KLD", "Eval/Main", "LR"]
NAMES = ["A_very_long_completed_run_name_to_exercise_sidebar_layout", "B", "C", "D"]


def seed(logger, n):
    logger._conn.executemany("INSERT INTO scalars VALUES(?,?,?,?)", (
        (tag, i, 1723456789.125 + i / 10, (j + 1) / (i + 1))
        for j, tag in enumerate(TAGS) for i in range(1, n + 1)))
    logger._conn.commit()


def measure(root):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(1)
    for n in [9000, 10000]:
        logger = ExperimentLogger(str(root / str(n)), "D", "M", str(n))
        seed(logger, n)
        x = torch.randn(32, 16)
        net = torch.nn.Linear(16, 8)
        optimizer = torch.optim.SGD(net.parameters(), lr=.001)
        samples = []
        start = time.perf_counter()
        for i in range(120):
            optimizer.zero_grad()
            loss = net(x).square().mean()
            loss.backward()
            optimizer.step()
            before = time.perf_counter()
            logger.log_scalars(n + i + 1, **dict.fromkeys(TAGS, loss.item()))
            samples.append((time.perf_counter() - before) * 1000)
        print(n, "median log ms", round(statistics.median(samples), 3),
              "CPU synthetic steps/s", round(len(samples) / (time.perf_counter() - start), 1))
        logger.close()


async def exercise(root, output, mode):
    if not (server.STATIC_ROOT / "index.html").exists():
        raise RuntimeError("Build the frontend first")
    from matplotlib.figure import Figure
    from io import BytesIO
    from Training.ExperimentManager.storage import record_figure
    root.mkdir()
    images = []
    for i in range(4):
        fig = Figure(figsize=(3, 2))
        fig.subplots().plot([0, i + 1, 5])
        buf = BytesIO()
        fig.savefig(buf, format="png")
        images.append(buf.getvalue())
    for j, name in enumerate(NAMES):
        logger = ExperimentLogger(str(root / "Dataset" / "Model" / name), "Dataset", "Model", name)
        seed(logger, 10000)
        logger.log_hparams({"model": {"width": j + 1}, "common": True})
        logger.set_meta("parameters", str(10 + j))
        for i, step in enumerate([500, 1000, 1500]):
            record_figure(logger._conn, "Visualization", step, images[(i + j) % 4])
        if name != NAMES[-1]:
            logger.close()
    logger.set_status("training")
    app = server.build_app(root)
    app["global_settings"].set("tree.checked", ["Dataset\0Model\0" + s for s in NAMES])
    state = app["live_state"]
    await state.register(dict(dataset="Dataset", model="Model", run_name="D", run_id="active",
                              run_dir=logger.run_dir, total_steps=12000, telemetry_interval=30))
    update = dict(run_id="active", status="training", progress={"overall":10000, "rate":10, "percent":83},
                  system={"gpu_util":85, "cpu_mem_bytes":10000000})
    await state.apply_update(update)

    async def finish(request):
        logger.log_scalars(11000, **{"Train/Main":.00001})
        record_figure(logger._conn, "Visualization", 11000, images[0])
        if mode == "failure":
            logger.close_with_error("fixture failure")
        else:
            logger.close()
        return await server.handle_ingest_finish(request)

    async def profile(_):
        from Training.ExperimentManager import storage
        from contextlib import closing
        with closing(storage.open_db(logger.db_path)) as conn:
            storage.set_meta(conn, "model_profile", '{"forward_flops":9876}')
        app["watcher"].refresh()
        return web.json_response({})

    app.router.add_post("/test-finish", finish)
    app.router.add_post("/test-profile", profile)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        proc = await asyncio.create_subprocess_exec("node", str(Path(__file__).with_suffix(".cjs")),
            "http://127.0.0.1:" + str(runner.addresses[0][1]), str(output), mode)
        code = await proc.wait()
        if code:
            raise SystemExit(code)
    finally:
        await runner.cleanup()
        if state.snapshot["status"] == "training":
            logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["bench", "regression", "failure", "storage"], default="bench")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if args.mode in ("bench", "storage"):
            measure(Path(tmp))
        if args.mode != "storage":
            asyncio.run(exercise(Path(tmp) / "Runs", args.output, args.mode))
