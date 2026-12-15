"""aiohttp-based ExperimentManager server.

Serves the React SPA + REST + WebSocket. Accepts training-side ingest over
HTTP JSON (``/api/ingest/*``), broadcasts live updates over ``/ws``, exposes
the ``Runs/`` tree, per-run scalars/figures/meta, comments/star/color/delete,
and global GUI settings.

Binds to 127.0.0.1 only; auto-increments port when the default is occupied.
"""
from __future__ import annotations

import asyncio
import math
import json
import logging
from pathlib import Path
from typing import Optional

from aiohttp import WSMsgType, web

from .constants import DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT
from .global_settings import GlobalSettings
from .live_state import LiveState
from .run_routes import add_run_routes
from .queue_routes import add_queue_routes
from .watcher import TreeWatcher

log = logging.getLogger("experiment_manager.server")

STATIC_ROOT = Path(__file__).resolve().parent / "frontend" / "dist"
DEFAULT_RUNS_ROOT = Path.cwd() / "Runs"

# ---------- websocket broadcast ----------

class Broadcaster:
    def __init__(self) -> None:
        self._clients: set[web.WebSocketResponse] = set()
        self._lock = asyncio.Lock()

    async def register(self, ws: web.WebSocketResponse) -> None:
        async with self._lock:
            self._clients.add(ws)

    async def unregister(self, ws: web.WebSocketResponse) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, message: dict) -> None:
        if message.get("type") == "tree_updated":
            payload = await asyncio.to_thread(json.dumps, message, allow_nan=False, default=str)
        else:
            payload = json.dumps(message, allow_nan=False, default=str)
        async with self._lock:
            targets = list(self._clients)
        for ws in targets:
            try:
                await ws.send_str(payload)
            except (ConnectionResetError, RuntimeError):
                await self.unregister(ws)


# ---------- HTTP handlers ----------

async def handle_ingest_register(request: web.Request) -> web.Response:
    payload = await request.json()
    state: LiveState = request.app["live_state"]
    broadcaster: Broadcaster = request.app["broadcaster"]
    await state.register(payload)
    snap = await state.get_snapshot()
    await broadcaster.broadcast({"type": "live_snapshot", "payload": snap})
    return web.json_response({"ok": True})


async def handle_ingest_update(request: web.Request) -> web.Response:
    payload = await request.json()
    state: LiveState = request.app["live_state"]
    broadcaster: Broadcaster = request.app["broadcaster"]
    snap = await state.apply_update(payload)
    await broadcaster.broadcast({"type": "live_snapshot", "payload": snap})
    return web.json_response({"ok": True, "pending_lr": snap["learning_rate"]["pending"]})


async def handleIngestNode(request: web.Request) -> web.Response:
    snapshot = await request.app["live_state"].applyNode(await request.json())
    await request.app["broadcaster"].broadcast({"type": "live_snapshot", "payload": snapshot})
    return web.json_response({"ok": True})


async def handle_ingest_status(request: web.Request) -> web.Response:
    payload = await request.json()
    status = str(payload.get("status", "idle"))
    state: LiveState = request.app["live_state"]
    broadcaster: Broadcaster = request.app["broadcaster"]
    snap = await state.apply_status(status, payload)
    await broadcaster.broadcast({"type": "live_snapshot", "payload": snap})
    return web.json_response({"ok": True})


async def handle_ingest_finish(request: web.Request) -> web.Response:
    payload = await request.json()
    status = str(payload.get("status", "done"))
    state: LiveState = request.app["live_state"]
    broadcaster: Broadcaster = request.app["broadcaster"]
    snap = await state.apply_finish(status, payload)
    await broadcaster.broadcast({"type": "live_snapshot", "payload": snap})
    return web.json_response({"ok": True})


async def handle_get_pending_lr(request: web.Request) -> web.Response:
    """Trainer polls this to pick up browser-requested LR (consuming the value)."""
    state: LiveState = request.app["live_state"]
    return web.json_response(await state.consume_pending_lr(dict(request.query)))


async def handle_post_lr_request(request: web.Request) -> web.Response:
    """Browser posts a new learning-rate request."""
    payload = await request.json()
    try:
        lr = float(payload.get("learning_rate"))
    except (TypeError, ValueError):
        return web.json_response({"error": "learning_rate must be a number."}, status=400)
    if lr <= 0 or not math.isfinite(lr):
        return web.json_response({"error": "learning_rate must be positive."}, status=400)
    state: LiveState = request.app["live_state"]
    broadcaster: Broadcaster = request.app["broadcaster"]
    await state.set_pending_lr(lr, payload)
    snap = await state.get_snapshot()
    await broadcaster.broadcast({"type": "live_snapshot", "payload": snap})
    return web.json_response({"ok": True, "pending": lr}, status=202)


async def handle_status(request: web.Request) -> web.Response:
    """Full snapshot for initial browser load."""
    state: LiveState = request.app["live_state"]
    snap = await state.get_snapshot()
    return web.json_response(snap)


# ---------- global settings ----------

async def handle_get_global_settings(request: web.Request) -> web.Response:
    settings: GlobalSettings = request.app["global_settings"]
    return web.json_response(await asyncio.to_thread(settings.all), headers={"X-Settings-Check": "1"})


async def handle_post_global_settings(request: web.Request) -> web.Response:
    settings: GlobalSettings = request.app["global_settings"]
    payload = await request.json()
    if not isinstance(payload, dict):
        return web.json_response({"error": "expected object"}, status=400)
    expected = None
    if request.headers.get("X-Settings-Check") == "1":
        expected, payload = payload.get("expected"), payload.get("patch")
        if not isinstance(expected, dict) or not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="Expected settings and patch")
    if not await asyncio.to_thread(settings.merge, payload, expected):
        raise web.HTTPConflict(text="Settings changed in another tab. Copy your edits before reloading.")
    return web.json_response({"ok": True})


# ---------- websocket ----------

async def handle_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=15.0)
    await ws.prepare(request)
    broadcaster: Broadcaster = request.app["broadcaster"]
    state: LiveState = request.app["live_state"]
    watcher: TreeWatcher = request.app["watcher"]
    await broadcaster.register(ws)
    try:
        snap = await state.get_snapshot()
        await ws.send_str(json.dumps({"type": "live_snapshot", "payload": snap}, default=str))
        tree = watcher.snapshot()
        await ws.send_str(await asyncio.to_thread(json.dumps, {"type": "tree_updated", "payload": tree}, default=str))
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                # Client → server messages (subscribe_run, etc.) reserved for future use.
                pass
            elif msg.type == WSMsgType.ERROR:
                log.warning("ws error: %s", ws.exception())
                break
    finally:
        await broadcaster.unregister(ws)
    return ws


# ---------- static fallback ----------

_FALLBACK_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>ExperimentManager</title>
<style>
body{background:#0f1720;color:#d5e2ee;font-family:system-ui,sans-serif;padding:2rem;max-width:720px;margin:auto}
code{background:#1a2431;padding:0.15rem 0.4rem;border-radius:0.3rem;color:#55ded0}
h1{color:#55ded0}
</style></head><body>
<h1>ExperimentManager server is running.</h1>
<p>The React SPA has not been built yet. Run:</p>
<pre><code>cd Training/ExperimentManager/frontend
npm install
npm run build</code></pre>
<p>Then reload this page. Live JSON snapshot: <a href="/api/status">/api/status</a></p>
</body></html>
"""


async def handle_root(request: web.Request) -> web.Response:
    index = STATIC_ROOT / "index.html"
    if index.is_file():
        return web.FileResponse(index)
    return web.Response(text=_FALLBACK_HTML, content_type="text/html")


# ---------- app factory ----------

def build_app(runs_root: Optional[Path] = None) -> web.Application:
    app = web.Application()
    app["runs_root"] = Path(runs_root) if runs_root is not None else DEFAULT_RUNS_ROOT
    app["runs_root"].mkdir(parents=True, exist_ok=True)
    app["live_state"] = LiveState()
    app["broadcaster"] = Broadcaster()
    app["global_settings"] = GlobalSettings(app["runs_root"])
    app["watcher"] = TreeWatcher(app["runs_root"], app["broadcaster"])

    async def telemetryHeartbeat():
        while True:
            await asyncio.sleep(1)
            if app["live_state"].registration:
                snapshot = await app["live_state"].get_snapshot()
                await app["broadcaster"].broadcast({"type": "live_snapshot", "payload": snapshot})

    async def _on_startup(_app: web.Application) -> None:
        await _app["watcher"].start()
        _app["telemetry_task"] = asyncio.create_task(telemetryHeartbeat())

    async def _on_cleanup(_app: web.Application) -> None:
        _app["telemetry_task"].cancel()
        await asyncio.gather(_app["telemetry_task"], return_exceptions=True)
        await _app["watcher"].stop()
        _app["global_settings"].close()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    # live status + WS
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/ws", handle_ws)

    # ingest (trainer -> server)
    app.router.add_post("/api/ingest/register", handle_ingest_register)
    app.router.add_post("/api/ingest/update", handle_ingest_update)
    app.router.add_post("/api/ingest/node", handleIngestNode)
    app.router.add_post("/api/ingest/status", handle_ingest_status)
    app.router.add_post("/api/ingest/finish", handle_ingest_finish)

    # learning rate
    app.router.add_get("/api/live/learning-rate", handle_get_pending_lr)
    app.router.add_post("/api/learning-rate", handle_post_lr_request)

    add_run_routes(app)
    add_queue_routes(app)

    # global settings
    app.router.add_get("/api/global_settings", handle_get_global_settings)
    app.router.add_post("/api/global_settings", handle_post_global_settings)

    # static + SPA
    app.router.add_get("/", handle_root)
    if STATIC_ROOT.is_dir():
        async def handle_mark(request: web.Request) -> web.FileResponse:
            return web.FileResponse(STATIC_ROOT / "jimmytorch-mark.svg")

        app.router.add_get("/jimmytorch-mark.svg", handle_mark)
        app.router.add_static("/assets", STATIC_ROOT / "assets")
        # Fallback: any unknown non-API top-level path returns index.html for SPA routing.
        async def spa_catch_all(request: web.Request) -> web.Response:
            if request.match_info["tail"].startswith("api/") or request.match_info["tail"] == "ws":
                return web.Response(status=404)
            index = STATIC_ROOT / "index.html"
            if index.is_file():
                return web.FileResponse(index)
            return web.Response(status=404)
        app.router.add_get("/{tail:.*}", spa_catch_all)
    return app


def pick_free_port(host: str, start_port: int, max_tries: int = 200) -> int:
    """Return the first bindable port at or above ``start_port``."""
    import socket

    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port found in [{start_port}, {start_port + max_tries}).")


def run_server(
    host: str = DEFAULT_SERVER_HOST,
    start_port: int = DEFAULT_SERVER_PORT,
    runs_root: Optional[Path] = None,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    port = pick_free_port(host, start_port)
    app = build_app(runs_root=runs_root)
    log.info(
        "ExperimentManager listening on http://%s:%d (runs_root=%s)",
        host, port, app["runs_root"],
    )
    web.run_app(app, host=host, port=port, print=None, access_log=None)
