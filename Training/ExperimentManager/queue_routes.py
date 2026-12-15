"""Local-only queue controls. Never import training code in the web server."""
import asyncio
from contextlib import suppress
from functools import lru_cache
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from aiohttp import web

from .constants import DEFAULT_SERVER_PORT
from ..TrainingQueue import TrainingQueue, Conflict, calls, catalog, templates
from ..TrainingQueue.discovery import discover
from ..TrainingQueue.storage import reconcile, transaction


def _local(request):
    try:
        host = urlsplit("//" + request.host).hostname
        local = ipaddress.ip_address(request.remote).is_loopback and (
            host == "localhost" or ipaddress.ip_address(host).is_loopback)
    except ValueError:
        local = False
    origin = request.headers.get("Origin")
    if not local or (origin and origin != f"{request.scheme}://{request.host}") or (
            request.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none")):
        raise web.HTTPForbidden(text="Open Experiment Manager on localhost to manage the training queue.")


def _json(data):
    return web.json_response(data, dumps=lambda obj: json.dumps(obj, default=os.fspath, allow_nan=False),
                             headers={"Cache-Control": "no-store"})


def _discover(project):
    found = discover(project)
    try:
        spec = catalog.describe(project, DEFAULT_SERVER_PORT)
        if spec:
            found[spec["id"]] = spec
    except (OSError, SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        logging.getLogger(__name__).warning("Cannot read Experiment configuration in %s", project)
    return found


def _snapshot(queue, found, project):
    data = queue._snapshot()
    data.update(templates.snapshot(project, found))
    # Keep the original parameter forms for editing and duplicating saved calls.
    # For a new job prefer the current file over an older registration in that directory.
    available = {}
    for spec in found.values():
        if "experiment" in spec:
            data["experiment"] = calls.public_entry(spec)
        else:
            available[(spec["cwd"], spec["module"], spec["function"])] = calls.public_entry(spec)
    saved = []
    for entry in data["entries"]:
        key = (entry["cwd"], entry["module"], entry["function"])
        if entry["id"] in found:
            continue
        if entry["id"].startswith((calls.FILE_ENTRY, calls.EXPERIMENT_ENTRY)) or key in available:
            saved.append(entry)
        else:
            available[key] = entry
    data.update(entries=list(available.values()), saved_entries=saved)
    for job in data["jobs"]:
        if job["run_dir"]:
            path = Path(job["run_dir"])
            if path.is_relative_to(queue.folder.parent):
                parts = path.relative_to(queue.folder.parent).parts
                if len(parts) == 3:
                    job["run"] = dict(zip(("dataset", "model", "run_name"), parts))
    return _json(data)


def _job(queue, job_id):
    # Loaded on demand from a single experiment's summary.
    with transaction(queue.folder) as db:
        job = next(queue._records(db, job=job_id), None)
    if job is None:
        raise web.HTTPNotFound(text="The original queue record is unavailable.")
    return _json(job)


def _apply(queue, payload, project):
    permitted = {"save_template": {"name", "original", "version", "entry", "kwargs"},
                 "delete_template": {"original", "version"}, "add": {"entry", "kwargs"}, "update": {"job", "kwargs"}, "move": {"job", "index"},
                 "duplicate": {"job", "kwargs"}, "remove": {"job"}, "stop": {"job"}, "pause": set(), "resume": set()}
    if not isinstance(payload, dict) or type(payload.get("revision")) is not int:
        raise ValueError("Expected a queue revision")
    action = payload.pop("action", None)
    revision = payload.pop("revision")
    if not isinstance(action, str) or action not in permitted or payload.keys() != permitted[action]:
        raise ValueError("Invalid queue operation or fields")
    if any(not isinstance(payload[key], str) for key in ("job", "entry") if key in payload):
        raise ValueError("Invalid queue ID")
    found = _discover(project)
    if action in ("save_template", "delete_template"):
        if (payload["original"] is not None and not isinstance(payload["original"], str)) or (
                action == "save_template" and not isinstance(payload["name"], str)):
            raise ValueError("Invalid template name")
        with transaction(queue.folder, revision, changed=True):
            templates.change(project, found, **payload)
        return _snapshot(queue, found, project)
    if action == "add" and payload["entry"].startswith((calls.FILE_ENTRY, calls.EXPERIMENT_ENTRY)):
        spec = found.get(payload["entry"])
        if not spec:
            raise Conflict("Training definition changed or disappeared. Reopen Add training.")
        payload["spec"] = spec
    queue._change(action, expected=revision, **payload)
    return _snapshot(queue, found, project)


def _log(folder, job):
    path = folder / (job + ".log")
    if not re.fullmatch("[0-9a-f]{32}", job) or path.is_symlink() or not path.is_file():
        raise web.HTTPNotFound(text="Log is not available yet.")
    with path.open("rb") as stream:
        offset = max(0, os.fstat(stream.fileno()).st_size - 65536)
        stream.seek(offset)
        return web.Response(text=("… showing last 64 KiB …\n" if offset else "") +
                            stream.read(65536).decode(errors="replace"),
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


def add_queue_routes(app):
    project = Path.cwd()
    root = app["runs_root"].resolve()
    folder = root / ".queue"

    @lru_cache(maxsize=1)
    def queue():
        return TrainingQueue(root)

    async def read(request):
        _local(request)
        return await asyncio.to_thread(lambda: _snapshot(queue(), _discover(project), project))

    async def change(request):
        _local(request)
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            payload = await request.json()
            return await asyncio.to_thread(lambda: _apply(queue(), payload, project))
        except (TypeError, ValueError, OSError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except Conflict as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

    async def read_job(request):
        _local(request)
        job_id = request.match_info["job"]
        return await asyncio.to_thread(lambda: _job(queue(), job_id))

    async def read_log(request):
        _local(request)
        return await asyncio.to_thread(_log, folder, request.match_info["job"])

    def signature():
        if not (folder / "queue.sqlite").is_file():
            return None
        with transaction(queue().folder) as db:
            alive = reconcile(db, folder)
            revision = db.execute("SELECT revision FROM state").fetchone()[0]
            path = project / templates.FILENAME
            stamp = path.lstat().st_mtime_ns if path.exists() else None
            return revision + bool(db.total_changes), alive, stamp

    async def watch():
        last = None
        while True:
            await asyncio.sleep(1)
            try:
                current = await asyncio.to_thread(signature)
                if current != last:
                    # Share only an invalidation. Details require a local request.
                    await app["broadcaster"].broadcast({"type": "queue_updated", "payload": None})
                    last = current
            except (OSError, sqlite3.Error):
                logging.getLogger(__name__).exception("Queue watcher failed")

    async def lifecycle(_app):
        task = asyncio.create_task(watch(), name="TrainingQueueWatcher")
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    app.cleanup_ctx.append(lifecycle)
    app.router.add_get("/api/queue", read)
    app.router.add_post("/api/queue", change)
    app.router.add_get("/api/queue/{job}", read_job)
    app.router.add_get("/api/queue/{job}/log", read_log)
