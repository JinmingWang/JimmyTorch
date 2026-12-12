"""Read run histories and handle run-specific operations for the local dashboard."""
from __future__ import annotations

import asyncio
import base64
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from aiohttp import web

from . import storage
from .comparison import comparison_rows, normalize_hparams
from .constants import RUN_DB_FILENAME
from .ownership import exclusive_run, legacy_active, RunBusy
from .run_scanner import parse_hparams, resolve_run_dir, scan_run, scan_tree
from .watcher import TreeWatcher


# ---------- runs tree / summary / scalars / figures ----------

def _runs_root(request: web.Request) -> Path:
    return request.app["runs_root"]


def _resolve_run_dir_from_request(request: web.Request) -> Path:
    return resolve_run_dir(
        _runs_root(request),
        request.match_info["dataset"],
        request.match_info["model"],
        request.match_info["run"],
    )


def _open_run_db(run_dir: Path) -> Optional[Any]:
    db_path = run_dir / RUN_DB_FILENAME
    if not db_path.is_file():
        return None
    return storage.open_existing(db_path)


async def handle_tree(request: web.Request) -> web.Response:
    watcher: TreeWatcher = request.app["watcher"]
    tree = watcher.snapshot()
    if not tree.get("datasets"):
        tree = await asyncio.get_event_loop().run_in_executor(None, scan_tree, _runs_root(request))
    return await asyncio.to_thread(web.json_response, tree)


async def handle_comparison(request: web.Request) -> web.Response:
    root = _runs_root(request)
    datasets = request.app["watcher"].snapshot()["datasets"]
    if not datasets:
        datasets = (await asyncio.to_thread(scan_tree, root))["datasets"]
    return await asyncio.to_thread(lambda: web.json_response(comparison_rows(root, datasets)))


def _read(handler):
    """Snapshot the HTTP arguments before doing file I/O and encoding on a worker."""
    async def route(request: web.Request) -> web.Response:
        try:
            directory = _resolve_run_dir_from_request(request)
        except ValueError:
            return web.json_response({"error": "invalid path"}, status=400)
        async with request.app["read_slots"]:
            return await asyncio.to_thread(handler, directory, dict(request.query), _runs_root(request))
    return route


def handle_run_summary(run_dir: Path, query: dict, root: Path) -> web.Response:
    if not run_dir.is_dir():
        return web.json_response({"error": "not found"}, status=404)
    dataset, model, run = run_dir.relative_to(root.resolve()).parts
    node = scan_run(dataset, model, run, root)
    conn = _open_run_db(run_dir)
    meta: dict[str, Any] = {}
    scalar_tags: list[str] = []
    figure_tags: list[str] = []
    if conn is not None:
        try:
            meta = storage.all_meta(conn)
            scalar_tags = storage.list_scalar_tags(conn)
            figure_tags = storage.list_figure_tags(conn)
        finally:
            conn.close()
    return web.json_response({
        "node": node,
        "meta": meta,
        "hparams": parse_hparams(meta),
        "normalized_hparams": normalize_hparams(parse_hparams(meta)),
        "scalar_tags": scalar_tags,
        "figure_tags": figure_tags,
    })


def handle_run_scalars(run_dir: Path, query: dict, root: Path) -> web.Response:
    tag = query.get("tag")
    if not tag:
        return web.json_response({"error": "missing tag"}, status=400)
    max_points = _int_or_none(query.get("max_points"))
    step_min = _int_or_none(query.get("step_min"))
    step_max = _int_or_none(query.get("step_max"))
    conn = _open_run_db(run_dir)
    if conn is None:
        return web.json_response({"tag": tag, "points": []})
    try:
        rows = storage.read_scalars(
            conn, tag, step_min=step_min, step_max=step_max, max_points=max_points
        )
    finally:
        conn.close()
    return web.json_response({
        "tag": tag,
        "points": [{"step": s, "wall_time": w, "value": v} for (s, w, v) in rows],
    })


def handle_run_figures_index(run_dir: Path, query: dict, root: Path) -> web.Response:
    tag = query.get("tag")
    if not tag:
        return web.json_response({"error": "missing tag"}, status=400)
    conn = _open_run_db(run_dir)
    if conn is None:
        return web.json_response({"tag": tag, "entries": []})
    try:
        entries = storage.list_figure_index(conn, tag)
    finally:
        conn.close()
    return web.json_response({
        "tag": tag,
        "entries": [{"step": s, "wall_time": w, "mime": m} for (s, w, m) in entries],
    })


def handle_run_figure_blob(run_dir: Path, query: dict, root: Path) -> web.Response:
    tag = query.get("tag")
    step = _int_or_none(query.get("step"))
    if not tag or step is None:
        return web.Response(status=400, text="missing tag or step")
    conn = _open_run_db(run_dir)
    if conn is None:
        return web.Response(status=404)
    try:
        result = storage.read_figure_blob(conn, tag, step)
    finally:
        conn.close()
    if result is None:
        return web.Response(status=404)
    blob, mime = result
    return web.Response(body=blob, content_type=mime)


def handle_run_arch_txt(run_dir: Path, query: dict, root: Path) -> web.Response:
    conn = _open_run_db(run_dir)
    arch: Optional[str] = None
    if conn is not None:
        try:
            arch = storage.get_meta(conn, "model_arch")
        finally:
            conn.close()
    if not arch:
        legacy = run_dir / "model_arch.txt"
        if legacy.is_file():
            arch = legacy.read_text(encoding="utf-8", errors="replace")
    if not arch:
        return web.Response(status=404, text="model_arch.txt not found")
    return web.Response(text=arch, content_type="text/plain")


# ---------- run mutations: comments / star / color / delete / open folder ----------

def _write_run_meta(run_dir: Path, key: str, value: str) -> None:
    db_path = run_dir / RUN_DB_FILENAME
    if not run_dir.is_dir():
        raise web.HTTPNotFound(text="Run no longer exists")
    conn = storage.open_db(str(db_path), create_parent=False)
    try:
        storage.init_run_schema(conn)
        storage.set_meta(conn, key, value)
        if key == "comments":
            (run_dir / "comments.txt").write_text(value, encoding="utf-8")
    finally:
        conn.close()


async def handle_post_comments(request: web.Request) -> web.Response:
    try:
        run_dir = _resolve_run_dir_from_request(request)
    except ValueError:
        return web.json_response({"error": "invalid path"}, status=400)
    if not run_dir.is_dir():
        return web.json_response({"error": "not found"}, status=404)
    payload = await request.json()
    text = str(payload.get("comments", ""))
    async with request.app["metadata_lock"]:
        await asyncio.to_thread(_write_run_meta, run_dir, "comments", text)
    _broadcast_tree_change(request)
    return web.json_response({"ok": True})


async def handle_post_star(request: web.Request) -> web.Response:
    try:
        run_dir = _resolve_run_dir_from_request(request)
    except ValueError:
        return web.json_response({"error": "invalid path"}, status=400)
    if not run_dir.is_dir():
        return web.json_response({"error": "not found"}, status=404)
    payload = await request.json()
    starred = bool(payload.get("starred", False))
    async with request.app["metadata_lock"]:
        await asyncio.to_thread(_write_run_meta, run_dir, "starred", "1" if starred else "0")
    _broadcast_tree_change(request)
    return web.json_response({"ok": True, "starred": starred})


async def handle_post_color(request: web.Request) -> web.Response:
    try:
        run_dir = _resolve_run_dir_from_request(request)
    except ValueError:
        return web.json_response({"error": "invalid path"}, status=400)
    if not run_dir.is_dir():
        return web.json_response({"error": "not found"}, status=404)
    payload = await request.json()
    color = payload.get("color")
    if color is not None and not isinstance(color, str):
        return web.json_response({"error": "color must be string or null"}, status=400)
    async with request.app["metadata_lock"]:
        await asyncio.to_thread(_write_run_meta, run_dir, "color", color or "")
    _broadcast_tree_change(request)
    return web.json_response({"ok": True, "color": color})


def _delete_inactive(run_dir):
    with exclusive_run(run_dir):
        conn = _open_run_db(run_dir)
        if conn is not None:
            try:
                if legacy_active(storage.all_meta(conn)):
                    raise RunBusy("Legacy run still marked active")
            finally:
                conn.close()
        shutil.rmtree(run_dir)


async def handle_delete_run(request: web.Request) -> web.Response:
    try:
        run_dir = _resolve_run_dir_from_request(request)
    except ValueError:
        return web.json_response({"error": "invalid path"}, status=400)
    if not run_dir.is_dir():
        return web.json_response({"error": "not found"}, status=404)
    payload = await request.json()
    token = str(payload.get("confirm_token", ""))
    expected = _delete_token(request.match_info)
    if token != expected:
        return web.json_response(
            {"error": "confirmation token mismatch", "expected_token": expected}, status=403
        )
    live = await request.app["live_state"].get_snapshot()
    active_dir = (live["run"] or {}).get("run_dir")
    if active_dir and Path(active_dir).resolve() == run_dir and live["connected"]:
        raise web.HTTPConflict(text="The trainer is still connected")
    try:
        async with request.app["metadata_lock"]:
            await asyncio.to_thread(_delete_inactive, run_dir)
    except RunBusy as exc:
        raise web.HTTPConflict(text=str(exc)) from exc
    except FileNotFoundError as exc:
        raise web.HTTPNotFound(text="Run no longer exists") from exc
    _broadcast_tree_change(request)
    return web.json_response({"ok": True})


async def handle_get_delete_token(request: web.Request) -> web.Response:
    return web.json_response({"confirm_token": _delete_token(request.match_info)})


async def handle_open_folder(request: web.Request) -> web.Response:
    try:
        run_dir = _resolve_run_dir_from_request(request)
    except ValueError:
        return web.json_response({"error": "invalid path"}, status=400)
    if not run_dir.is_dir():
        return web.json_response({"error": "not found"}, status=404)
    opener = _pick_folder_opener()
    if opener is None:
        return web.json_response({"error": "no opener available"}, status=501)
    try:
        subprocess.Popen(  # noqa: S603 - trusted arg vector
            [opener, str(run_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        return web.json_response({"error": str(e)}, status=500)
    return web.json_response({"ok": True})


def _pick_folder_opener() -> Optional[str]:
    if sys.platform == "darwin":
        return "open"
    if sys.platform.startswith("win"):
        return "explorer"
    for candidate in ("xdg-open", "gio"):
        if shutil.which(candidate):
            return candidate
    return None


def _delete_token(match_info) -> str:
    raw = f"{match_info['dataset']}/{match_info['model']}/{match_info['run']}"
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def _broadcast_tree_change(request: web.Request) -> None:
    request.app["watcher"].refresh()


def _int_or_none(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def add_run_routes(app: web.Application) -> None:
    # Parallel SQLite iterators contend for the GIL on each row. Bound them so
    # other HTTP handlers and telemetry keep getting scheduled during a refresh.
    app["read_slots"] = asyncio.Semaphore(2)
    app["metadata_lock"] = asyncio.Lock()
    # tree + per-run
    app.router.add_get("/api/tree", handle_tree)
    app.router.add_get("/api/comparison", handle_comparison)
    app.router.add_get("/api/runs/{dataset}/{model}/{run}/summary", _read(handle_run_summary))
    app.router.add_get("/api/runs/{dataset}/{model}/{run}/scalars", _read(handle_run_scalars))
    app.router.add_get("/api/runs/{dataset}/{model}/{run}/figures", _read(handle_run_figures_index))
    app.router.add_get("/api/runs/{dataset}/{model}/{run}/figure_blob", _read(handle_run_figure_blob))
    app.router.add_get("/api/runs/{dataset}/{model}/{run}/arch_txt", _read(handle_run_arch_txt))
    app.router.add_get("/api/runs/{dataset}/{model}/{run}/delete_token", handle_get_delete_token)
    app.router.add_post("/api/runs/{dataset}/{model}/{run}/comments", handle_post_comments)
    app.router.add_post("/api/runs/{dataset}/{model}/{run}/star", handle_post_star)
    app.router.add_post("/api/runs/{dataset}/{model}/{run}/color", handle_post_color)
    app.router.add_post("/api/runs/{dataset}/{model}/{run}/open_folder", handle_open_folder)
    app.router.add_delete("/api/runs/{dataset}/{model}/{run}", handle_delete_run)
