"""Execution ownership, telemetry expiry and learning-rate command state."""
from __future__ import annotations

import asyncio
import copy
import time
import uuid
from typing import Optional

from aiohttp import web


class LiveState:
    """Latest snapshot of the currently registered training run.

    Only one run is considered "live" at a time (the last one that registered).
    Historical runs are read from their SQLite files by later-stage endpoints.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.registration: Optional[dict] = None
        self.snapshot: dict = self._empty_snapshot()
        self.pending_learning_rate: Optional[float] = None
        self._command = None
        self._retired = set()
        self.last_update = None
        self.telemetry_timeout = 10.0

    @staticmethod
    def _empty_snapshot() -> dict:
        return {
            "status": "idle",
            "connected": False,
            "run": None,
            "progress": {
                "overall": 0,
                "total": 0,
                "percent": 0.0,
                "epoch": 0,
                "epochs": 0,
                "step": 0,
                "steps_per_epoch": 0,
                "elapsed": 0.0,
                "rate": 0.0,
                "remaining": None,
            },
            "metrics": {},
            "custom_fields": [],
            "learning_rate": {"applied": None, "pending": None},
            "system": {},
            "nodes": [],
            "server_time": time.time(),
        }

    async def register(self, payload: dict) -> None:
        async with self._lock:
            if payload.get("run_id") and self.registration and payload["run_id"] == self.registration.get("run_id"):
                return  # A reconnect must not reset progress or other node readings.
            active = self.registration or {}
            previous = active.get("run_id")
            incoming = payload.get("run_id")
            if incoming and incoming in self._retired:
                raise web.HTTPConflict(text="Execution already superseded")
            if previous and not incoming and self.snapshot["status"] not in ("done", "error"):
                raise web.HTTPConflict(text="A named execution owns the monitor")
            if payload.get("reconnect") and self.registration:
                # After a restart an older reporter may reconnect first.
                newer = (active.get("reconnect") and payload.get("start_time", 0)
                         > active.get("start_time", 0))
                if not newer:
                    raise web.HTTPConflict(text="A different execution owns the monitor")
            if previous:
                self._retired.add(previous)
            self._command = None
            self.registration = payload
            self.last_update = time.time()
            self.telemetry_timeout = max(10.0, 3 * float(payload.get("telemetry_interval", 1)))
            self.snapshot = self._empty_snapshot()
            self.snapshot["connected"] = True
            self.snapshot["status"] = "idle"
            self.snapshot["run"] = {
                "id": payload.get("run_id"),
                "dataset": payload.get("dataset"),
                "model": payload.get("model"),
                "run_name": payload.get("run_name"),
                "run_dir": payload.get("run_dir"),
            }
            if payload.get("queue_job_id"):
                self.snapshot["run"]["queue_job_id"] = payload["queue_job_id"]
            node_map = {}
            for worker in payload.get("topology", []):
                node_id = str(worker["node_id"])
                node = node_map.setdefault(node_id, {"node_id": node_id, "hostname": worker["hostname"],
                    "ranks": [], "system": {"gpus": None}, "received_at": None, "connected": False})
                node["ranks"].append(worker["rank"])
            self.snapshot["nodes"] = sorted(node_map.values(), key=lambda node: min(node["ranks"]))
            self.snapshot["progress"]["epochs"] = int(payload.get("epochs", 0) or 0)
            self.snapshot["progress"]["steps_per_epoch"] = int(payload.get("steps_per_epoch", 0) or 0)
            self.snapshot["progress"]["total"] = int(payload.get("total_steps", 0) or 0)
            self.snapshot["custom_fields"] = list(payload.get("custom_fields") or [])
            self.pending_learning_rate = None
            self.snapshot["learning_rate"]["pending"] = None

    def checkRun(self, payload):
        active_id = (self.registration or {}).get("run_id")
        if active_id != payload.get("run_id"):
            raise web.HTTPConflict(text="Telemetry belongs to another run")
        if not active_id and self.registration and self.registration.get("run_dir") != payload.get("run_dir"):
            raise web.HTTPConflict(text="Legacy telemetry belongs to another directory")
        if self.snapshot["status"] in ("done", "error"):
            raise web.HTTPConflict(text="Run has finished")

    def snapshotNow(self):
        snapshot = copy.deepcopy(self.snapshot)
        now = time.time()
        terminal = snapshot["status"] in ("done", "error")
        for node in snapshot["nodes"]:
            node["connected"] = bool(not terminal and node["received_at"] is not None
                                     and now - node["received_at"] < self.telemetry_timeout)
        if self.last_update is not None:
            snapshot["connected"] = not terminal and now - self.last_update < self.telemetry_timeout
        snapshot["server_time"] = now
        return snapshot

    async def applyNode(self, payload):
        async with self._lock:
            self.checkRun(payload)
            if not payload.get("run_id") or self.snapshot["status"] in ("done", "error"):
                raise web.HTTPConflict(text="No active distributed run")
            node = next((node for node in self.snapshot["nodes"]
                         if node["node_id"] == str(payload.get("node_id"))), None)
            if node is None:
                raise web.HTTPBadRequest(text="Unknown node")
            system = payload.get("system")
            if not isinstance(system, dict):
                raise web.HTTPBadRequest(text="system must be an object")
            node["system"] = system
            node["received_at"] = time.time()
            if 0 in node["ranks"]:
                self.snapshot["system"] = system
            return self.snapshotNow()

    def _merge(self, payload):
        self.last_update = time.time()
        self.snapshot["progress"].update(payload.get("progress", {}))
        for key in ("system", "metrics"):
            if key in payload:
                self.snapshot[key] = payload[key]
        if "learning_rate" in payload:
            lr = payload["learning_rate"]
            self.snapshot["learning_rate"]["applied"] = lr.get("applied")
            if self._command and lr.get("applied_command") == self._command:
                self._clear_lr()

    async def apply_update(self, payload: dict) -> dict:
        async with self._lock:
            self.checkRun(payload)
            self._merge(payload)
            self.snapshot["status"] = payload.get("status", self.snapshot["status"])
            return self.snapshotNow()

    async def apply_status(self, status: str, payload=None) -> dict:
        return await self.apply_update(dict(payload or {}, status=status))

    async def apply_finish(self, status: str = "done", payload=None) -> dict:
        async with self._lock:
            self.checkRun(payload or {})
            if status not in ("done", "error"):
                raise web.HTTPBadRequest(text="Invalid final status")
            self._merge(payload or {})
            self.snapshot["status"] = status
            self.snapshot["connected"] = False
            self._clear_lr()
            return self.snapshotNow()

    def _clear_lr(self):
        self._command = None
        self.pending_learning_rate = None
        self.snapshot["learning_rate"]["pending"] = None

    async def set_pending_lr(self, lr: float, payload: dict) -> None:
        async with self._lock:
            self.checkRun(payload)
            if not payload.get("run_id") or not self.snapshotNow()["connected"]:
                raise web.HTTPConflict(text="Select an active identified execution")
            self._command = uuid.uuid4().hex
            self.pending_learning_rate = float(lr)
            self.snapshot["learning_rate"]["pending"] = float(lr)

    async def consume_pending_lr(self, payload):
        async with self._lock:
            self.checkRun(payload)
            result = {"pending": self.pending_learning_rate, "command": self._command}
            # New clients deduplicate by command ID and confirm actual application.
            if not (self.registration or {}).get("acknowledge_lr"):
                self._clear_lr()
            return result

    async def get_snapshot(self) -> dict:
        async with self._lock:
            return self.snapshotNow()
