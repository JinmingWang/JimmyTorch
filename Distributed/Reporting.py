"""HTTP-only reporting. Background workers never call distributed collectives."""
import json
import threading
import urllib.request
from Training.ExperimentManager.client import ExperimentManagerClient, _sampleSystem


class DistributedRunClient(ExperimentManagerClient):
    def __init__(self, *args, run_id, topology, **kwargs):
        self.topology = topology
        super().__init__(*args, run_id=run_id, **kwargs)

    def _registration(self):
        return dict(super()._registration(), topology=self.topology)

    def sampleSystem(self):
        # The local node reporter supplies primary-machine telemetry too.
        return {}


class NodeReporter:
    def __init__(self, host, port, run_id, node_id, device_assignments, refresh_interval=1.0):
        self.url = f"http://{host}:{port}/api/ingest/node"
        self.run_id = run_id
        self.node_id = node_id
        self.device_assignments = device_assignments
        self.refresh_interval = refresh_interval
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.reportLoop, name="NodeTelemetry", daemon=True)
        self.thread.start()

    def reportLoop(self):
        while not self.stop_event.is_set():
            try:
                payload = {"run_id": self.run_id, "node_id": self.node_id,
                           "system": _sampleSystem(self.device_assignments)}
                if self.stop_event.is_set():
                    return
                request = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=1.5) as response:
                    response.read()
            except Exception:
                pass  # Optional telemetry must never interrupt model training.
            self.stop_event.wait(self.refresh_interval)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
