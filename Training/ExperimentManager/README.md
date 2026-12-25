# Experiment Manager maintenance and recovery

## Training queue

**Templates** manages project-local `TrainingTemplates.json`. Save a named Experiment configuration or discovered training function without launching. Keep this file with the source snapshot. **Use** opens a draft. Python’s `queue.add_experiment("SampleCNN", dir_name="trial", comments="Try a smaller batch", train_set_cfg={"batch_size": 32})` actually submits an Experiment job. The bundled SampleCNN template is available when launched from the JimmyTorch root. Embedded projects define their own templates in the outer project root. Use only declared settings. A pending `queue.update` merges individual fields of the same class. Changing class resets its arguments. Renaming or deleting a template leaves existing jobs intact.

On localhost, select **Training Queue** on the right edge of **Current Training**.
The badge counts waiting jobs. Open the queue to manage pending calls, then
select **Current Training** on the left to return to live metrics and controls
for the running job. **Terminal Log** opens the latest output. Queue dialogs
keep the background page in place while the parameter columns scroll.
Double-click a queue job's run name in **Run Tree** to access **Training log**
or **Queue similar**.

Start the server in the trusted project root with the project's interpreter.
**Add training** opens the [six-column Experiment editor](../../docs/training.html#experiment-editor)
when a compatible project configuration is available. The worker constructs
the project experiment and calls `start()`. The test configuration is recorded
separately. Use **train()** for custom setup or evaluation. This option scans
the `.py` files directly in that directory without
importing them. The working directory selects the code, while `--runs-root`
selects the shared queue and records. Reopen the form to refresh signatures.
See the [entry point format](../../docs/training.html#train-entry) and
[working example](../../main.py). Only submit code you trust. The worker
imports the selected module when it dispatches a job.

[Python quick start](../../docs/training.html#queue) · [Dashboard guide](../../docs/experiment-manager.html#queue)

The worker owns scheduling independently of aiohttp. Each local, resolved
`Runs` folder has its own `.queue/queue.sqlite`, `worker.log` and
`<job-id>.log` files. Use a trusted folder with process locks. Keep the
registered interpreter and code directory available. Jobs inherit the worker
environment with recorded overrides for `CUDA_VISIBLE_DEVICES`,
`CUDA_DEVICE_ORDER`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`MKL_THREADING_LAYER` and `PYTHONPATH`. Job arguments and logs are stored
locally in plain text.

After a worker crash, inspect `TrainingQueue().history()`, the job log and
experiment outputs. If the child survives, wait for it to exit. A lost worker
leaves the uncertain attempt interrupted and pauses further launches.
`resume()` or **Resume** starts pending work. It never repeats an interrupted
job. Leave the lock files in place. After a reboot with pending work, use
**Resume** to restart dispatch. A training function that fails before opening
its logger has no run in the tree. Check its log through Python or the
dashboard's launch error message.

## Run ownership

A new execution registers a unique ID. The dashboard follows one execution at a time.
Learning rate changes stay pending until that trainer acknowledges applying the command.
An older trainer can continue logging locally when another takes over. Clients without
IDs can report directory-scoped telemetry but cannot change the learning rate.
After a server restart the next active reporter may reconnect. A disconnected reporter
does not have permission to displace a different registered owner.

Keep each run's output in a dedicated directory on a filesystem supporting process
locks. A writer holds locks on the log and checkpoint directories through profiling.
The monitor checks these locks again during deletion. Lock files under
`.monitor-locks` are permanent and harmless. Never unlink them to unlock a run.
Wait for the writer and its processes to exit. The OS releases the lock even on a crash.
A crashed run can retain its last status. Old logs without the lock protocol marked
training or evaluating stay protected. Verify the old processes have exited, back up
the whole directory including SQLite sidecars, then move it aside offline and use a
new name. Avoid concurrent use with older writers that cannot observe locks.
Deletion targets the selected log directory, including checkpoints stored inside it.

## Reusing a run name

Set `experiment.run_mode` before `start()` or use the logger's keyword `mode`.

- `new` (default) refuses nonempty outputs. Training from a checkpoint under a
  fresh name starts independent history.
- `resume` requires the existing log database and an explicit checkpoint for
  experiment startup. The trainer loads model weights as usual. Optimizer and
  scheduler state are not reconstructed by the monitor. Existing checkpoints can
  be updated. The next local step 1 is recorded after the largest stored scalar
  or figure step. Live progress and throughput refer to the current execution.
  Creation time and prior samples survive. Previous close time, error and profile
  are cleared until this execution writes its own.
- `replace` moves existing run directories into sibling
  `.monitor-archive/<id>/<run>` directories and starts fresh. The archive retains
  checkpoints, figures and metadata. To restore, stop all writers, move the new
  outputs aside and restore matching archived directories together. Separate
  checkpoint and log volumes can require manual recovery after a partial move.

## Dashboard behavior

The UI refreshes open active runs every ten seconds. A committed close time
invalidates the run's cached histories, summary and figure indices. Profile
changes invalidate the comparison and summary. Use **Refresh** after editing an
old database outside the monitor. A refresh keeps the selection, markers, zoom
and current comment draft. Save comments before switching runs.

On desktop, **Run Tree** fills the pinned sidebar. Check the box on the right
to plot a run. The box shows the run's marker while checked. A new filter
expands matching datasets and models. Use the arrows to fold them while
searching. Clearing the filter restores the previous tree layout. Group
checkboxes still affect the entire group.

The dashboard and **Compare models** share the same search syntax. Each term
matches part of a dataset, model or run name, ignoring case. Select **Search
tips** below the search box for examples.

| Filter | Matches |
| --- | --- |
| `mnist cnn` or `mnist & cnn` | Both terms, even in different names of the same run |
| `cnn \| mlp` | Either term |
| `mnist !debug` | MNIST runs without “debug” anywhere in the three names |
| `model:(cnn \| mlp) !run:debug` | CNN or MLP models, excluding runs with “debug” in the run name |
| `dataset:mnist run:"fold 1"` | A dataset containing “mnist” and a run name containing the phrase “fold 1” |

`!` (`NOT`) takes precedence over `&` (`AND` or a space), then `|` (`OR`).
Use parentheses to group terms and double quotes to search for literal text
such as `"R&D"` or `"and"`.

Click a name to select a run. Double-click it or press Enter to open **Run Info**
beside the tree. The charts shift right to make room. The panel points to the
selected run, matches the tree's height and scrolls independently. Click another
name to switch runs. Press Esc or use the close button to dismiss the panel.
On narrow touchscreens, tap a name to view details and close to return to the tree.

**Run Info** contains the run's actions and **Comments**. Use **Star** to
highlight the name in bold with a gold line in the tree. The menu switches
between the training, validation and test sets, model, LR scheduler, **META**
and **Other**. The selection carries over when you inspect another run.
**META** shows wall-clock duration from creation to close, including any pause
before a resume. It updates while the writer is active. Missing or inconsistent
timestamps appear as a dash.

Use **−** to collapse a curve or figure. The other cards move up in order.
Open **Collapsed** in the group heading to restore individual cards or choose
**Restore all**. The monitor saves collapsed curves by tag and figures by tag
and run in `curves.collapsedCards`. A curve's interactive zoom survives
collapsing and restoring the card within the same dashboard session.

Each run has a color and a marker shape shared by the tree, curve legends,
scalar plots and model comparisons. Choose **Marker** in **Run Info** to change
either. **Auto** assigns shapes across the full tree, giving similar colors
different shapes where possible. Filtering and checking runs preserve those
assignments. The dashboard
saves manual choices in `tree.markers`. Hover over a run or a legend row to
highlight its curves without changing the checked runs.

In **Compare models**, the Y controls sit to the left of the plot and the X
controls below it. In narrow panels, the Y controls move above the plot.
Each axis includes its own objective when
**Pareto frontier** is on. Choose **Runs** on X for vertical bars or on Y for
horizontal bars. Scatter points, bar ends, tooltips and table headings all show
the same run markers.

On scalar plots, markers appear at the cursor, Start, End and both edges of
the visible step range. Coincident positions share one marker. Zooming and panning move the
edge markers. A shorter run stops at its own endpoints. Between samples, the
marker follows the drawn segment while the legend reports the nearest sample.

The browser coalesces pending writes. The server checks the last seen values
of edited keys in one transaction. If a save fails, keep the tab open and
use **Retry**. If another
tab changed the same key, copy your draft, reload and reconcile the newer value.
All notes share one key. An older server accepts flat settings patches without
the two-tab check. Restart the monitor at a convenient training break and reload
the page to enable the new server behavior. Restarting the monitor does not
upgrade a trainer already running. Launch new trainers from the matching code.

**Skip** counts plotted points separately for each run before the bias-corrected
moving average and axis fitting. The chart keeps short histories (up to 500
records) and sparse epoch logs intact. For longer logs where most recent steps
are consecutive, each occupied 500-step interval contributes a point, with the
first and last endpoints preserved. At this transition the plotted count can
decrease. A large Skip can temporarily hide a growing run. Lower it to see more
points. Skipping never changes the database or comparison values.

Comparison metrics use retained observations. The newest 200 per tag are exact
under the default 10,000-row cap. A uniform random older row is removed on each
overflow. Last means greatest step with the newest row breaking ties. Lowest
and Highest include all retained observations. Exact-step, last-N, common-step
and trapezoidal area calculations use the last finite observation per step.
The UI shows each area interval. Interpolation between retained observations
can span gaps. Lifetime extrema would require additional data unavailable for
historical runs, so they are deliberately omitted.

## Maintenance map

| Responsibility | Source |
| --- | --- |
| Registration, command acknowledgement, expiry | `client.py`, `live_state.py`, `Distributed/Reporting.py` |
| HTTP, WebSocket and run reads | `server.py`, `run_routes.py`, `watcher.py` |
| Writer locks, lifecycle and retention | `ownership.py`, `logger.py`, `storage.py` |
| Parameter normalization and retained statistics | `comparison.py`, `frontend/src/comparison/` |
| Tree, preferences, persistence and cache | `frontend/src/state/{runTree,preferences,saves,runData}.ts` |
| Charts and synchronized figures | `frontend/src/section2_manage/curves/` |
| Notes and component styles | `frontend/src/section2_manage/NotesSection.tsx`, `frontend/src/styles/manage/` |

## Verification record · 12 December 2026

The local baseline was 7350080 with 28 pending frontend changes. The workload
used four runs, four tags, 10,000 rows per tag, one active writer, three
completed histories, and a comparison request every second. Chrome measured
status responses during an 11-second window on a disposable loopback server.

| Measurement | Before | After |
| --- | ---: | ---: |
| Scalar requests | 16 | 4 |
| Requests for completed histories | 12 | 0 |
| Encoded scalar response bytes | 12,304,168 | 3,076,042 |
| Status p95 / peak in ms | 1.6 / 189.4 | 1.6 / 6.1 |
| Median four-tag write at 9,000 in ms | 0.531 | 0.521 |
| Median four-tag write at 10,000 in ms | 4.195 | 0.852 |
| Synthetic CPU steps/s below cap | 1,422 | 1,453 |
| Synthetic CPU steps/s at cap | 226 | 961 |

The write test uses 120 iterations of a single-thread CPU linear layer.
At capacity the SQLite deletion averaged 3.609 ms per batch before indexed
random selection and 0.240 ms after. WAL mode, synchronous settings and the
commit per batch are unchanged. These are single local runs. Peak timing varies
with scheduling. End-to-end Teeth training throughput was not measured.

The root test suite with optional Teeth integration passed 178 tests. Six
CUDA-dependent tests were skipped. CPU/Gloo ran locally. Physical multi-host
training and two-GPU CUDA still need hardware validation. Existing aiohttp app
key warnings and test-time state replacement warnings remain. The clean frontend
build passed 31 tests. Chrome checked successful and failed completion, delayed
profiles, conflicting edits, timeouts, both themes, live telemetry, sticky
header, controls, Skip, log zoom/reset, Pareto, grouped bars, parameter differences,
synchronized figures and curve/grid PNG exports.

The following checks require the local test and benchmark directories, which
are excluded from Git. Use the training environment with pytest, aiohttp, PyTorch and
matplotlib. Set `JIMMYTORCH_TEETH_TRAINER` to the external Trainer.py and add
the parent of JimmyTorch to `PYTHONPATH` for the optional five Teeth cases.
The browser workload needs Playwright resolvable by Node and Chromium installed.
Set `CHROME_BIN` if using a local Chrome executable. The workload serves only
temporary synthetic data and requires no existing dashboard.

```sh
python -m pytest -q
(cd Training/ExperimentManager/frontend && npm ci && npm test && npm run build)
python benchmarks/monitor.py /tmp/monitor-results --mode regression
python benchmarks/monitor.py /tmp/monitor-results --mode failure
python benchmarks/monitor.py /tmp/monitor-results --mode bench
```

The Teeth host project keeps two integration files outside JimmyTorch Git.
`TrainEvalTest/Experiment.py` reserves both outputs before writing and avoids
an initial checkpoint overwrite on resume. `TrainEvalTest/Trainer.py` retains
per-batch logging, closes owned figures and finalizes progress and errors. Keep
these files with the host project when moving the checkout. Their reviewed SHA-256
digests are recorded below.

```text
81c4ab905a2a957ce1a329b7be389b7480526ba7f6ecc52ab43246578578a88b  TrainEvalTest/Experiment.py
96c4e04424ad8cbfd7c4b5cf7028dc8ae82c279fa32709b935362606ebdcf38a  TrainEvalTest/Trainer.py
```
