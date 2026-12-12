# Experiment Manager maintenance and recovery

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
