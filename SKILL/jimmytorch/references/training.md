# Training and experiment contracts

Read this reference for `DynamicConfig`, `JimmyExperiment`, `JimmyTrainer`, custom trainers, resume logic, evaluation, or checkpoints.

## Configuration flow

`DynamicConfig(cls, **kwargs)` stores public attributes and builds `cls(**kwargs)`. Update it with attribute assignment or `add(**kwargs)`; remove a key with `remove(key)`.

`JimmyExperiment.start(checkpoint=None)`:

1. Builds `train_set_cfg` and `eval_set_cfg` independently. Records `test_set_cfg` for explicit testing. Keep the splits disjoint.
2. Passes the optimizer class and `optimizer_cfg.arguments()` to the model. Moves it to `Datasets.DEVICE`, optionally loads a checkpoint and initializes the optimizer.
3. Supplies that optimizer to `lr_scheduler_cfg` and builds the scheduler.
4. Resolves run/log directories, writes readable comments and architecture files, and opens `ExperimentLogger`.
5. Builds `trainer_type`, runs it synchronously, and returns the trainer.

The default run path is `Runs/{DatasetClass}/{ModelClass}/{dir_name}/`; `dir_name` defaults to a timestamp. Supplied `save_dir` and `log_dir` act as bases to which the run name is appended.

## Default experiment constants

- `n_epochs=100`
- `moving_avg=100`
- `eval_interval=1`
- `eval_unit="epoch"`
- `early_stop_lr=0.0`
- `save_dir=None`
- `log_dir=None`
- `experiment_manager_server_port=9000`
- `enable_tensorboard=False`

The trainer also accepts `progress_show_recent_steps`, `progress_refresh_interval`, and `progress_host` when added to the constants.

## Loop invariants

- Training uses `MultiThreadLoader(train_set, 3)` and smooths each declared training loss independently.
- The scheduler's `update` receives smoothed `Train/Main` after each epoch. A PyTorch scheduler without `update` is adapted from its `step` signature.
- Use a positive integer `eval_interval`. The default `eval_unit="epoch"` preserves zero-based epoch scheduling. For a long single epoch use `experiment.constants.update(n_epochs=1, eval_unit="step", eval_interval=500)`. Count completed training batches across epochs, starting at one. Each synchronized DDP step counts once across all ranks. Keep scheduler updates and LR early stopping at epoch boundaries.
- Evaluation averages each declared loss over validation batches. Every validation saves `last.pth` and a lower `Eval/Main` updates `best.pth`. The example trainers validate exactly once at the final step, including normal early stopping. Experiment runs a forward profile after successful training. Use `getProfileInputs` for custom batches.
- A positive `early_stop_lr` stops training when current learning rate drops below the threshold.
- Logger status must close as done or error, and the live client must close in `finally`.

`JimmyExperiment.test(model, test_set)` calls `testStep` and returns a pandas DataFrame with one row per batch, not per sample.

## Custom trainers

Set `experiment.trainer_type` to a compatible class for another paradigm. Preserve the constructor inputs used by `JimmyExperiment`, run directory semantics, main loss keys, logger lifecycle, and best-effort monitor boundary.

## Validation

Use a tiny synthetic dataset and model to test component construction, one optimizer step, evaluation aggregation, scheduler update, checkpoint selection, resume, error closure, and operation with no monitor service. Avoid running the downloadable MNIST example unless network access and runtime cost are in scope.

## Training queue

**Templates** manages project-local `TrainingTemplates.json`. Save a named Experiment configuration or discovered training function without launching. Keep this file with the source snapshot. **Use** opens a draft. Python’s `queue.add_experiment("SampleCNN", dir_name="trial", comments="Try a smaller batch", train_set_cfg={"batch_size": 32})` actually submits an Experiment job. The bundled SampleCNN template is available when launched from the JimmyTorch root. Embedded projects define their own templates in the outer project root. Use only declared settings. A pending `queue.update` merges individual fields of the same class. Changing class resets its arguments. Renaming or deleting a template leaves existing jobs intact.

Import `TrainingQueue` from `Training` or `JimmyTorch.Training` in an embedded checkout. Open `TrainingQueue(runs_root)` using the same resolved directory as Experiment Manager. Inspect `queue.jobs()` and `queue.history()` before submitting. Check for a separate batch launcher that may already have work scheduled.

- `queue.add(train, **kwargs)` is a real launch request. It returns a stable ID. Submit only authorized jobs, using an importable top-level function and ordinary configuration values. Keep launch code guarded against module import. Preserve the requested working directory and interpreter. Code is imported at dispatch.
- Start Experiment Manager with the project interpreter in the trusted project root. The launch directory selects code even when `Runs` is a symlink. **Add training → Experiment** maps the project constants and five independent configurations to the experiment constructor and `start()`. Forward the entire optimizer configuration using `optimizer_cfg.arguments()`. Keep test data separate. Direct configuration skips launcher-specific code, including custom schedules or post-training checks.
- **Add training → train()** statically scans every root-level `.py` file when opened. Use one undecorated, synchronous top-level `def train(run_name: str, *, comments: str, n_epochs=10)` with explicit keyword-compatible parameters. Use literal defaults or same-file constants assigned literals before the definition. No prefix or registration is needed. Reopen the form after file changes.
- `queue.register(train)` exposes other importable callables to the local GUI without launching. `add` also registers them. Avoid adding secrets to persisted arguments.
- Use `queue.move(job, 0)` for next, `queue.update(job, **changes)` for pending arguments and `queue.remove(job)` for pending removal. Re-read on conflicts. `queue.pause()` holds future launches. `queue.stop(job)` interrupts the active job and pauses the queue. Confirm the job ID and authorization before stopping.
- Check the job's `status`, `exit_code`, `error`, `run_dir` and `log_path`. A zero exit code alone does not verify scientific results. Failed jobs advance without retry. After an interrupted worker, check the surviving process and outputs before explicitly resuming pending jobs. Never remove lock files to recover ownership.

## Separate distributed lifecycle

Use `DistributedJimmyExperiment`, `DistributedJimmyTrainer`, `DistributedJimmyDataset`, and `DistributedJimmyModel` from `Distributed`. Never retrofit the original pipeline for DDP. Launch `distributed_main.py` with torchrun, on one or multiple machines with equal worker counts. Batch size is per GPU; LR scaling is explicit.

The context selects the device before construction. Preparation scope is `none`, `shared`, or `per_node`; all ranks must see the same logical dataset/order. Global rank 0 owns validation, SQLite, figures, checkpoints and overall dashboard status. Every machine's local rank 0 reports telemetry without collectives. Weight-only checkpoints do not resume optimizer/scheduler state. Fixed membership only; no gradient accumulation, multiple optimizers, or model sharding.

Run `tests/test_distributed.py`, `tests/test_legacy_compatibility.py`, and `tests/test_gpu_monitoring.py`, plus frontend checks. Distinguish CPU/two-launcher simulation results from pending real multi-machine and CUDA verification. Full interfaces and launch recipes: `docs/distributed.html`.
