"""Validation timing shared by the single-process and distributed examples."""

import inspect
import os

EVAL_UNITS = ("epoch", "step")


def validate_eval_schedule(unit, interval):
    if unit not in EVAL_UNITS:
        raise ValueError("eval_unit must be 'epoch' or 'step'")
    if type(interval) is not int or interval < 1:
        raise ValueError("eval_interval must be a positive integer")


def trainer_options(constants, trainer_type):
    """Check the schedule before loading data and support existing epoch-only trainers."""
    options = dict(constants)
    unit = options.get("eval_unit", "epoch")
    validate_eval_schedule(unit, options.get("eval_interval", 1))
    parameters = inspect.signature(trainer_type).parameters
    if "eval_unit" not in parameters and not any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
        if unit == "step":
            raise ValueError("This trainer must accept eval_unit to validate by step")
        options.pop("eval_unit", None)
    options["progress_port"] = options.pop("experiment_manager_server_port")
    return options


def evaluation_due(unit, interval, *, epoch, step, epoch_end, final_epoch):
    """Epochs are zero-based for compatibility. Steps count completed training batches."""
    if epoch_end and final_epoch:
        return True
    if unit == "step":
        return step % interval == 0
    return epoch_end and epoch % interval == 0


def validate_and_save(trainer, pm, tm, best_loss):
    """Run on the training process or on rank zero at a validation boundary."""
    from .ExperimentManager import STATUS_EVALUATING, STATUS_TRAINING

    logger = trainer.exp_logger
    if logger is not None:
        logger.set_status(STATUS_EVALUATING)
    pm.set_status(STATUS_EVALUATING)
    losses = trainer.evaluate(trainer.eval_set, pm=pm, tm=tm)
    if tm is not None:
        tm.log(pm.overall_progress, **losses)
    if logger is not None:
        logger.log_scalars(pm.overall_progress, **losses)
        logger.set_status(STATUS_TRAINING)
    pm.set_status(STATUS_TRAINING)

    os.makedirs(trainer.save_dir, exist_ok=True)
    if losses["Eval/Main"] < best_loss:
        best_loss = losses["Eval/Main"]
        trainer.model.saveTo(os.path.join(trainer.save_dir, "best.pth"))
    trainer.model.saveTo(os.path.join(trainer.save_dir, "last.pth"))
    return best_loss
