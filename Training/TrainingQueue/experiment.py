"""Validate a saved Experiment configuration and dispatch it in the job process."""
from __future__ import annotations

import importlib
from pathlib import Path

from . import calls
from .catalog import BASE, GROUPS


def _values(fields, values):
    editable = []
    for field in fields:
        if field["kind"] != "code":
            editable.append(field)
        elif field["required"]:
            raise ValueError(f"{field['name']} requires a Python training function")
    return calls.bind({"fields": editable}, values, browser=True)


def bind_experiment(spec, changes, previous=None):
    if not isinstance(changes, dict) or changes.keys() - {*GROUPS, "dir_name", "comments", "constants"}:
        raise ValueError("Unknown experiment parameter")
    data = dict(previous or {})
    for name, patch in changes.items():
        if name == "constants":
            if not isinstance(patch, dict):
                raise ValueError("Expected experiment constants")
            data[name] = {**data.get(name, {}), **patch}
        elif name in GROUPS:
            if not isinstance(patch, dict):
                raise ValueError(f"Expected a configuration for {name}")
            current = data.get(name, {})
            cls = patch.get("cls", current.get("cls", spec["experiment"]["groups"][name]["selected"]))
            if "args" in patch:
                if not isinstance(patch["args"], dict) or patch.keys() - {"cls", "args"}:
                    raise ValueError(f"Invalid arguments for {name}")
                args = patch["args"]
            else:
                args = {k: v for k, v in patch.items() if k != "cls"}
            # Changing class must never carry arguments from the previous class.
            prior = current.get("args", {}) if current.get("cls") == cls else {}
            data[name] = {"cls": cls, "args": {**prior, **args}}
        else:
            data[name] = patch
    layout = spec["experiment"]
    result = _values(spec["fields"], {k: data[k] for k in ("dir_name", "comments") if k in data})
    constants = _values(layout["constants"], data.get("constants", {}))
    for name in ("n_epochs", "moving_avg", "eval_interval"):
        if name in constants and constants[name] < 1:
            raise ValueError(f"{name} must be positive")
    if not 1 <= constants.get("experiment_manager_server_port", 9000) <= 65535:
        raise ValueError("Invalid Experiment Manager port")
    result["constants"] = constants
    for name, group in layout["groups"].items():
        selected = data.get(name, {"cls": group["selected"], "args": {}})
        if not isinstance(selected, dict) or selected.keys() != {"cls", "args"}:
            raise ValueError(f"Select a class for {name}")
        cls = selected["cls"]
        if not isinstance(cls, str) or cls not in group["choices"]:
            raise ValueError(f"Unknown class for {name}")
        args = _values(group["choices"][cls], selected["args"])
        if name.endswith("_set_cfg") and args.get("batch_size", 1) <= 0:
            raise ValueError(f"{name} batch size must be positive")
        if name == "optimizer_cfg":
            if args.get("lr", 0) < 0:
                raise ValueError("Learning rate cannot be negative")
            if "betas" in args and (len(args["betas"]) != 2 or any(
                    type(x) not in (int, float) or not 0 <= x < 1 for x in args["betas"])):
                raise ValueError("betas needs two numbers in [0, 1)")
        result[name] = {"cls": cls, "args": args}
    return result


def start(experiment_cls, spec, args):
    """Only resolve classes from the server catalog, after the worker claims the job."""
    config = bind_experiment(spec, args)
    experiment = experiment_cls(comments=config["comments"], dir_name=config["dir_name"])
    experiment.constants.update(config["constants"])
    config_type = type(experiment.model_cfg)
    for name in GROUPS:
        selected = config[name]
        module_name, _, symbol = selected["cls"].rpartition(".")
        bundled = name == "optimizer_cfg" and module_name == "Optimizers"
        if bundled and (Path(spec["cwd"]) / "JimmyTorch").resolve() == BASE:
            module_name = "JimmyTorch.Optimizers"
        module = importlib.import_module(module_name)
        if bundled and Path(module.__file__).resolve().parent != BASE / "Optimizers":
            raise ImportError(f"Expected {symbol} in JimmyTorch's Optimizers directory")
        cls = getattr(module, symbol)
        if name != "optimizer_cfg":
            folder = "Models" if name == "model_cfg" else "Datasets"
            if not Path(module.__file__).resolve().is_relative_to(Path(spec["cwd"]) / folder):
                raise ImportError(f"Expected {symbol} in the project's {folder} directory")
            base = "JimmyModel" if name == "model_cfg" else "JimmyDataset"
            if not any(parent.__name__ == base for parent in cls.__mro__[1:]):
                raise TypeError(f"{symbol} must inherit from {base}")
        original = getattr(experiment, name, None)
        # Keep dynamic defaults supplied by the project for the same class.
        if original is not None and original.cls is cls:
            original.add(**selected["args"])
        else:
            setattr(experiment, name, config_type(cls, **selected["args"]))
    return experiment.start()
