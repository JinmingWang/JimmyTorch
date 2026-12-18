"""Describe ordinary Python calls without pickling objects or importing user code in the GUI."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

from .._evaluation import EVAL_UNITS, validate_eval_schedule


FILE_ENTRY = "file-"
EXPERIMENT_ENTRY = "experiment-"


def pack(value):
    if isinstance(value, Path):
        return {"$path": str(value)}
    if isinstance(value, tuple):
        return {"$tuple": [pack(item) for item in value]}
    if isinstance(value, list):
        return [pack(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Queue dictionaries require string keys")
        return {"$dict": {k: pack(v) for k, v in value.items()}}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot queue {type(value).__name__}. Pass configuration values and build objects inside train().")


def unpack(value):
    if isinstance(value, list):
        return [unpack(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$path" in value:
        return Path(value["$path"])
    if "$tuple" in value:
        return tuple(unpack(item) for item in value["$tuple"])
    return {k: unpack(v) for k, v in value["$dict"].items()}


def dumps(value):
    return json.dumps(pack(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def loads(text):
    return unpack(json.loads(text))


def field(name, default=inspect.Parameter.empty, annotation=""):
    required = default is inspect.Parameter.empty
    default = None if required else default
    hint = annotation.strip("'").split(" | ")[0].split("[")[0]
    kinds = {"int": "int", "float": "float", "bool": "bool", "str": "str", "Path": "path", "pathlib.Path": "path",
             "list": "json", "tuple": "tuple", "dict": "json"}
    kind = kinds.get(hint, kinds.get(type(default).__name__, "auto"))
    if isinstance(default, Path):
        kind = "path"
    return dict(name=name, required=required, default=default, kind=kind,
                nullable=(not required and default is None) or "None" in annotation)


def training_fields(fields):
    """Recognize the schedule in training calls and constants only, never in model or dataset arguments."""
    by_name = {f["name"]: f for f in fields}
    unit = by_name.get("eval_unit")
    if unit and unit["default"] in EVAL_UNITS and "eval_interval" in by_name:
        unit["choices"] = list(EVAL_UNITS)
    return fields


def describe(train, kwargs=None):
    if (not inspect.isfunction(train) or train.__qualname__ != train.__name__
            or not train.__name__.isidentifier() or inspect.iscoroutinefunction(train)
            or inspect.isgeneratorfunction(train) or inspect.isasyncgenfunction(train)):
        raise TypeError("Queue a synchronous top-level function from an importable Python file, e.g. queue.add(train, ...)")
    module = sys.modules.get(train.__module__)
    path = getattr(module, "__file__", None)
    if not path or not Path(path).is_file() or getattr(module, train.__name__, None) is not train:
        raise ValueError("Define train in an importable .py module and import it before queueing")
    source = Path(path).resolve()
    name = train.__module__
    if name == "__main__":
        name = getattr(module.__spec__, "name", None) or source.stem
    if not all(part.isidentifier() for part in name.split(".")):
        raise ValueError("Use an importable Python module name")
    root = source.parent
    for _ in range(name.count(".") + (source.name == "__init__.py")):
        root = root.parent
    sig = inspect.signature(train)
    fields = []
    for param in sig.parameters.values():
        if param.kind == param.POSITIONAL_ONLY:
            raise TypeError("Queued training parameters must accept keywords")
        if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            fields.append(field(param.name, param.default, inspect.formatannotation(param.annotation)))
    if kwargs is not None:
        sig.bind(**kwargs)
        # For **kwargs only expose keys explicitly supplied by the Python caller.
        names = {field["name"] for field in fields}
        for key in sorted(kwargs.keys() - names):
            fields.append(field(key))
    return specification(name, train.__name__, source, root, Path.cwd(), fields)


def specification(name, function, source, root, cwd, fields):
    # Never persist a whole environment (which can include credentials).
    env = {key: os.environ.get(key) for key in
           ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "MKL_THREADING_LAYER", "PYTHONPATH")}
    spec = dict(module=name, function=function, source=str(source), root=str(root),
                cwd=str(cwd), python=sys.executable, fields=training_fields(fields), env=env)
    spec["id"] = fingerprint(spec)
    return spec


def fingerprint(spec):
    return hashlib.sha256(dumps(spec).encode()).hexdigest()[:24]


def public_entry(spec):
    return {k: spec[k] for k in ("id", "module", "function", "fields", "cwd", "experiment") if k in spec}


def _restore(value, template):
    """Preserve paths and tuples across JSON edits, including nested settings."""
    if isinstance(template, Path) and isinstance(value, str):
        return Path(value)
    if isinstance(value, list) and isinstance(template, (list, tuple)):
        items = [_restore(v, template[i] if i < len(template) else None) for i, v in enumerate(value)]
        return tuple(items) if isinstance(template, tuple) else items
    if isinstance(value, dict) and isinstance(template, dict):
        return {k: _restore(v, template.get(k)) for k, v in value.items()}
    return value


def bind(spec, changes, previous=None, *, browser=False):
    if "experiment" in spec:
        from .experiment import bind_experiment
        return bind_experiment(spec, changes, previous)
    fields = {p["name"]: p for p in spec["fields"]}
    if not isinstance(changes, dict) or changes.keys() - fields.keys():
        raise ValueError("Use only the parameters registered for this training function")
    args = dict(previous or {})
    for key, p in fields.items():
        if p["required"] and key not in changes and key not in args:
            raise ValueError(f"Missing required parameter {key}")
        default = args.get(key, p["default"])
        value = changes.get(key, default)
        kind = p["kind"]
        if browser and key in changes:
            value = _restore(value, default)
            if kind == "path" and isinstance(value, str):
                value = Path(value)
            if kind == "tuple" and isinstance(value, list):
                value = tuple(value)
        if value is None and p["nullable"]:
            args[key] = None
            continue
        types = {"int": (int,), "float": (int, float), "bool": (bool,), "str": (str,),
                 "path": (Path, str), "tuple": (tuple, list), "json": (dict, list)}
        if kind in types and (not isinstance(value, types[kind]) or
                              (kind in ("int", "float") and isinstance(value, bool))):
            raise ValueError(f"Expected {kind} for {key}")
        if "choices" in p and value not in p["choices"]:
            raise ValueError(f"Choose a listed value for {key}")
        if browser and key in ("run_name", "dir_name") and (
                not isinstance(value, str) or not value.strip() or value in (".", "..")
                or any(char in value for char in ("/", "\\", "\0"))):
            raise ValueError("Choose a single directory name for the run")
        if p["required"] and key == "comments" and (not isinstance(value, str) or not value.strip()):
            raise ValueError("Write a comment describing the training run")
        args[key] = value
    if "eval_interval" in fields and fields.get("eval_unit", {}).get("choices") == list(EVAL_UNITS):
        validate_eval_schedule(args["eval_unit"], args["eval_interval"])
    return args
