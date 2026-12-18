"""Read the project experiment and constructor defaults without importing user code."""
from __future__ import annotations

import ast
from functools import lru_cache
import importlib.util
from pathlib import Path

from . import calls

SPLITS = ("train_set_cfg", "eval_set_cfg", "test_set_cfg")
GROUPS = ("optimizer_cfg", "model_cfg", *SPLITS)
BASE = Path(__file__).resolve().parents[2]
_MISSING = object()


def _name(node):
    return ast.unparse(node).rsplit(".", 1)[-1]


def _literal(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, _MISSING)
    try:
        value = ast.literal_eval(node)
        calls.dumps(value)
        return value
    except (TypeError, ValueError, OverflowError):
        return _MISSING


def _classes(path):
    names = {}
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    names[target.id] = _literal(node.value, names)
        if isinstance(node, ast.ClassDef):
            init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            yield node, init, names.copy()


def _field(name, default, annotation, required=False):
    hint = ast.unparse(annotation).strip("'").replace("typing.", "") if annotation else ""
    choices = None
    if hint.startswith("Literal[") and isinstance(annotation, ast.Subscript):
        items = _literal(annotation.slice, {})
        if isinstance(items, tuple) and all(type(v) in (str, int, float, bool) for v in items):
            choices = list(items)
            hint = type(items[0]).__name__ if items else ""
    nullable = hint.startswith("Optional[") or "None" in hint
    hint = hint.removeprefix("Optional[").removeprefix("Union[").split(",")[0].split(" | ")[0].rstrip("]")
    hint = hint.split("[")[0]
    hint = {"Tuple": "tuple", "List": "list", "Dict": "dict"}.get(hint, hint)
    unknown = default is _MISSING
    field = calls.field(name, None if unknown else default, hint)
    if required:
        field.update(required=True, nullable=nullable)
    if choices:
        field["choices"] = choices
    if (unknown and not required) or (hint and hint not in
            ("int", "float", "bool", "str", "Path", "pathlib.Path", "tuple", "list", "dict")):
        field["kind"] = "code"
    return field


def _parameters(init, names, inherited):
    if not init:
        return inherited
    args = init.args
    ordered = args.posonlyargs + args.args
    defaults = [None] * (len(ordered) - len(args.defaults)) + args.defaults + args.kw_defaults
    fields = {}
    for arg, node in zip(ordered + args.kwonlyargs, defaults):
        if arg.arg in ("self", "optimizer_cls", "optimizer_args") or arg.arg.startswith("_"):
            continue
        field = _field(arg.arg, _literal(node, names), arg.annotation, node is None)
        if arg in args.posonlyargs:
            field["kind"] = "code"
        fields[arg.arg] = field
    if args.kwarg:
        # A subclass may compute some of the parent arguments itself.
        for call in ast.walk(init):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "__init__" and any(k.arg is None for k in call.keywords)):
                continue
            supplied = {k.arg for k in call.keywords}
            for key, field in inherited.items():
                if key not in supplied:
                    fields.setdefault(key, field)
    return fields


def _options(folder, base, inherited):
    classes = {}
    for path in sorted(folder.rglob("*.py")):
        if path.is_symlink() or not path.is_file():
            continue
        parts = list(path.relative_to(folder.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        if not all(part.isidentifier() for part in parts):
            continue
        try:
            for node, init, names in _classes(path):
                if node.name != base and not node.name.startswith("_"):
                    classes[".".join([*parts, node.name])] = (node, init, names)
        except (SyntaxError, ValueError, OSError, RecursionError):
            continue
    # Resolve local intermediate base classes, e.g. a VAE subclass of a shared model.
    bases = {base: inherited}
    result = {}
    while classes:
        count = len(classes)
        for key, (node, init, names) in list(classes.items()):
            parent = next((_name(b) for b in node.bases if _name(b) in bases), None)
            if parent is not None:
                fields = _parameters(init, names, bases[parent])
                result[key] = list(fields.values())
                bases[node.name] = fields
                del classes[key]
        if len(classes) == count:
            break
    return result


@lru_cache(maxsize=1)
def _optimizers():
    # Use the installed version's definitions. Loading torch in the monitor
    # would require importing the training stack even in an idle dashboard.
    torch = importlib.util.find_spec("torch")
    if not torch or not torch.origin:
        return {}
    folder = Path(torch.origin).parent / "optim"
    # Keep template identifiers independent of the host project's import prefix.
    sources = (
        (folder, "torch.optim", {"Adam", "AdamW", "SGD", "Adagrad", "Adadelta", "Adamax", "RMSprop",
                                 "Rprop", "RAdam", "NAdam", "ASGD", "Adafactor", "SparseAdam"}),
        (BASE / "Optimizers", "Optimizers", {"MuonAdamW"}),
    )
    choices = {}
    for directory, package, allowed in sources:
        for key, fields in _options(directory, "Optimizer", {}).items():
            name = key.rsplit(".", 1)[-1]
            if name in allowed:
                choices[f"{package}.{name}"] = [p for p in fields if p["name"] != "params"]
    return choices


def _defaults(init, names, port):
    names.setdefault("DEFAULT_SERVER_PORT", port)
    configs = {}
    constants = {}
    for node in init.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute):
                owner = ast.unparse(call.func.value).removeprefix("self.")
                updates = {k.arg: _literal(k.value, names) for k in call.keywords if k.arg}
                if owner in configs and call.func.attr == "add":
                    configs[owner][1].update(updates)
                if owner == "constants" and call.func.attr == "update":
                    constants.update(updates)
            continue
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        attr = node.targets[0] if isinstance(node, ast.Assign) else node.target
        value = node.value
        if isinstance(attr, ast.Subscript) and ast.unparse(attr.value) == "self.constants":
            key = _literal(attr.slice, names)
            if isinstance(key, str):
                constants[key] = _literal(value, names)
        if not isinstance(attr, ast.Attribute):
            continue
        owner = ast.unparse(attr.value)
        if owner.startswith("self.") and owner[5:] in configs:
            config = owner[5:]
            if attr.attr == "cls":
                configs[config] = (_name(value), configs[config][1])
            else:
                configs[config][1][attr.attr] = _literal(value, names)
        if owner != "self":
            continue
        if attr.attr == "constants" and isinstance(value, ast.Dict):
            for key, item in zip(value.keys, value.values):
                name = _literal(key, names)
                if isinstance(name, str):
                    constants[name] = _literal(item, names)
        if not isinstance(value, ast.Call) or _name(value.func) != "DynamicConfig":
            continue
        kw = {k.arg: k.value for k in value.keywords if k.arg}
        cls = value.args[0] if value.args else kw.pop("cls", None)
        if attr.attr == "model_cfg" and "optimizer_cls" in kw:
            opt = _name(kw.pop("optimizer_cls"))
            args = _literal(kw.pop("optimizer_args", None), names)
            configs.setdefault("optimizer_cfg", (opt, args if isinstance(args, dict) else {}))
        configs[attr.attr] = (_name(cls) if cls else "", {k: _literal(v, names) for k, v in kw.items()})
    if "dataset_cfg" in configs:
        cls, args = configs["dataset_cfg"]
        for group in SPLITS:
            configs.setdefault(group, (cls, dict(args, set_name=group.split("_")[0])))
    fields = [_field(k, v, None) for k, v in constants.items()]
    for field in fields:
        if field["name"] in ("log_dir", "save_dir") and field["kind"] == "auto":
            field["kind"] = "str"
    return configs, calls.training_fields(fields)


def _group(options, configured):
    name, args = configured
    selected = next((k for k in options if k.split(".")[-1] == name), "")
    choices = {}
    for key, fields in sorted(options.items()):
        params = []
        for original in fields:
            field = original.copy()
            param = field["name"]
            if param in args and (key == selected or not selected or param in
                    ("mixed_precision", "compile_model", "clip_grad", "set_name", "batch_size", "shuffle", "drop_last")):
                default = args[param]
                if default is _MISSING:
                    field.update(kind="code", required=False)
                else:
                    field.update(default=default, required=False, nullable=field["nullable"] or default is None)
                    if field["kind"] == "auto" and default is not None:
                        field["kind"] = calls.field(param, default)["kind"]
            params.append(field)
        choices[key] = params
    return dict(selected=selected, choices=choices)


def describe(project, port):
    for filename, name in (("TrainEvalTest/Experiment.py", "Experiment"), ("Experiment.py", "Experiment"),
                           ("JimmyExperiment.py", "JimmyExperiment")):
        path = project / filename
        if path.is_file() and not path.is_symlink():
            break
    else:
        return None
    for node, init, names in _classes(path):
        if node.name == name and init:
            configs, constants = _defaults(init, names, port)
            break
    else:
        return None
    if not all(group in configs for group in GROUPS):
        return None
    options = {"optimizer_cfg": _optimizers()}
    for folder, base, group in (("Models", "JimmyModel", "model_cfg"), ("Datasets", "JimmyDataset", "dataset_cfg")):
        _, init, names = next(_classes(BASE / folder / (base + ".py")))
        options[group] = _options(project / folder, base, _parameters(init, names, {}))
    groups = {k: _group(options["dataset_cfg" if k in SPLITS else k], configs[k]) for k in GROUPS}
    module = ".".join(path.relative_to(project).with_suffix("").parts)
    spec = calls.specification(module, name, path, project, project,
                               [calls.field("dir_name", annotation="str"), calls.field("comments", annotation="str")])
    spec["experiment"] = dict(constants=constants, groups=groups)
    spec["id"] = calls.EXPERIMENT_ENTRY + calls.fingerprint(spec)
    return spec
