"""Project templates are editable JSON data, independent of submitted jobs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import calls
from .storage import Conflict

FILENAME = "TrainingTemplates.json"
RUN_FIELDS = ("dir_name", "run_name", "comments")


def _read(project):
    path = project / FILENAME
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"{FILENAME} must be a regular project file")
    raw = path.read_bytes() if path.exists() else b"{}"
    values = json.loads(raw)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a JSON object in {FILENAME}")
    return values, hashlib.sha256(raw).hexdigest()


def _bind(spec, values):
    # Templates can leave the run-specific fields blank. Actual submissions
    # always pass through the complete validation in calls.bind.
    if not isinstance(values, dict):
        raise ValueError("Expected template parameters")
    draft = dict(values)
    empty = set()
    for field in spec["fields"]:
        key = field["name"]
        if key in RUN_FIELDS and draft.get(key) in (None, "") and field["kind"] in ("str", "auto", "path"):
            empty.add(key)
            draft[key] = "template"
    bound = calls.bind(spec, draft, browser=True)
    for key in empty:
        bound.pop(key)
    return bound


def experiment(project, name, spec):
    values, _ = _read(project)
    if name not in values or not isinstance(values[name], dict) or "train" in values[name]:
        raise ValueError(f"Unknown Experiment template: {name}")
    return _bind(spec, values[name])


def snapshot(project, found):
    try:
        values, version = _read(project)
    except (ValueError, OSError) as exc:
        return dict(templates=[], template_error=f"{FILENAME}: {exc}")
    entries = {s["module"] + ".train": s for s in found.values() if s["id"].startswith(calls.FILE_ENTRY)}
    direct = next((s for s in found.values() if "experiment" in s), None)
    items = []
    for name, config in values.items():
        try:
            spec = direct
            if isinstance(config, dict) and "train" in config:
                spec = entries.get(config["train"])
                config = config.get("kwargs")
            if spec is None:
                raise ValueError("The original training entry is unavailable")
            bound = _bind(spec, config)
            calls.dumps(bound)
            items.append(dict(name=name, entry=spec["id"], kwargs=bound))
        except (ValueError, TypeError) as exc:
            items.append(dict(name=name, error=str(exc)))
    return dict(templates=items, template_version=version)


def _overrides(fields, args):
    return {f["name"]: args[f["name"]] for f in fields if f["name"] in args and
            (f["required"] or f["default"] != args[f["name"]])}


def _save_config(spec, kwargs):
    bound = _bind(spec, kwargs)
    if "experiment" not in spec:
        return {"train": spec["module"] + ".train", "kwargs": _overrides(spec["fields"], bound)}
    config = _overrides(spec["fields"], bound)
    layout = spec["experiment"]
    config["constants"] = _overrides(layout["constants"], bound["constants"])
    for key, group in layout["groups"].items():
        selected = bound[key]
        cls = selected["cls"]
        args = _overrides(group["choices"][cls], selected["args"])
        config[key] = dict(cls=cls, args=args)
    return config


def change(project, found, version, original, *, name=None, entry=None, kwargs=None):
    """Serialize edits with the queue transaction and reject stale files."""
    values, current = _read(project)
    if current != version or (original is not None and original not in values):
        raise Conflict("Templates changed. Reopen Templates to review the new version.")
    if name is None:
        if original is None:
            raise ValueError("Choose a template")
        del values[original]
    else:
        name = name.strip()
        if not name or len(name) > 100 or not name.isprintable():
            raise ValueError("Enter a template name of 1–100 characters")
        if name != original and name in values:
            raise ValueError("That template name is already in use")
        if entry not in found:
            raise Conflict("Training definition changed. Reopen Templates.")
        config = _save_config(found[entry], kwargs)
        if original is not None and original != name:
            del values[original]
        values[name] = config

    encoded = json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False, default=os.fspath)
    temporary = NamedTemporaryFile("w", dir=project, encoding="utf-8", delete=False)
    temp = Path(temporary.name)
    try:
        with temporary:
            temporary.write(encoded + "\n")
        temp.replace(project / FILENAME)
    finally:
        temp.unlink(missing_ok=True)
