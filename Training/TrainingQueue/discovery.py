"""Find dashboard entry points without importing project modules."""
import ast
from pathlib import Path

from . import calls


def _yields(node):
    # A generator nested inside train does not make train a generator.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return False
    return isinstance(node, (ast.Yield, ast.YieldFrom)) or any(map(_yields, ast.iter_child_nodes(node)))


def _fields(fn, constants):
    args = fn.args
    if (fn.decorator_list or args.posonlyargs or args.vararg or args.kwarg
            or any(map(_yields, fn.body))):
        raise ValueError("Expected an ordinary train function with named parameters")
    defaults = [None] * (len(args.args) - len(args.defaults)) + args.defaults + args.kw_defaults
    for arg, default in zip(args.args + args.kwonlyargs, defaults):
        hint = ast.unparse(arg.annotation) if arg.annotation else ""
        if default is None:  # A literal None is an ast.Constant.
            yield calls.field(arg.arg, annotation=hint)
            continue
        if isinstance(default, ast.Name):
            default = constants.get(default.id, default)
        yield calls.field(arg.arg, ast.literal_eval(default), hint)


def _describe(path):
    constants = {}
    train = None
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "train":
            if train is not None or isinstance(node, ast.AsyncFunctionDef):
                return None
            train = list(_fields(node, constants))
            continue
        else:
            continue
        if isinstance(target, ast.Name):
            if target.id == "train" and train is not None:
                return None
            constants[target.id] = node.value
    if train is None:
        return None
    spec = calls.specification(path.stem, "train", path, path.parent, path.parent, train)
    # Distinguish saved calls from explicit Python registrations. Only current
    # discoveries belong in Add training, even if an old job still uses one.
    spec["id"] = calls.FILE_ENTRY + spec["id"]
    return spec


def discover(project: Path):
    """Scan only the trusted launch directory, never a browser-supplied path."""
    found = {}
    for path in sorted(project.glob("*.py")):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            spec = _describe(path)
            if spec:
                found[spec["id"]] = spec
        except (OSError, SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
            # A file being edited or a dynamic default must not break other jobs.
            continue
    return found
