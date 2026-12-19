"""Typed, source-order graphs for qwen.compose. No model imports at compile time."""
import ast
import math
import re

from .composition_plan import TARGET
from .generation_plan import IDENT

# Signature alternatives use literal kinds for constants and named artifacts otherwise.
SIGNATURES = {
    "bind": ("digit",),
    "soft_bind": ("prediction",),
    "add": ("operand operand",),
    "subtract": ("operand operand",),
    "greater": ("operand operand",),
    "split": ("layer column",),
    "swap": ("part index index",),
    "cycle": ("part indices",),
    "permute": ("part indices",),
    "combine": ("part part",),
    "materialize": ("gate",),
    "forward": ("text", "text gate"),
    "contrast": ("state state",),
    "steer": ("state state scale",),
    "align": ("state labels index",),
    "mean": ("state state",),
    "choose": ("state labels",),
    "stop_when": ("boundary",),
    "generate": ("text limit rule", "text text scale limit rule"),
    "return_if_satisfied": ("response",),
}
OUTPUTS = {
    "bind": "vector", "soft_bind": "vector", "add": "prediction", "subtract": "prediction",
    "greater": "decision", "split": "part", "swap": "part", "cycle": "part", "permute": "part",
    "combine": "gate", "materialize": "gate", "forward": "state", "contrast": "state",
    "steer": "state", "align": "state", "mean": "state", "choose": "decision",
    "stop_when": "rule", "generate": "response",
}
READABLE = {"response", "decision", "prediction", "state"}
BINDINGS = {"digit": "bind", "prediction": "soft_bind", "vector": "identity"}


def _literal(arg, kind):
    if kind in ("indices", "labels"):
        if not isinstance(arg, ast.List) or len(arg.elts) < 2:
            raise ValueError(f"Expected a list of at least two {kind}")
        values = [_literal(x, "index") for x in arg.elts]
        if len(set(values)) != len(values):
            raise ValueError(f"Repeated {kind}")
        return values
    if kind == "scale":
        try:
            value = ast.literal_eval(arg)
            if type(value) in (int, float) and math.isfinite(value) and abs(value) <= 3.4e38:
                return float(value)
        except (OverflowError, ValueError):
            pass
    if isinstance(arg, ast.Constant):
        v = arg.value
        if kind == "boundary" and v in ("json", "math"):
            return v
        if type(v) is int and (
                (kind == "index" and v >= 0) or (kind == "layer" and 0 <= v < 32)
                or (kind == "column" and 0 < v < 2560) or (kind == "limit" and v > 0)):
            return v
    raise ValueError(f"Invalid {kind} literal")


def _call(text, types):
    try:
        call = ast.parse(text, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid graph expression: {text}") from exc
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.keywords:
        raise ValueError("Expected an operation with positional operands")
    op = call.func.id
    choices = SIGNATURES.get(op, ())
    signature = next((s.split() for s in choices if len(s.split()) == len(call.args)), None)
    if signature is None:
        raise ValueError(f"Unknown operation or wrong argument count: {op}")
    refs, params = [], []
    for kind, arg in zip(signature, call.args):
        if kind in {"digit", "prediction", "operand", "part", "gate", "text", "state", "rule", "response"}:
            if not isinstance(arg, ast.Name) or arg.id not in types:
                raise ValueError(f"{op} requires a previously declared {kind}")
            actual = types[arg.id]
            if not (actual == kind or (kind == "operand" and actual in BINDINGS)):
                raise ValueError(f"{arg.id} has type {actual}, expected {kind}")
            refs.append(arg.id)
        else:
            params.append(_literal(arg, kind))
    if op == "swap" and params[0] == params[1]:
        raise ValueError("swap needs distinct rows")
    if op == "permute" and sorted(params[0]) != list(range(len(params[0]))):
        raise ValueError("permute needs a bijection of 0 through N-1")
    if op in ("swap", "cycle", "permute") and max(params if op == "swap" else params[0]) >= 9216:
        raise ValueError("Gate row out of range")
    if op == "align" and params[1] >= len(params[0]):
        raise ValueError("Rotation exceeds label count")
    return op, refs, params


def build(config):
    if not isinstance(config, dict) or config.keys() != {"graph"}:
        raise ValueError("Expected graph operands")
    lines = config["graph"]
    if not isinstance(lines, list) or not lines or not all(isinstance(x, str) for x in lines):
        raise ValueError("Expected graph source lines")
    inputs, types, nodes, parts = {}, {}, [], {}

    def declare(name, kind):
        if not re.fullmatch(IDENT, name) or name in types:
            raise ValueError(f"Invalid or duplicate graph name: {name}")
        types[name] = kind

    for line in lines[:-1]:
        field = re.fullmatch(r"input (digit|text) (.+)", line)
        if field and not nodes:
            for name in field[2].split(","):
                name = name.strip()
                declare(name, field[1])
                inputs[name] = field[1]
            continue
        assignment = re.fullmatch(r"let (.+?)\s*=\s*(.+)", line)
        names = [n.strip() for n in assignment[1].split(",")] if assignment else []
        op, refs, params = _call(assignment[2] if assignment else line, types)
        count = 2 if op == "split" else 0 if op == "return_if_satisfied" else 1
        if len(names) != count:
            raise ValueError(f"{op} requires {count} output names")
        node = dict(op=op, inputs=refs, params=params, outputs=names)
        if op in ("add", "subtract", "greater"):
            node["bindings"] = [BINDINGS[types[ref]] for ref in refs]
        if op == "split":
            for side, name in enumerate(names):
                parts[name] = (len(nodes), side)
        if op in ("swap", "cycle", "permute"):
            parts[names[0]] = parts[refs[0]]
        if op == "combine":
            left, right = (parts[ref] for ref in refs)
            if left[1] != 0 or right != (left[0], 1):
                raise ValueError("Combine the left and right parts of one split in order")
        for name in names:
            declare(name, OUTPUTS[op])
        nodes.append(node)

    emit = re.fullmatch(rf"emit ({IDENT})", lines[-1])
    if not inputs or not emit or types.get(emit[1]) not in READABLE:
        raise ValueError("Declare inputs and end with emit of a state, prediction, decision or response")
    if any(n["op"] == "return_if_satisfied" for n in nodes) and types[emit[1]] != "response":
        raise ValueError("A guarded return requires a response fallback")
    return dict(format="ra.composition/4", target=TARGET, operands=config, inputs=inputs,
                types=types, schedule=nodes, emit=emit[1])
