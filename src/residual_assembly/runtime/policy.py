"""Execute typed policy ports from the installed, reviewed benchmark bindings."""
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
import hashlib
import json
import math
import os
from typing import Callable

from .handoffs import operation


POLICIES = frozenset({"ruler", "longmem", "longbench", "mmlu", "gpqa", "livecode"})
TYPES = frozenset({"json", "text", "bool", "int", "number"})
_MODEL = ContextVar("policy_model", default=None)


def model_path():
    """Checkpoint supplied to ra-run, or the deployment's QWEN_MODEL default."""
    return _MODEL.get() or os.environ.get("QWEN_MODEL")


@dataclass(frozen=True)
class Port:
    inputs: tuple[str, ...]
    output: str
    run: Callable


def ports_for(policy):
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy namespace {policy!r}")
    path = f"residual_assembly.policies.{policy}"
    try:
        module = import_module(path)
    except ModuleNotFoundError as error:
        if error.name == path:
            raise ValueError(f"Missing installed binding for policy {policy!r}") from error
        raise
    return module.PORTS


def accepts(kind, value):
    if kind == "json":
        if isinstance(value, dict):
            return all(isinstance(k, str) and accepts("json", v) for k, v in value.items())
        if isinstance(value, list):
            return all(accepts("json", v) for v in value)
        return value is None or type(value) in (str, int, bool) or accepts("number", value)
    if kind == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    return type(value) is {"bool": bool, "text": str, "int": int}[kind]


def trace_value(value, full):
    if not full and isinstance(value, (str, list, dict)):
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                             allow_nan=False).encode("utf-8")
        if len(encoded) > 4096:
            return {"value_summary": {"json_bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}}
    return {"value": value}


def execute(config, packet, model=None, full_trace=False):
    from ..compiler.policy_plan import build

    plan = build(config)
    inputs = config["inputs"]
    if not isinstance(packet, dict) or set(packet) != set(inputs):
        raise ValueError(f"Expected exactly these policy inputs: {', '.join(inputs)}")
    for name, kind in inputs.items():
        if not accepts(kind, packet[name]):
            raise ValueError(f"Input {name} requires {kind}")
    values = dict(packet)
    trace = []
    ports = ports_for(config["policy"]) if plan["ports"] else {}
    token = _MODEL.set(model)
    try:
        types = dict(inputs)
        for pc, step in enumerate(config["steps"]):
            op = step.get("call", "return")
            with operation("qwen.policy", pc, op, dict(step, policy=config["policy"]), packet, values) as port:
                if "return" in step:
                    guard = step.get("if", step.get("unless"))
                    flag = port.send("before", values[guard] if guard else None,
                                     accepts=(lambda v: type(v) is bool) if guard else None)
                    taken = guard is None or flag == ("if" in step)
                    trace.append({**step, "taken": taken})
                    value = port.send("after", values[step["return"]], details={"taken": taken},
                                      accepts=(lambda v: accepts(plan["result"], v)) if taken else None)
                    if taken:
                        return {"value": value, "trace": trace}
                    continue
                args = tuple(values[key] for key in step["args"])
                kinds = tuple(types[key] for key in step["args"])

                def signature(items):
                    return (isinstance(items, (list, tuple)) and len(items) == len(kinds)
                            and all(accepts(kind, item) for kind, item in zip(kinds, items)))

                args = port.send("before", args, accepts=signature)
                if op == "select":
                    kind = kinds[1]
                    value = args[1] if args[0] else args[2]
                else:
                    binding = ports[op]
                    kind = binding.output
                    value = binding.run(*deepcopy(args))
                    if not accepts(kind, value):
                        raise ValueError(f"Port {op} returned a value outside its {kind} contract")
                types[step["let"]] = kind
                values[step["let"]] = port.send("after", value, details={"args": args},
                                                 accepts=lambda v: accepts(kind, v))
                trace.append({**step, **trace_value(values[step["let"]], full_trace)})
    finally:
        _MODEL.reset(token)
    raise ValueError("Policy ended without returning")
