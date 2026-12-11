"""Parse and type-check SSA calls and guarded returns for benchmark policies."""
import re

from ..runtime import policy as binding


TARGET = "qwen.policy"
NAME = r"[a-z][a-z0-9_]*"


def name(value):
    return isinstance(value, str) and re.fullmatch(NAME, value)


def parse(lines):
    if len(lines) < 3 or not (scope := re.fullmatch(rf"policy ({NAME})", lines[1])):
        raise ValueError("Expected policy namespace after target qwen.policy")
    inputs, steps = {}, []
    for line in lines[2:]:
        if match := re.fullmatch(rf"input ({NAME})\s*:\s*({NAME})", line):
            key, kind = match.groups()
            if steps or key in inputs:
                raise ValueError(f"Duplicate or late input {key}")
            inputs[key] = kind
        elif match := re.fullmatch(rf"let ({NAME})\s*=\s*({NAME})\(([^()]*)\)", line):
            key, op, args = match.groups()
            steps.append({"let": key, "call": op,
                          "args": [item.strip() for item in args.split(",")] if args.strip() else []})
        elif match := re.fullmatch(rf"return ({NAME})(?: (if|unless) ({NAME}))?", line):
            key, guard, flag = match.groups()
            steps.append({"return": key, **({guard: flag} if guard else {})})
        else:
            raise ValueError(f"Invalid policy instruction: {line}")
    config = {"policy": scope[1], "inputs": inputs, "steps": steps}
    build(config)
    return config


def build(config):
    if not isinstance(config, dict) or set(config) != {"policy", "inputs", "steps"}:
        raise ValueError("Invalid policy operands")
    scope, inputs, steps = config["policy"], config["inputs"], config["steps"]
    if not name(scope) or scope not in binding.POLICIES:
        raise ValueError("Unknown policy namespace")
    if not isinstance(inputs, dict) or not inputs or not all(
        name(k) and isinstance(t, str) and t in binding.TYPES for k, t in inputs.items()
    ):
        raise ValueError("Expected named policy inputs with supported types")
    if not isinstance(steps, list) or not steps or not isinstance(steps[-1], dict) or set(steps[-1]) != {"return"}:
        raise ValueError("Policy must end with an unconditional return")
    env = dict(inputs)
    ports, signatures = None, {}
    result = None
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError("Invalid policy instruction")
        keys = set(step)
        if keys in ({"return"}, {"return", "if"}, {"return", "unless"}):
            key = step["return"]
            if not name(key) or key not in env or (result is not None and result != env[key]):
                raise ValueError("Return needs a declared binding of the common result type")
            result = env[key]
            if len(keys) == 1 and i != len(steps) - 1:
                raise ValueError("Unreachable instruction after unconditional return")
            for guard in keys - {"return"}:
                flag = step[guard]
                if not name(flag) or env.get(flag) != "bool":
                    raise ValueError("A guarded return needs a declared bool")
            continue
        if keys != {"let", "call", "args"}:
            raise ValueError("Invalid policy instruction fields")
        key, op, args = step["let"], step["call"], step["args"]
        if not name(key) or key in env or not name(op) or not isinstance(args, list):
            raise ValueError("Invalid call or duplicate policy binding")
        if not all(name(a) and a in env for a in args):
            raise ValueError(f"Call {op} references an undeclared operand")
        types = tuple(env[a] for a in args)
        if op == "select":
            if len(types) != 3 or types[0] != "bool" or types[1] != types[2]:
                raise ValueError("select requires a bool and two values of the same type")
            env[key] = types[1]
            continue
        if ports is None:
            ports = binding.ports_for(scope)
        port = ports.get(op)
        if not isinstance(port, binding.Port) or not callable(port.run):
            raise ValueError(f"Unregistered policy port {scope}.{op}")
        if types != port.inputs or port.output not in binding.TYPES:
            raise ValueError(f"Wrong signature for {scope}.{op}: expected {port.inputs}, got {types}")
        signatures[op] = {"inputs": list(types), "output": port.output}
        env[key] = port.output
    return {"format": "ra.policy/1", "target": TARGET, "operands": config,
            "ports": signatures, "result": result}
