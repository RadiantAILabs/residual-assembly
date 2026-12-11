"""Type and control-flow validation shared by the qwen.search parser and loader."""

import re

from .generation_plan import IDENT


COLLECTION_REF = rf"{IDENT}(?:\.span)?"
_PLACEHOLDER = re.compile(rf"\{{({IDENT})\}}")
_OPERANDS = {
    "ground": {"op", "name", "question"},
    "read": {"op", "name", "question", "using", "mode"},
    "check": {"op", "name", "claim", "source"},
    "collect": {"op", "name", "sources"},
    "write": {"op", "name", "instruction", "source"},
    "store": {"op", "source", "slot"},
    "recall": {"op", "name", "slot"},
    "if": {"op", "ref", "state", "label"},
    "label": {"op", "label"},
    "retry": {"op", "read", "check", "state", "limit"},
    "return": {"op", "name"},
}
_SCALARS = ("ground", "read", "check", "write")
_EVIDENCE = ("collect", "recall")
_BINDINGS = (*_SCALARS, *_EVIDENCE)
_VERDICTS = ("supported", "contradicted", "insufficient")
_READ_STATES = ("ok", "empty", "invalid")


def _validate_operands(step):
    if not isinstance(step, dict):
        raise ValueError("Expected a search instruction object")
    op = step.get("op")
    if not isinstance(op, str) or op not in _OPERANDS:
        raise ValueError(f"Unknown search operation: {op!r}")
    fields = _OPERANDS[op]
    if op == "check" and "claim_from" in step:
        if step["claim_from"] != "question":
            raise ValueError("Expected input.question as the claim operand")
        fields = (fields - {"claim"}) | {"claim_from"}
    if op == "read":
        if "value_limit" in step:
            if type(step["value_limit"]) is not int or step["value_limit"] <= 0:
                raise ValueError("The generated value token budget must be a positive integer")
            fields = fields | {"value_limit"}
        mode = step.get("mode")
        if mode not in ("direct", "unread", "relation"):
            raise ValueError("Expected direct, unread or relation read mode")
        if mode == "relation":
            fields = fields | {"key"}
    if step.keys() != fields:
        raise ValueError(f"Invalid operands for {op}")
    if "slot" in fields and step["slot"] not in ("D", "I", "J", "K", "M"):
        raise ValueError("Expected a single Qwen memory register D, I, J, K or M")
    for field in fields & {"name", "ref", "label", "read", "check", "source"}:
        if not isinstance(step[field], str) or not re.fullmatch(IDENT, step[field]):
            raise ValueError(f"Expected a search identifier for {op} {field}")
    for field in fields & {"question", "claim", "instruction", "key"}:
        if not isinstance(step[field], str) or not step[field].strip():
            raise ValueError(f"Expected a nonempty {op} {field}")


def _template_refs(template):
    parts = _PLACEHOLDER.split(template)
    if any("{" in literal or "}" in literal for literal in parts[::2]):
        raise ValueError("Only simple {artifact} placeholders are allowed in a search template")
    return parts[1::2]


def _check_inputs(step, bound):
    """Use the defining operation as the artifact's static type."""
    op = step["op"]

    def require(ref, kinds):
        if not isinstance(ref, str) or ref not in bound:
            raise ValueError(f"{op} requires {ref!r} to be bound on every path")
        if bound[ref] not in kinds:
            raise ValueError(f"{op} expects {' or '.join(kinds)} for {ref!r}, got {bound[ref]}")
        return bound[ref]

    if op == "read":
        roles = step["using"]
        if not isinstance(roles, list):
            raise ValueError("Expected a list of search artifacts in using")
        for role in roles:
            require(role, _SCALARS)
        in_scope = set(roles)
        if len(in_scope) != len(roles):
            raise ValueError("Duplicate artifact in using")
        if step["mode"] == "relation":
            for ref in _template_refs(step["key"]):
                if ref not in in_scope:
                    raise ValueError(f"Relation key references {ref!r} outside using")
    elif op == "check":
        require(step["source"], ("read", *_EVIDENCE))
        if "claim" in step:
            for ref in _template_refs(step["claim"]):
                require(ref, _SCALARS)
    elif op == "collect":
        refs = step["sources"]
        if not isinstance(refs, list) or not refs:
            raise ValueError("collect requires a nonempty list of read references")
        for ref in refs:
            if not isinstance(ref, str) or not re.fullmatch(COLLECTION_REF, ref):
                raise ValueError(f"Expected a read name or name.span in collect, got {ref!r}")
            require(ref.removesuffix(".span"), ("read",))
    elif op in ("write", "store"):
        require(step["source"], _EVIDENCE)
    elif op == "if":
        kind = require(step["ref"], ("read", "check"))
        states = _READ_STATES if kind == "read" else _VERDICTS
        if step["state"] not in states:
            raise ValueError(f"Expected one of {states} for {kind} state")
    elif op == "return":
        require(step["name"], _BINDINGS)


def _check_retry(steps, index):
    retry = steps[index]
    if type(retry["limit"]) is not int or retry["limit"] <= 0:
        raise ValueError("retry limit must be a positive integer")
    if retry["state"] not in _VERDICTS:
        raise ValueError(f"Expected one of {_VERDICTS} for retry state")
    if index >= 2:
        read, check = steps[index - 2:index]
        if (read["op"] == "read" and read["name"] == retry["read"]
                and check["op"] == "check" and check["name"] == retry["check"]
                and check["source"] == read["name"]):
            return
    raise ValueError("retry must immediately follow its read and the check against that read")


def _join(prior, incoming):
    """Snapshot the first edge, then intersect definitions from every other edge."""
    if prior is None:
        return incoming.copy()
    return {name: prior[name] for name in prior.keys() & incoming.keys()}


def validate_steps(steps):
    if not isinstance(steps, list) or not steps:
        raise ValueError("Expected a nonempty list of search steps")
    names = set()
    labels = set()
    jumps = {}
    bound = {}  # Fallthrough bindings. None means the preceding path returned.
    for index, step in enumerate(steps):
        _validate_operands(step)
        op = step["op"]
        if op == "label":
            label = step["label"]
            if label in labels:
                raise ValueError(f"Duplicate search label: {label}")
            labels.add(label)
            if label in jumps:
                bound = _join(bound, jumps.pop(label))
        if bound is None:
            raise ValueError(f"Unreachable search step {index + 1} ({op})")

        _check_inputs(step, bound)
        if op in _BINDINGS:
            name = step["name"]
            if name in names:
                raise ValueError(f"Duplicate search artifact: {name}")
            names.add(name)
            bound[name] = op
        elif op == "if":
            label = step["label"]
            if label in labels:
                raise ValueError(f"Search jumps must be forward: {label}")
            jumps[label] = _join(jumps.get(label), bound)
        elif op == "retry":
            # This bounded replay has the same definitions as its initial pair.
            # Execution also stops at exhaustion of the packet's eligible labels.
            _check_retry(steps, index)
        elif op == "return":
            bound = None
    if jumps:
        raise ValueError(f"Undefined search label: {next(iter(jumps))}")
    if bound is not None:
        raise ValueError("Expected a final return")
