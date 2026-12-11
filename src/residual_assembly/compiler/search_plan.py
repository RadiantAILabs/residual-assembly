"""Compile readable qwen.search instructions to the portable search step list."""

import json
import re

from .generation_plan import IDENT
from .search_flow import COLLECTION_REF, validate_steps


TARGET = "qwen.search"
_STRING = r'"(?:[^"\\]|\\.)*"'
_BINDING = rf"({IDENT})\s*=\s*({_STRING})"
_COMMENT = r"\s*(?:#.*)?"
_GROUND = re.compile(rf"ground\s+{_BINDING}{_COMMENT}")
_READ = re.compile(
    rf"read\s+{_BINDING}(?:\s+using\s+({IDENT}(?:\s*,\s*{IDENT})*))?"
    rf"(?:\s+from\s+(unread)|\s+by\s+({_STRING}))?(?:\s+for\s+(\d+)\s+tokens)?{_COMMENT}"
)
_CHECK = re.compile(rf"check\s+{_BINDING}\s+against\s+({IDENT}){_COMMENT}")
_CHECK_REQUEST = re.compile(rf"check\s+({IDENT})\s*=\s*input\.question\s+against\s+({IDENT}){_COMMENT}")
_IF = re.compile(rf"if\s+({IDENT})\s+is\s+({IDENT})\s+goto\s+({IDENT}){_COMMENT}")
_LABEL = re.compile(rf"({IDENT}):{_COMMENT}")
_RETRY = re.compile(
    rf"retry\s+({IDENT})\s+if\s+({IDENT})\s+is\s+({IDENT})\s+up\s+to\s+([0-9]+){_COMMENT}"
)
_COLLECT = re.compile(
    rf"collect\s+({IDENT})\s*=\s*({COLLECTION_REF}(?:\s*,\s*{COLLECTION_REF})*){_COMMENT}"
)
_WRITE = re.compile(rf"write\s+{_BINDING}\s+from\s+({IDENT}){_COMMENT}")
_STORE = re.compile(rf"store\s+({IDENT})\s+at\s+([DIJKM]){_COMMENT}")
_RECALL = re.compile(rf"recall\s+({IDENT})\s+from\s+([DIJKM]){_COMMENT}")
_RETURN = re.compile(rf"return\s+({IDENT}){_COMMENT}")


def _parse_step(line):
    if match := _GROUND.fullmatch(line):
        return dict(op="ground", name=match[1], question=json.loads(match[2]))
    if match := _READ.fullmatch(line):
        name, question, roles, unread, key, limit = match.groups()
        step = dict(op="read", name=name, question=json.loads(question),
                    using=[role.strip() for role in roles.split(",")] if roles else [],
                    mode=unread or "direct")
        if key is not None:
            step.update(mode="relation", key=json.loads(key))
        if limit is not None:
            step["value_limit"] = int(limit)
        return step
    if match := _CHECK.fullmatch(line):
        return dict(op="check", name=match[1], claim=json.loads(match[2]), source=match[3])
    if match := _CHECK_REQUEST.fullmatch(line):
        return dict(op="check", name=match[1], claim_from="question", source=match[2])
    if match := _IF.fullmatch(line):
        return dict(op="if", ref=match[1], state=match[2], label=match[3])
    if match := _LABEL.fullmatch(line):
        return dict(op="label", label=match[1])
    if match := _RETRY.fullmatch(line):
        return dict(op="retry", read=match[1], check=match[2], state=match[3], limit=int(match[4]))
    if match := _COLLECT.fullmatch(line):
        return dict(op="collect", name=match[1], sources=[ref.strip() for ref in match[2].split(",")])
    if match := _WRITE.fullmatch(line):
        return dict(op="write", name=match[1], instruction=json.loads(match[2]), source=match[3])
    if match := _STORE.fullmatch(line):
        return dict(op="store", source=match[1], slot=match[2])
    if match := _RECALL.fullmatch(line):
        return dict(op="recall", name=match[1], slot=match[2])
    if match := _RETURN.fullmatch(line):
        return dict(op="return", name=match[1])
    raise ValueError(f"Invalid search instruction: {line}")


def parse(source):
    stripped = (line.strip() for line in source.split("\n"))
    lines = [line for line in stripped if line and not line.startswith("#")]
    if not lines or lines[0].partition("#")[0].strip() != f"target {TARGET}":
        raise ValueError("Expected target qwen.search")
    config = {"search_steps": [_parse_step(line) for line in lines[1:]]}
    build(config)
    return config


def build(config):
    """Validate source and serialized operands with the same control-flow rules."""
    if not isinstance(config, dict) or config.keys() != {"search_steps"}:
        raise ValueError("Invalid search plan operands")
    validate_steps(config["search_steps"])
    return {"format": "ra.search/1", "target": TARGET, "operands": config}
