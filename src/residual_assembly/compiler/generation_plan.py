"""Parse qwen.generate source and describe its execution on Qwen3.5-4B-Base."""

import math
import re
from textwrap import dedent

from . import literal_plan

TARGET = "Qwen3.5-4B-Base/token-generation-v1"
IDENT = r"[a-zA-Z_][a-zA-Z0-9_]*"
SITE = r"block\[(\d+)\]\.head\[(\d+)\]"
DEFAULT_SITE = (27, 1)
FULL_ATTENTION = range(3, 32, 4)
_MAX_GAIN = 3.38953e38
_OPERAND_KEYS = {"binding", "address", "stop", "read_site", "head_scales"}


def check_site(block: int, head: int) -> None:
    """Require a zero-based full-attention block and query head on this target."""
    valid_block = type(block) is int and block in FULL_ATTENTION
    valid_head = type(head) is int and 0 <= head < 16
    if not (valid_block and valid_head):
        raise ValueError("Expected a full-attention Qwen block (3, 7, …, 31) and head 0–15")


def _parse_head_scales(lines: list[str]) -> list[list[int | float]]:
    """Read the optional 'at block' clauses between the read and emit instructions."""
    scales = []
    index = 0
    while index < len(lines):
        block_match = re.fullmatch(r"    at block\[(\d+)\]:", lines[index])
        if not block_match:
            raise ValueError("Expected an indented 'at block[n]:' intervention")

        index += 1
        first_edit = index
        while index < len(lines) and lines[index].startswith("        "):
            scale_match = re.fullmatch(r"        head\[(\d+)\]\.output \*= (\S+)", lines[index])
            if not scale_match:
                raise ValueError("Expected head[n].output *= gain")
            head, gain = scale_match.groups()
            scales.append([int(block_match[1]), int(head), float(gain)])
            index += 1
        if index == first_edit:
            raise ValueError("Empty block intervention")
    return scales


def parse(source: str) -> dict:
    """Resolve the cursor, read head, and interventions for one output decision."""
    lines = [
        line.partition("#")[0].rstrip()
        for line in dedent(source).expandtabs(4).splitlines()
    ]
    lines = [line for line in lines if line]
    if len(lines) >= 2 and lines[0] == "target qwen.generate":
        words = re.fullmatch(rf"({IDENT}) = input\.word_spans\.permuted\(({IDENT})\)", lines[1])
        if words:
            cursor, order = words.groups()
            if (len(lines) != 7 or lines[2:4] != ["prompt = aligned(input)", "for each output token:"]
                    or lines[-1] not in ("on source exhausted: release", "on source exhausted: return lf")):
                raise ValueError("A literal read needs an aligned prompt, a greedy loop and a source-exhaustion action")
            read = re.fullmatch(rf"    ({IDENT}) = read\({cursor}\.next\(\)\) using (.+)", lines[4])
            if not read or read[1] == cursor or read[2] not in literal_plan.READERS or lines[5] != f"    emit greedy using {read[1]}":
                raise ValueError("Expected a fitted read followed by greedy emission of its value")
            config = {"literal_order": order}
            reader = literal_plan.READERS[read[2]]
            if reader != "fitted":
                config["literal_reader"] = reader
            if lines[-1] == "on source exhausted: return lf":
                config["literal_boundary"] = "return_lf"
            literal_plan.build(config)
            return config
    if (
        len(lines) < 5
        or lines[0] != "target qwen.generate"
        or lines[2] != "for each output token:"
    ):
        raise ValueError("Expected target, source declaration, and 'for each output token:'")

    declaration = re.fullmatch(rf"({IDENT}) = input\.tokens(\.reversed\(\))?", lines[1])
    if not declaration:
        raise ValueError("Expected an input.tokens or input.tokens.reversed() source")
    cursor, reverse = declaration.groups()

    read = re.fullmatch(rf"    ({IDENT}) = read\({cursor}\.next\(\)\)(?: using {SITE})?", lines[3])
    if not read or read[1] == cursor:
        raise ValueError("Expected an indented read into a distinct value name")
    value, block, head = read.groups()
    if lines[-1] != f"    emit greedy using {value}":
        raise ValueError("Expected a greedy emit using the bound read value")

    config = {
        "binding": "input_tokens",
        "address": "reverse" if reverse else "forward",
        "stop": "source_exhausted",
        "read_site": [int(block), int(head)] if block is not None else list(DEFAULT_SITE),
        "head_scales": _parse_head_scales(lines[4:-1]),
    }
    _validate_operands(config)
    return config


def _validate_operands(config: dict) -> None:
    if (
        not isinstance(config, dict)
        or set(config) != _OPERAND_KEYS
        or config["binding"] != "input_tokens"
        or config["stop"] != "source_exhausted"
        or config["address"] not in ("forward", "reverse")
    ):
        raise ValueError("Invalid generation operands")

    site = config["read_site"]
    scales = config["head_scales"]
    if not isinstance(site, list) or len(site) != 2 or not isinstance(scales, list):
        raise ValueError("Invalid read binding or intervention list")
    check_site(*site)
    for edit in scales:
        if not isinstance(edit, list) or len(edit) != 3:
            raise ValueError("Expected [block, head, gain]")
        block, head, gain = edit
        check_site(block, head)
        if type(gain) not in (int, float) or not math.isfinite(gain) or abs(gain) > _MAX_GAIN:
            raise ValueError("Expected a finite bfloat16-representable scale")


def build(config: dict) -> dict:
    """Validate plan operands and record how the backend reads, scales, and emits."""
    _validate_operands(config)
    return {
        "format": "ra.generation/1",
        "target": TARGET,
        "operands": config,
        "cursor": "runtime traverses original tokenizer positions",
        "read": "replace contextual head mixture before native gating and projection",
        "scales": "last position, after gating and before output projection, in listed order per site",
        "emit": "model logits, full-vocabulary greedy",
        "termination": "one decision per source token, or earlier on EOS",
    }
