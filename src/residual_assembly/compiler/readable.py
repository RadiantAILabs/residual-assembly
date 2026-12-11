"""Lower readable target programs to TARDIS instructions before dialect validation."""

import ast
import re


def _match(pattern, text, expected):
    match = re.fullmatch(pattern, text)
    if match is None:
        raise ValueError(f"Expected {expected}, got {text!r}")
    return match.groups()


def _loop(lines, header):
    if lines[:1] != [header] or any(not line.startswith("    ") or line[4:].startswith(" ")
                                    for line in lines[1:]):
        raise ValueError(f"Expected {header!r} with a four-space indented body")
    return [line[4:] for line in lines[1:]]


_READS = {"attention": "L27H1", "forward": "FORWARD_CURSOR", "reverse": "REVERSE_CURSOR"}


def _read(line, *, reversal=False):
    mode, gain = _match(r"read (attention|forward|reverse)(?: gain (\S+))?", line, "read MODE [gain G]")
    if reversal and mode == "forward":
        raise ValueError("The reversal target supports attention and reverse addressing")
    return ["ADDRESS A FROM " + _READS[mode], "READ L27H1 AT A", "WRITE L27H1 GAIN " + (gain or "1")]


def _reversal(lines):
    body = _loop(lines, "for each output token:")
    if body[-1:] != ["emit greedy"]:
        raise ValueError("End a reversal loop with emit greedy")
    actions = body[:-1]
    mute = actions[-1:] == ["suppress conflict once"]
    if mute:
        actions = actions[:-1]
    if len(actions) > 1:
        raise ValueError("Expected at most one addressed read in the reversal loop")
    ops = _read(actions[0], reversal=True) if actions else []
    if mute:
        ops.append("SUPPRESS L27H5 IF LEXICAL_CONFLICT ONCE")
    return ["TARDIS 0.1", "FOR EACH SOURCE", *ops, "CHOOSE GREEDY", "EMIT", "END", "EMIT NATIVE"]


def _spans(lines):
    if len(lines) < 3:
        raise ValueError("Expected source, stop and output loop")
    binding, = _match(r"source = input\.([a-z_]+)", lines[0], "source = input.BINDING")
    stop, = _match(r"stop at ([a-z_]+)", lines[1], "stop at POLICY")
    body = _loop(lines[2:], "for each output token:")
    if body[-1:] != ["emit greedy"]:
        raise ValueError("End a source-span loop with emit greedy")
    ops = []
    extended = False
    for line in body[:-1]:
        if line.startswith("read "):
            ops.extend(_read(line))
            continue
        extended = True
        if line == "retain clean prefill":
            ops.append("PREFILL CACHE CLEAN")
        elif line.startswith("prefill "):
            ops.append("B12 " + line.removeprefix("prefill ").upper())
        elif line.startswith("after attention "):
            ops.append("POST27 " + line.removeprefix("after attention ").upper())
        elif line == "observe boundary" or line.startswith("suppress boundary until "):
            ops.append(line.upper())
        else:
            raise ValueError(f"Unknown span control: {line!r}")
    return ["TARDIS 0.3" if extended else "TARDIS 0.2", "INPUT " + binding.upper(),
            "GENERATE UNTIL " + stop.upper(), *ops, "CHOOSE GREEDY", "EMIT", "END"]


def _lookup(lines):
    if len(lines) != 2 or lines[0] != "word = predecessor(anchor, ordinal)":
        raise ValueError("Expected word = predecessor(anchor, ordinal) followed by emission")
    finish, = _match(r"emit word (line|release)", lines[1], "emit word line or emit word release")
    return ["TARDIS 0.4", "INPUT WORD_INTEGER_RECORDS", "MATCH_WORD ARG_ANCHOR",
            "VCOUNT THROUGH SOURCE", "SELECT_OCCURRENCE ARG_ORDINAL", "PRECEDING_WORD",
            "READ SOURCE_EMBEDDINGS", "WRITE FINAL_RESIDUAL", "CHOOSE GREEDY",
            "RETURN LF" if finish == "line" else "RELEASE"]


def _grid_expression(node):
    """Compile a restricted integer expression to the grid machine's postfix stack."""
    if isinstance(node, ast.Name) and node.id in ("cell", "right", "down"):
        return [node.id.upper()]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [f"CONST {node.value}"]
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int):
        return [f"CONST {-node.operand.value}"]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return [*_grid_expression(node.left), *_grid_expression(node.right), "SUB"]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ("min", "max") and len(node.args) == 2 and not node.keywords):
        return [*_grid_expression(node.args[0]), *_grid_expression(node.args[1]), node.func.id.upper()]
    raise ValueError("Grid expressions support cell, right, down, integers, subtraction, min and max")


def _grid(lines):
    if len(lines) != 2:
        raise ValueError("Expected a grid scan and an indented store expression")
    exit_value, = _match(r"scan from bottom_right exit (-?[0-9]+):", lines[0], "scan from bottom_right exit N:")
    expression, = _match(r"    store (\S.*)", lines[1], "an indented store expression")
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"Invalid grid expression: {expression}") from error
    return ["TARDIS 0.5", "INPUT SIGNED_GRID", "SCAN FROM BOTTOM_RIGHT EXIT " + exit_value,
            *_grid_expression(node), "STORE", "END", "READ TOP_LEFT", "WRITE DECIMAL", "RETURN LF"]


def _records(lines):
    if len(lines) != 1:
        raise ValueError("Expected one emit expression over input records")
    path, writer = _match(r"emit input\.([a-z_]+(?:\.[a-z_]+)*) as (characters|decimal)",
                          lines[0], "emit input.OPERATIONS as characters or decimal")
    ops = [step.replace("_", " ").upper() for step in path.split(".")]
    # Only value transformations belong inside the pipeline. The dialect checks their types.
    from .record_plan import TRANSITIONS
    if any(op not in TRANSITIONS or TRANSITIONS[op][1] == "write" for op in ops):
        raise ValueError("Unknown record transformation")
    return ["TARDIS 0.6", "INPUT ASCII_RECORDS", *ops, "WRITE " + writer.upper(), "RETURN LF"]


_TARGETS = {"qwen.reversal": _reversal, "qwen.spans": _spans, "qwen.lookup": _lookup,
            "qwen.grid": _grid, "qwen.records": _records}


def lower(source):
    """Preserve indentation while stripping comments and blank lines."""
    lines = [line.partition("#")[0].expandtabs(4).rstrip() for line in source.splitlines()]
    lines = [line for line in lines if line]
    target = lines[0].removeprefix("target ")
    if target not in _TARGETS:
        raise ValueError(f"Unknown readable target: {target}")
    return _TARGETS[target](lines[1:])
