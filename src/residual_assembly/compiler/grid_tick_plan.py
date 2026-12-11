"""Type-check one arcade tick and lower expressions to a straight-line gate program."""
import ast
import re

TARGET = "Qwen3.5-compiled-logic/grid-tick-v1"
INPUTS = {"requested": "direction", "heading": "direction", "head": "board",
          "food": "board", "ages": "board_word", "length": "word"}
OUTPUTS = {"next_heading": "direction", "next_head": "board", "next_ages": "board_word",
           "next_length": "word", "grow": "bit", "dead": "bit", "win": "bit"}

# Board operands act on all cells in parallel. Words are eight bit planes.
SIGNATURES = {
    "opposite": (("direction",), "direction"),
    "shift": (("board", "direction"), "board"),
    "all_bits": (("word",), "bit"),
    "bits_set": (("board_word",), "board"),
    "high_bits_set": (("board_word",), "board"),
    "increment_if": (("word", "bit"), "word"),
    "decrement_if": (("board_word", "board"), "board_word"),
    "spread": (("word",), "board_word"),
}


def result_type(op, types):
    if op in ("and", "or", "xor") and len(types) == 2:
        if types[0] == types[1] or "bit" in types:
            return types[1] if types[0] == "bit" else types[0]
    if op == "not" and len(types) == 1:
        return types[0]
    if op == "any_bit" and types in (("board",), ("direction",)):
        return "bit"
    if op == "choose" and len(types) == 3:
        cond, yes, no = types
        if yes == no and (cond in ("bit", yes) or (cond, yes) == ("board", "board_word")):
            return yes
    if op in SIGNATURES and types == SIGNATURES[op][0]:
        return SIGNATURES[op][1]
    raise ValueError(f"Unsupported arcade operation {op} on {types}")


def expression(node, names):
    if isinstance(node, ast.Name) and node.id in names:
        return node.id, names[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        op, args = node.func.id, node.args
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        op = {ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor"}[type(node.op)]
        args = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        op, args = "not", [node.operand]
    else:
        raise ValueError("Expected a bound register, gate, or arcade wiring operation")
    operands = [expression(arg, names) for arg in args]
    return [op, *(value for value, _ in operands)], result_type(op, tuple(t for _, t in operands))


def parse(source):
    lines = [line.partition("#")[0].expandtabs(4).rstrip() for line in source.splitlines()]
    lines = [line for line in lines if line]
    if lines[:2] != ["target qwen.grid", "on tick:"]:
        raise ValueError("Expected target qwen.grid followed by on tick:")
    lines = lines[2:]
    if any(not re.match(r"^ {4}\S", line) for line in lines):
        raise ValueError("Indent each grid tick assignment by four spaces")
    config = {"grid_tick_source": [line[4:] for line in lines]}
    build(config)
    return config


def build(config):
    if not isinstance(config, dict) or set(config) != {"grid_tick_source"}:
        raise ValueError("Invalid arcade operands")
    lines = config["grid_tick_source"]
    if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
        raise ValueError("Expected a list of arcade assignments")
    names = dict(INPUTS)
    instructions = []
    for line in lines:
        match = re.fullmatch(r"([a-z][a-z0-9_]*)\s*=\s*(.+)", line)
        if not match or match[1] in names:
            raise ValueError(f"Expected assignment to a new register: {line}")
        try:
            node = ast.parse(match[2], mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"Invalid arcade expression: {line}") from exc
        value, kind = expression(node, names)
        names[match[1]] = kind
        instructions.append([match[1], value])
    for name, kind in OUTPUTS.items():
        if names.get(name) != kind:
            raise ValueError(f"Arcade tick requires {name} of type {kind}")
    return {"format": "ra.grid-tick/1", "target": TARGET, "operands": config, "instructions": instructions}
