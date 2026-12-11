"""Stack instructions that transform one anti-diagonal of a grid at a time."""

TARGET = "Qwen3.5-4B-Base/grid-integer-bf16-v1"
INPUT = "INPUT SIGNED_GRID"
SCAN = "SCAN FROM BOTTOM_RIGHT EXIT "
TAIL = ["STORE", "END", "READ TOP_LEFT", "WRITE DECIMAL", "RETURN LF"]


def parse(lines):
    if len(lines) < 9 or lines[1] != INPUT or not lines[2].startswith(SCAN) or lines[-5:] != TAIL:
        raise ValueError("Expected a reverse grid scan and a decimal return")
    config = {"board_ops": lines[3:-5], "exit": int(lines[2][len(SCAN):])}
    build(config)
    return config


def build(config):
    if not isinstance(config, dict) or set(config) != {"board_ops", "exit"}:
        raise ValueError("Invalid grid operands")
    ops = config["board_ops"]
    if not isinstance(ops, list) or not ops or type(config["exit"]) is not int:
        raise ValueError("Expected grid instructions and an integer exit value")
    depth = 0
    for op in ops:
        if not isinstance(op, str):
            raise ValueError("Invalid grid instruction")
        if op in ("CELL", "RIGHT", "DOWN"):
            depth += 1
        elif op.startswith("CONST "):
            int(op[6:])
            depth += 1
        elif op in ("MIN", "MAX", "SUB"):
            if depth < 2:
                raise ValueError("Grid instruction needs two operands: " + op)
            depth -= 1
        else:
            raise ValueError("Unknown grid instruction: " + op)
    if depth != 1:
        raise ValueError("STORE requires one cell value")
    return {"format": "tardis.qwen-plan/1", "target": TARGET,
            "kernel": "reverse_grid_scan", "operands": config}
