"""Installed integer grid operations and Qwen's unrestricted decimal write."""
import re

import torch

# Sentinel exceeds every valid Dungeon Game path cost (399 steps x 1000).
OUTSIDE = torch.iinfo(torch.int64).max


def parse_grid(text):
    """Read a rectangular grid of signed decimal integers into CPU int64 storage."""
    rows = []
    for line in text.split("\n"):
        if not re.fullmatch(r" *-?[0-9]+(?: +-?[0-9]+)* *", line):
            raise ValueError("Expected signed integer cells separated by spaces")
        row = list(map(int, line.split()))
        if rows and len(row) != len(rows[0]):
            raise ValueError("Ragged grid")
        if any(abs(v) > 1000 for v in row) or len(row) > 200:
            raise ValueError("Dungeon Game permits up to 200 columns and cell magnitudes up to 1000")
        rows.append(row)
    if len(rows) > 200:
        raise ValueError("Dungeon Game permits up to 200 rows")
    return torch.tensor(rows, dtype=torch.long)


def scan(config, grid):
    """Run the compiled stack program over a whole anti-diagonal at each iteration."""
    height, width = grid.shape
    memory = grid.new_full((height + 1, width + 1), OUTSIDE)
    # Only the two neighbors of the goal lead to the exit. Other edge reads see OUTSIDE.
    memory[height, width - 1] = memory[height - 1, width] = config["exit"]
    binary_ops = {"MIN": torch.minimum, "MAX": torch.maximum, "SUB": torch.sub}
    for diagonal in range(height + width - 2, -1, -1):
        rows = torch.arange(max(0, diagonal - width + 1), min(height - 1, diagonal) + 1)
        cols = diagonal - rows
        stack = []
        for op in config["board_ops"]:
            if op == "CELL":
                stack.append(grid[rows, cols])
            elif op == "RIGHT":
                stack.append(memory[rows, cols + 1])
            elif op == "DOWN":
                stack.append(memory[rows + 1, cols])
            elif op.startswith("CONST "):
                stack.append(torch.full_like(rows, int(op[6:])))
            else:
                right = stack.pop()
                left = stack.pop()
                stack.append(binary_ops[op](left, right))
        memory[rows, cols] = stack.pop()
    return memory[:height, :width]


class GridMachine:
    def __init__(self, engine):
        self.engine = engine
        ids = [engine.encode(ch) for ch in "0123456789-\n"]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("Decimal write requires one embedding for each digit, minus and LF")
        self.symbols = torch.tensor([tokens[0] for tokens in ids])

    @torch.inference_mode()
    def run(self, config, text):
        memory = scan(config, parse_grid(text))
        emitted = self.emit(text, self.decimal_ids(memory[0, 0]))
        emitted["state"] = memory.tolist()
        return emitted

    def decimal_ids(self, result):
        """Encode the installed result as decimal output-token IDs, including LF."""
        value = abs(result)
        indices = []
        while True:
            indices.append(value % 10)
            value = value // 10
            if not value:
                break
        if result < 0:
            indices.append(10)
        indices.reverse()
        indices.append(11)
        return self.symbols[torch.tensor(indices, dtype=torch.long)]

    @torch.inference_mode()
    def emit(self, text, writes):
        """Write a proposed embedding at each decision and record Qwen’s greedy choice."""
        engine = self.engine
        ids = torch.tensor([engine.encode(text)])
        tokens = []
        cache = None
        for token in writes:
            def write(module, args):
                candidate = args[0].clone()
                candidate[:, -1] = engine.body.embed_tokens.weight[token]
                return (candidate,)

            with engine.body.norm.register_forward_pre_hook(write):
                out = engine.body(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            ids = engine.head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
            tokens.append(int(ids[0, 0]))
            if "\n" in engine.tok.decode(tokens) or tokens[-1] == engine.tok.eos_token_id:
                break
        return {"text": engine.tok.decode(tokens), "tokens": tokens, "write_ids": writes.tolist()}


def execute(config, model, data):
    from .engine import Engine

    engine = Engine(model)
    if "record_ops" in config:
        from .record_runtime import RecordMachine

        return RecordMachine(engine).run(config, data)
    return GridMachine(engine).run(config, data)
