"""Installed integer grid operations and Qwen's unrestricted decimal write."""
import re
from threading import get_ident

import torch

from ...runtime.handoffs import handoffs_enabled, operation


def _observing():
    return handoffs_enabled()


def _copy(value):
    """Copy structured data on both sides of a port. Preserve named tuple types."""
    if isinstance(value, torch.Tensor):
        # A retained observation can be edited even after the inference-mode
        # executor returns. The model and its cache never take this copy path.
        with torch.inference_mode(False):
            return value.detach().clone()
    if isinstance(value, list):
        return [_copy(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        items = tuple(_copy(item) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    return value


class _Stages:
    """Adapter for owned structured values on the common request-scoped port."""

    def __init__(self, target, request, *, model=None, engine=None):
        self.target = target
        self.request = _copy(request)
        self.resources = {"model": model, "engine": engine}
        self.changed = False

    def open(self, pc, op, state, instruction=None):
        return operation(self.target, pc, op, _copy(instruction or {"op": op}),
                         _copy(self.request), {**_copy(state), **self.resources})

    def send(self, port, phase, value, accepts=None, details=None):
        # A handler can edit its snapshot and return None. Only an explicit
        # validated Projection may cross back into the running program.
        projected = False

        def validate(replacement):
            nonlocal projected
            projected = accepts(replacement)
            return projected

        result = port.send(phase, _copy(value), accepts=validate if accepts else None,
                           details=_copy(details))
        if projected:
            self.changed = True
            return _copy(result)
        return value

    def call(self, pc, op, state, value, perform, *, before=None, after=None, instruction=None):
        with self.open(pc, op, state, instruction) as port:
            operands = self.send(port, "before", value, before)
            result = perform(operands)
            return self.send(port, "after", result, after, {"operands": operands})


def _like(value, original):
    return (isinstance(value, torch.Tensor) and value.layout == torch.strided
            and value.shape == original.shape and value.dtype == original.dtype
            and value.device == original.device)


def _identity(value):
    return value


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


def scan(config, grid, *, _stages=None):
    """Run the compiled stack program over a whole anti-diagonal at each iteration."""
    stages = _stages
    if stages is None and _observing():
        stages = _Stages("qwen.grid", grid)
    height, width = grid.shape
    memory = grid.new_full((height + 1, width + 1), OUTSIDE)
    # Only the two neighbors of the goal lead to the exit. Other edge reads see OUTSIDE.
    exit_value = config["exit"]
    if stages:
        exit_value = stages.call(-1, "SCAN FROM BOTTOM_RIGHT", {"grid": grid}, exit_value, _identity,
                                 after=lambda v: type(v) is int and -2**63 <= v < 2**63,
                                 instruction={"op": "SCAN FROM BOTTOM_RIGHT", "exit": exit_value})
    memory[height, width - 1] = memory[height - 1, width] = exit_value
    binary_ops = {"MIN": torch.minimum, "MAX": torch.maximum, "SUB": torch.sub}
    diagonals = range(height + width - 2, -1, -1)
    if stages:
        for diagonal in diagonals:
            rows = torch.arange(max(0, diagonal - width + 1), min(height - 1, diagonal) + 1)
            _scan_diagonal(stages, config, grid, memory, rows, diagonal - rows, diagonal, binary_ops)
        return memory[:height, :width]

    for diagonal in diagonals:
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


def _scan_diagonal(stages, config, grid, memory, rows, cols, diagonal, binary_ops):
    stack = []
    state = dict(grid=grid, memory=memory, diagonal=diagonal, rows=rows, cols=cols, stack=stack)
    lane = lambda v: _like(v, rows)
    for pc, op in enumerate(config["board_ops"]):
        with stages.open(pc, op, state) as port:
            if op in binary_ops:
                left, right = stack[-2:]
                del stack[-2:]
                args = stages.send(port, "before", (left, right),
                                   lambda p: isinstance(p, tuple) and len(p) == 2 and all(map(lane, p)))
                result = binary_ops[op](*args)
            else:
                # The compiled scan supplies coordinates and literal immediates.
                r, c = rows, cols
                if op == "RIGHT":
                    c = cols + 1
                elif op == "DOWN":
                    r = rows + 1
                args = int(op[6:]) if op.startswith("CONST ") else (r, c)
                stages.send(port, "before", args)
                if op == "CELL":
                    result = grid[r, c]
                elif op.startswith("CONST "):
                    result = torch.full_like(rows, args)
                else:
                    result = memory[r, c]
            stack.append(stages.send(port, "after", result, lane, {"operands": args}))
    with stages.open(len(config["board_ops"]), "STORE", state) as port:
        value = stages.send(port, "before", stack.pop(), lane)
        memory[rows, cols] = value
        stages.send(port, "after", memory[rows, cols])


class GridMachine:
    target = "qwen.grid"

    def __init__(self, engine):
        self.engine = engine
        ids = [engine.encode(ch) for ch in "0123456789-\n"]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("Decimal write requires one embedding for each digit, minus and LF")
        self.symbols = torch.tensor([tokens[0] for tokens in ids])

    @torch.inference_mode()
    def run(self, config, text):
        stages = self._stages(text)
        state = None
        if stages:
            with stages.open(-1, "INPUT SIGNED_GRID", {}) as port:
                stages.send(port, "before", text)
                grid = parse_grid(text)
                grid = stages.send(port, "after", grid, lambda v: _like(v, grid)
                                   and bool(((v >= -1000) & (v <= 1000)).all()))
            memory = scan(config, grid, _stages=stages)
            pc = len(config["board_ops"]) + 1
            state = {"grid": grid, "memory": memory}
            value = stages.call(pc, "READ TOP_LEFT", state, (0, 0), lambda rc: memory[rc],
                                after=lambda v: _like(v, memory[0, 0]))
            writes = stages.call(pc + 1, "WRITE DECIMAL", state, int(value), self.decimal_ids,
                                 before=lambda v: type(v) is int, after=self._write_ids)
        else:
            memory = scan(config, parse_grid(text))
            writes = self.decimal_ids(memory[0, 0])
        emitted = self._finish(text, writes, stages, state)
        emitted["state"] = memory.tolist()
        return emitted

    def _stages(self, text):
        if _observing():
            return _Stages(self.target, text, engine=self.engine, model=getattr(self.engine, "model", None))

    def _token_id(self, value):
        if type(value) is not int or value < 0:
            return False
        if hasattr(self.engine, "body"):
            return value < self.engine.body.embed_tokens.weight.shape[0]
        return value in self.engine.tok.get_vocab().values()

    def _write_ids(self, value):
        return (isinstance(value, torch.Tensor) and value.layout == torch.strided
                and value.dtype == torch.long and value.device.type == "cpu" and value.ndim == 1
                and len(value) > 0 and int(value[-1]) == int(self.symbols[11])
                and all(self._token_id(i) for i in value.tolist()))

    def decimal_ids(self, result):
        """Encode the installed result as decimal output-token IDs, including LF."""
        result = int(result)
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

    def _finish(self, text, writes, stages, state):
        if stages is None:
            return self.emit(text, writes)
        if getattr(self.emit, "__func__", None) is GridMachine.emit:
            return self._emit(text, writes, stages, state)
        # A deployed writer can own the entire output operation (e.g. replay).
        return stages.call(0, "writer", state, writes, lambda ids: self.emit(text, ids),
                           before=self._write_ids)

    def emit(self, text, writes):
        return self._emit(text, writes, self._stages(text), {})

    @torch.inference_mode()
    def _emit(self, text, writes, stages, state):
        """Write a proposed embedding at each decision and record Qwen’s greedy choice."""
        engine = self.engine
        ids = torch.tensor([engine.encode(text)])
        tokens = []
        cache = None
        caller = get_ident()

        def decide(token):
            nonlocal cache

            def write(module, args):
                if get_ident() != caller:
                    return
                candidate = args[0].clone()
                candidate[:, -1] = engine.body.embed_tokens.weight[token]
                return (candidate,)

            with engine.body.norm.register_forward_pre_hook(write):
                out = engine.body(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            return engine.head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)

        scheduled = writes.tolist() if stages else None
        for index, token in enumerate(writes):
            if stages:
                step = dict(state, input_ids=ids, tokens=tokens, write_ids=scheduled)
                with stages.open(index, "EMIT", step) as port:
                    applied = stages.send(port, "before", int(token), self._token_id)
                    scheduled[index] = applied
                    ids = decide(applied)
                    winner = stages.send(port, "after", int(ids.item()), self._token_id, {"write_id": applied})
                    ids = torch.full_like(ids, winner)
            else:
                ids = decide(token)
            tokens.append(int(ids[0, 0]))
            if "\n" in engine.tok.decode(tokens) or tokens[-1] == engine.tok.eos_token_id:
                break

        def finish(output):
            return {"text": engine.tok.decode(output), "tokens": output,
                    "write_ids": scheduled if stages else writes.tolist()}

        if stages:
            return stages.call(len(tokens), "RETURN LF", dict(state, write_ids=scheduled), tokens, finish)
        return finish(tokens)


def execute(config, model, data):
    from .engine import Engine

    engine = Engine(model)
    if "record_ops" in config:
        from .record_runtime import RecordMachine

        return RecordMachine(engine).run(config, data)
    return GridMachine(engine).run(config, data)
