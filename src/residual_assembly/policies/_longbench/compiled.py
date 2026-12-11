"""Run ordinary TARDIS grid plans without the checkpoint-dependent decimal write."""
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan

HERE = Path(__file__).resolve().parent / "programs"
OUTSIDE = 2**63 - 1


def load_grids():
    configs = []
    with TemporaryDirectory() as directory:
        for name in ("run_length", "minimum"):
            source = HERE / (name + ".tq")
            plan = build_plan(compile_program(source))
            path = Path(directory) / (name + ".json")
            path.write_text(json.dumps(plan))
            configs.append(load_plan(path))
    return tuple(configs)


def scalar_scan(config, grid):
    """Stdlib pre-emission interpreter of the installed 0.5 signed-grid ISA."""
    height, width = len(grid), len(grid[0])
    if not (1 <= height <= 200 and 1 <= width <= 200):
        raise ValueError("outside installed grid dimensions")
    if any(len(row) != width or any(abs(v) > 1000 for v in row) for row in grid):
        raise ValueError("invalid grid input")
    state = [[OUTSIDE] * (width + 1) for _ in range(height + 1)]
    state[height][width-1] = state[height-1][width] = config["exit"]
    for i in reversed(range(height)):
        for j in reversed(range(width)):
            stack = []
            for op in config["board_ops"]:
                if op == "CELL":
                    stack.append(grid[i][j])
                elif op == "RIGHT":
                    stack.append(state[i][j+1])
                elif op == "DOWN":
                    stack.append(state[i+1][j])
                elif op.startswith("CONST "):
                    stack.append(int(op[6:]))
                else:
                    b, a = stack.pop(), stack.pop()
                    if op == "MIN":
                        stack.append(min(a, b))
                    elif op == "MAX":
                        stack.append(max(a, b))
                    elif op == "SUB":
                        stack.append(a - b)
                    else:
                        raise ValueError(op)
            state[i][j], = stack
    return [row[:-1] for row in state[:-1]]


def native_scan(config, grid):
    import torch
    from residual_assembly.backends.qwen35.board_runtime import scan
    return scan(config, torch.tensor(grid, dtype=torch.long)).tolist()


def equality_lanes(option, windows):
    """Each bit is one literal token equality. Keep alignments within one passage."""
    positions = defaultdict(list)
    for i, word in enumerate(option):
        positions[word].append(i)
    distinct = set()
    for _, _, words in windows:
        lanes = defaultdict(int)
        for j, word in enumerate(words):
            for i in positions.get(word, ()):
                lanes[j-i] |= 1 << i
        distinct.update(lanes.values())
    return sorted(distinct)


class GridScorer:
    def __init__(self, scan=scalar_scan):
        self.runs, self.minimum = load_grids()
        self.scan = scan

    def __call__(self, option, windows):
        masks = equality_lanes(option, windows)
        # All-zero lanes contribute zero. Deduplicating equal lanes preserves the reduction.
        if not masks:
            return 0
        minima = []
        for start in range(0, len(masks), 200):
            grid = [[-200 if mask & (1 << i) else 0 for i in range(len(option))]
                    for mask in masks[start:start+200]]
            runs = self.scan(self.runs, grid)
            minima.append(self.scan(self.minimum, runs)[0][0])
        while len(minima) > 1:
            minima = [self.scan(self.minimum, [minima[i:i+200]])[0][0]
                      for i in range(0, len(minima), 200)]
        return -minima[0]
