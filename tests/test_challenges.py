"""Check shipped challenge programs against small independent reference cases."""
import importlib.util
import itertools
import json
import unittest
from pathlib import Path

from residual_assembly.compiler import compile_program

CHALLENGES = Path(__file__).resolve().parents[1] / "examples" / "challenges"


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers")),
                     "requires Qwen extras")
class ChallengeTests(unittest.TestCase):
    def test_grid_routes(self):
        from residual_assembly.backends.qwen35.board_runtime import parse_grid, scan

        for source, score in (("min-path-sum", sum), ("min-path-peak", max)):
            plan = compile_program(CHALLENGES / (source + ".tq"))
            for text in ("-1000", "-8 -4 -9", "-3\n-7", "-8 4\n-3 -6",
                         (CHALLENGES / "terrain.txt").read_text().strip()):
                grid = parse_grid(text)
                def paths(r, c):
                    value = int(grid[r, c])
                    if (r, c) == (grid.shape[0]-1, grid.shape[1]-1):
                        yield [value]
                    for i,j in ((r+1,c),(r,c+1)):
                        if i < grid.shape[0] and j < grid.shape[1]:
                            for rest in paths(i,j):
                                yield [value, *rest]
                with self.subTest(source=source, text=text):
                    self.assertEqual(int(scan(plan, grid)[0, 0]), min(map(score, paths(0, 0))))

    def test_counter_programs(self):
        # This test checks program assembly independently of Qwen accuracy.
        from residual_assembly.backends.qwen35.counter_machine import execute
        class ReferenceCell:
            def step(self, digit, direction, carry):
                n = int(digit) + (1 if direction == "+" else -1) * int(carry)
                return str(n % 10), str(int(n < 0 or n > 9))

        for source in ("complete-pairs", "cancel-stones"):
            program = json.loads((CHALLENGES / (source + ".json")).read_text())
            for a, b in itertools.product((0, 1, 2, 3, 10), (0,) if source == "complete-pairs" else (0, 1, 3)):
                rows = list(execute(ReferenceCell(), program, str(a), str(b), cap=32))
                expected = (0, a // 2) if source == "complete-pairs" else (max(0, a-b), max(0, b-a))
                with self.subTest(source=source, a=a, b=b):
                    self.assertTrue(rows[-1]["halted"])
                    self.assertEqual(tuple(map(int, rows[-1]["counters"])), expected)
