"""Validate the public compiler entry points for the Snake turn program."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.grid_tick_plan import build, parse


SOURCE = Path(__file__).resolve().parents[1] / "examples/snake/snake.ra"


class ArcadePlanTests(unittest.TestCase):
    def test_roundtrip_and_reject_modified_gate(self):
        config = compile_program(SOURCE)
        plan = build_plan(config)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snake.tqc"
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path), config)
            plan["instructions"][0][1] = "head"
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_plan(path)

    def test_tick_indentation_and_scan_dispatch(self):
        with self.assertRaisesRegex(ValueError, "Indent"):
            parse("target qwen.grid\non tick:\nnext_heading = heading")
        scan = SOURCE.parents[1] / "challenges/min-path-peak.ra"
        self.assertEqual(build_plan(compile_program(scan))["kernel"], "reverse_grid_scan")

    def test_validate_register_types_and_expressions(self):
        lines = compile_program(SOURCE)["grid_tick_source"]
        for line in ("next_heading = head", "tmp = opposite(length)",
                     "tmp = unknown(head)", "tmp = head[0]", "tmp = choose(dead, head)"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                build({"grid_tick_source": [*lines, line]})
        with self.assertRaisesRegex(ValueError, "requires win"):
            build({"grid_tick_source": lines[:-1]})
