"""Check readable source against the shipped TARDIS programs and target constraints."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan


ROOT = Path(__file__).resolve().parents[1]


class ReadableBindingTests(unittest.TestCase):
    def test_example_plans_are_identical(self):
        examples = ROOT / "examples"
        fixtures = ROOT / "tests" / "fixtures" / "dialects"
        pairs = [(source, fixtures / source.with_suffix(".tq").name)
                 for source in sorted((examples / "bindings").glob("*.ra"))]
        pairs += [(examples / f"{name}.ra", examples / f"{name}.tq")
                  for name in ("reverse-records", "sum-records")]
        self.assertEqual({old.read_text().splitlines()[0] for _, old in pairs},
                         {f"TARDIS 0.{n}" for n in range(1, 7)})
        with TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "output.tqc"
            for source, dialect in pairs:
                with self.subTest(source=source.name):
                    config = compile_program(source)
                    plan = build_plan(config)
                    self.assertEqual(plan, build_plan(compile_program(dialect)))
                    plan_path.write_text(json.dumps(plan))
                    self.assertEqual(load_plan(plan_path), config)

    def compile_text(self, text):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "program.ra"
            source.write_text(text)
            return compile_program(source)

    def test_extended_controls(self):
        config = self.compile_text(
            "target qwen.spans\nsource = input.mixed_words\nstop at copied_line\n"
            "for each output token:\n    retain clean prefill\n    prefill redirect pca 0.7\n"
            "    read reverse\n    observe boundary\n    suppress boundary until steps 3\n    emit greedy"
        )
        self.assertEqual(config["prefill_cache"], "clean")
        self.assertEqual(config["boundary_until"], 3)
        self.assertTrue(config["observe_boundary"])
        self.assertEqual(config["address"], "reverse")
        self.assertEqual(self.compile_text("target qwen.reversal\nfor each output token:\n"
                                           "    suppress conflict once\n    emit greedy"),
                         {"address": "none", "scale": 1, "suppress": True})

    def test_invalid_programs(self):
        for source in (
            "target qwen.records\nemit input.integers.reverse as decimal",
            "target qwen.grid\nscan from bottom_right exit 0:\n    store arbitrary(cell)",
            "target qwen.lookup\nword = predecessor(anchor, ordinal)\nemit word silently",
            "target qwen.reversal\nfor each output token:\n    read forward\n    emit greedy",
            "target qwen.spans\nsource = input.unknown\nstop at data_line\n"
            "for each output token:\n    read forward\n    emit greedy",
            "target qwen.reversal\nfor each output token:\nemit greedy",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.compile_text(source)
