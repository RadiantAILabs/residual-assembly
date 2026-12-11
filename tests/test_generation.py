"""Conformance checks for generation source, compiled plans, and head scaling."""

import json
import tempfile
import unittest
from pathlib import Path

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.generation_plan import parse

SOURCE = Path(__file__).resolve().parents[1] / "examples/read-backwards.ra"

ALTERNATE_READ = """\
target qwen.generate
source = input.tokens.reversed()

for each output token:
    value = read(source.next()) using block[3].head[7]
    at block[27]:
        head[5].output *= 0.5
    emit greedy using value
"""


class GenerationTests(unittest.TestCase):
    def test_default_read_binding(self):
        config = compile_program(SOURCE)
        self.assertEqual(config["address"], "reverse")
        self.assertEqual(config["read_site"], [27, 1])
        explicit = SOURCE.read_text().replace(
            "read(source.next())", "read(source.next()) using block[27].head[1]"
        )
        self.assertEqual(parse(explicit), config)

    def test_override_survives_plan_round_trip(self):
        config = parse(ALTERNATE_READ)
        self.assertEqual(config["read_site"], [3, 7])
        self.assertEqual(config["head_scales"], [[27, 5, 0.5]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.tqc"
            plan = build_plan(config)
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path), config)

            plan["cursor"] = "model"
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_plan(path)

    def test_invalid_programs(self):
        source = SOURCE.read_text()
        replacements = (
            ("source.next()", "other.next()"),
            ("using value", "using missing"),
            ("    emit", "emit"),
            ("read(source.next())", "read(source.next()) using block[0].head[1]"),
        )
        for original, invalid in replacements:
            with self.subTest(replacement=invalid), self.assertRaises(ValueError):
                parse(source.replace(original, invalid))

    def test_scale_changes_only_selected_slice(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        from residual_assembly.backends.qwen35.transfer_runtime import scale_output_slice

        activations = torch.ones(1, 2, 8)
        scale = scale_output_slice(1, 2, 0.5)
        (changed,) = scale(None, (activations,))

        expected = activations.clone()
        expected[:, -1, 2:4] = 0.5
        self.assertTrue(torch.equal(changed, expected))
        self.assertTrue((activations == 1).all())
