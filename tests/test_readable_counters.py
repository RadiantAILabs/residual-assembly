import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.counter_source import compile_counter_source


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ReadableCountersTests(unittest.TestCase):
    def test_challenges_match_numbered_programs(self):
        with TemporaryDirectory() as tmp:
            compiled = Path(tmp) / "program.tqc"
            for name in ("complete-pairs", "cancel-stones"):
                with self.subTest(name=name):
                    path = EXAMPLES / "challenges" / name
                    plan = build_plan(compile_program(path.with_suffix(".ra")))
                    compiled.write_text(json.dumps(plan))
                    self.assertEqual(load_plan(compiled)["counter_ops"],
                                     json.loads(path.with_suffix(".json").read_text()))

    def test_all_shipped_ra_programs_use_compiler_targets(self):
        for path in EXAMPLES.rglob("*.ra"):
            with self.subTest(source=path.name):
                self.assertTrue(path.read_text().startswith("target qwen."))
                build_plan(compile_program(path))
                if path.with_suffix(".tq").exists():
                    self.assertEqual(build_plan(compile_program(path)),
                                     build_plan(compile_program(path.with_suffix(".tq"))))

    def test_counted_take_branches_to_success_only_after_last_take(self):
        template = ("target qwen.counters\ncounters items, groups\n"
                    "again:\n    {}\n    halt\n"
                    "complete:\n    inc groups -> again\nempty:\n    inc items -> complete")
        for count in (1, 2, 3):
            with self.subTest(count=count):
                short = f"take {count} from items else empty -> complete"
                steps = ["take items else empty"] * count
                steps[-1] += " -> complete"
                self.assertEqual(compile_counter_source(template.format(short)),
                                 compile_counter_source(template.format("\n    ".join(steps))))

    def test_counted_take_requires_positive_literal(self):
        for count in ("0", "-1", "2.5", "groups"):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "Line 3"):
                compile_counter_source("target qwen.counters\ncounters items, groups\n"
                                       f"take {count} from items else empty\nempty:\nhalt")

    def test_unknown_destination(self):
        with self.assertRaisesRegex(ValueError, "Line 3"):
            compile_counter_source("target qwen.counters\ncounters red, blue\ninc red -> missing\nhalt")
