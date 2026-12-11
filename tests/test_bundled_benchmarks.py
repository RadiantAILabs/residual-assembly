"""Exercise each published policy through the same compiler and executor used by the CLI."""
import hashlib
import json
import unittest
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from residual_assembly.benchmarks import PROGRAMS, program_source
from residual_assembly.compiler import compile_program
from residual_assembly.compiler.main import main
from residual_assembly.runtime.policy import execute


class BundledBenchmarkTests(unittest.TestCase):
    def test_named_and_file_compilation_produce_identical_artifacts(self):
        with TemporaryDirectory() as directory:
            named = Path(directory) / "named.tqc"
            source = Path(directory) / "source.ra"
            file_plan = Path(directory) / "file.tqc"
            source.write_bytes(program_source("mmlu-pro").read_bytes())
            with patch("sys.argv", ["ra-compile", "--policy", "mmlu-pro", "-o", str(named)]):
                main()
            with patch("sys.argv", ["ra-compile", str(source), "-o", str(file_plan)]):
                main()
            self.assertEqual(named.read_bytes(), file_plan.read_bytes())

    def test_portable_examples(self):
        longbench = "  Filed.\nAnswer: \\boxed{\\text{A}}\n\t"
        examples = {
            "ruler": ("tests/fwe-closed.json", "  1. pear 2. plum 3. mint\n"),
            "longmemeval": ("tests/native.json", "Linen.  \n"),
            "longbench-scoped": ("tests/bypass.json", longbench),
            "longbench-qwen-choice": ("tests/bypass.json", longbench),
            "mmlu-pro": ("fixtures/cli-example.json", "B"),
            "gpqa-diamond": ("fixtures/cli-example.json", "Answer: B"),
            "livecodebench-v6": ("fixtures/cli-example.json", None),
        }
        self.assertEqual(examples.keys(), PROGRAMS.keys())
        for name, (fixture, expected) in examples.items():
            with self.subTest(policy=name):
                suite, _ = PROGRAMS[name]
                packet = files("residual_assembly.benchmarks").joinpath(suite, *fixture.split("/"))
                plan = compile_program(program_source(name))
                result = execute(plan, json.loads(packet.read_text(encoding="utf-8")))
                if name == "livecodebench-v6":
                    digest = hashlib.sha256(result["value"].encode("utf-8")).hexdigest()
                    self.assertEqual(digest, "2c67c8f8f8c07cabcd8e385ec884997c82187272775b3f297ebef48a795a640a")
                else:
                    self.assertEqual(result["value"], expected)
