"""Compile-time contracts and live conformance for the external-memory challenges."""

import importlib.util
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.memory_plan import parse


CHALLENGES = Path(__file__).resolve().parents[1] / "examples" / "challenges"


class MemoryProgramTests(unittest.TestCase):
    def test_invalid_bindings(self):
        for body in (
            ["EMIT missing"],
            ["READ LAST(SLOTS) INTO e", "WRITE LAST(SLOTS) FROM e"],
            ["FOR k IN SLOTS", "CLEAR k", "END", "CLEAR k"],
            ["FOR k IN SLOTS", "READ k INTO e", "END", "EMIT e"],
            ["READ LAST(REQUESTS) INTO e"],
            ["FOR k IN SLOTS", "READ k INTO e"],
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse(["TARDIS 0.7", "INPUT SLOTS", *body])

    def test_reject_modified_execution_plan(self):
        plan = build_plan(compile_program(CHALLENGES / "collect-once.ra"))
        plan["instructions"].clear()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "changed.tqc"
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "Invalid compiled memory"):
                load_plan(path)


@unittest.skipUnless(os.getenv("RA_MEMORY_CHECKPOINT"), "set RA_MEMORY_CHECKPOINT for live Qwen")
class LiveMemoryPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from residual_assembly.backends.qwen35.latent_memory import LatentMemory

        cls.memory = LatentMemory(os.environ["RA_MEMORY_CHECKPOINT"])
        spec = importlib.util.spec_from_file_location("memory_challenges", CHALLENGES / "latent_memory.py")
        cls.reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.reference)

    def test_python_and_compiled_challenges(self):
        import torch
        from residual_assembly.backends.qwen35.memory_runtime import execute

        for name, collection in (("rotate-ring", "slots"), ("collect-once", "requests")):
            data = json.loads((CHALLENGES / f"{name}.json").read_text())
            keys = data[collection]
            memory = self.memory
            initial = memory.empty_bank()
            for key, symbol in data["put"]:
                initial, _, _ = memory.advance(initial, "B", key, memory.encode(symbol))
            # Occupied marker and off-embedding payload distinguish presence and exact vector copies.
            initial, _, _ = memory.advance(initial, "B", "K", memory.encode("-"))
            vector = torch.arange(memory.width, dtype=torch.float32) / memory.width
            initial, _, _ = memory.advance(initial, "B", "D", vector)
            if name == "rotate-ring":
                expected_bank = self.reference.rotate_right(memory, initial, keys)
                expected = [(key, *memory.advance(expected_bank, "A", key, memory.empty[:-1])[1:])
                            for key in keys]
            else:
                keys = [*keys, "K", "K"]
                expected = list(self.reference.collect_once(memory, initial, keys))
                expected_bank = initial
                for key in keys:
                    expected_bank, _, _ = memory.advance(expected_bank, "C", key, memory.empty[:-1])
            for suffix in ("ra", "tq"):
                with self.subTest(name=name, suffix=suffix):
                    plan = build_plan(compile_program(CHALLENGES / f"{name}.{suffix}"))
                    bank, entries = execute(memory, initial, keys, plan["instructions"])
                    self.assertTrue(torch.equal(bank, expected_bank))
                    self.assertEqual(len(entries), len(expected))
                    for actual, (key, value, present) in zip(entries, expected):
                        self.assertEqual((actual.key, actual.present), (key, present))
                        self.assertTrue(torch.equal(actual.value, value))
