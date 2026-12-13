import unittest

from residual_assembly.compiler.composition_plan import parse
from residual_assembly.runtime.handoffs import handoffs
from residual_assembly.runtime.native_program import execute


class ReentryTests(unittest.TestCase):
    def test_handler_can_run_native_and_explicitly_observe_its_child(self):
        cfg = parse("target qwen.compose\nnative generate answer from input.native for native:\n    emit output as raw")
        class Model:
            def __init__(self):
                self.calls = 0

            def generate(self):
                self.calls += 1
                return self.calls
        model = Model()
        parent, child = [], []
        def handler(event):
            parent.append(event.phase)
            if event.phase == "before":
                execute(cfg, model, {})
                with handoffs(lambda e: child.append(e.phase), name="child"):
                    execute(cfg, model, {})
        with handoffs(handler, name="parent"):
            result = execute(cfg, model, {})
        self.assertEqual(result.artifacts["raw"], 3)
        self.assertEqual(parent, ["before", "after"])
        self.assertEqual(child, ["before", "after"])
