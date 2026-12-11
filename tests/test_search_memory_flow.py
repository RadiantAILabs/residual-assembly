"""Typed evidence between the search, memory and writer instructions."""
import importlib.util
import unittest
from unittest.mock import Mock, patch

from residual_assembly.compiler.search_plan import parse
from residual_assembly.backends.qwen35.search import _execute


class SearchMemoryFlowTests(unittest.TestCase):
    def test_literal_request_claim(self):
        steps = parse('target qwen.search\nread r = "Which note?"\n'
                      'check v = input.question against r\nreturn v')["search_steps"]
        self.assertEqual(steps[1], dict(op="check", name="v", claim_from="question", source="r"))

    def test_read_budget_only_changes_the_value_generation(self):
        template = 'target qwen.search\nread r = "Which note?" from unread for %d tokens\nreturn r'
        self.assertEqual(parse(template % 32)["search_steps"][0]["value_limit"], 32)
        with self.assertRaises(ValueError):
            parse(template % 0)

    def test_only_evidence_sets_can_be_stored(self):
        with self.assertRaises(ValueError):
            parse('target qwen.search\nground g = "Which cue?"\nstore g at D\nreturn g')

    def test_memory_slots_are_validated_on_plan_load(self):
        from residual_assembly.compiler.search_plan import build
        with self.assertRaises(ValueError):
            build({"search_steps": [{"op": "recall", "name": "r", "slot": "A"},
                                    {"op": "return", "name": "r"}]})

    @unittest.skipUnless(importlib.util.find_spec("torch")
                         and importlib.util.find_spec("transformers"), "Qwen dependencies")
    def test_missing_slot_returns_empty(self):
        steps = parse("target qwen.search\nrecall r from I\nreturn r")["search_steps"]
        with patch("residual_assembly.backends.qwen35.search_evidence_memory.EvidenceMemory") as memory:
            memory.return_value.recall.return_value = None
            result = _execute(steps, {"question": "Which cue?", "notes": {}}, Mock())
        self.assertEqual((result["status"], result["failed_stage"]), ("empty", "r"))
        self.assertFalse(result["trace"][0]["present"])
