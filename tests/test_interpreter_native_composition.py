"""Compile both example programs and count actual calls across the interpreter boundary."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35 import search_evidence


HERE = Path(__file__).resolve().parents[1] / "examples/handoffs"
NATIVE = importlib.util.find_spec("residual_assembly.runtime.native_program") is not None
CHECKPOINT = os.environ.get("RA_INTERPRETER_HANDOFF_CHECKPOINT")


def example():
    spec = importlib.util.spec_from_file_location("check_read", HERE / "check_read.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Inputs(dict):
    def to(self, device):
        return self


class Tokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens, return_tensors=None, **options):
        ids = [ord(c) for c in text]
        if return_tensors == "pt":
            return Inputs(input_ids=[ids])
        return dict(input_ids=ids, offset_mapping=[(i, i + 1) for i in range(len(ids))])

    def decode(self, ids, **options):
        return "".join(map(chr, ids))


@unittest.skipUnless(NATIVE, "requires merged qwen.compose frontend and native runtime")
class ComposedHandoff(unittest.TestCase):
    def test_compiled_native_output_is_the_claim_on_the_same_selected_object(self):
        packet = json.loads((HERE / "lamp.json").read_bytes())
        for completion, verdict in [("Blue.", "supported"), ("Orange.", "contradicted")]:
            with self.subTest(completion=completion):
                reader, model = Mock(), SimpleNamespace(device="cpu")
                reader.engine = SimpleNamespace(tok=Tokenizer(), model=model)
                reader.read.side_effect = [dict(first_raw=" D", raw_text=" D: blue.\n")]

                model.generate = Mock(side_effect=lambda input_ids, **kw: [
                    input_ids[0] + list(map(ord, completion))])
                ops = Mock()
                ops.collect_evidence.side_effect = search_evidence.collect_evidence
                ops.check_claim.side_effect = lambda _, claim, cited: dict(
                    value="supported" if claim == "Blue." else "contradicted")
                out = example().run(packet, reader, evidence_ops=ops)
                reader.read.assert_called_once()
                model.generate.assert_called_once()
                ops.collect_evidence.assert_called_once()
                ops.check_claim.assert_called_once()
                self.assertIs(ops.collect_evidence.call_args.args[1], packet)
                result = out["search"]
                self.assertIs(ops.check_claim.call_args.args[2], result["artifacts"]["cited"])
                self.assertIs(ops.collect_evidence.call_args.args[2][0][0], result["artifacts"]["finding"])
                self.assertEqual(result["value"], verdict)
                self.assertEqual(ops.check_claim.call_args.args[1], completion)
                self.assertEqual(result["trace"][2]["rendered_claim"], completion)
                kwargs = model.generate.call_args.kwargs
                self.assertEqual(kwargs["max_new_tokens"], 12)
                prompt = reader.engine.tok.decode(kwargs["input_ids"][0])
                self.assertIn(packet["question"], prompt)
                self.assertIn(packet["notes"]["D"], prompt)
                self.assertNotIn(packet["notes"]["A"], prompt)
                proposal, = out["proposals"]
                self.assertEqual([s["owner"] for s in proposal["steps"]],
                                 ["host", "host", "host", "model.generate", "host"])
                receipt, = out["projections"]
                self.assertEqual((receipt["op"], receipt["phase"], receipt["owner"]),
                                 ("check_claim", "before", "host"))

    def test_policy_uses_opaque_native_forward_output_to_take_a_guarded_return(self):
        from residual_assembly.compiler import composition_plan, policy_plan
        from residual_assembly.runtime import native_program, policy
        from residual_assembly.runtime.handoffs import Projection, handoffs

        program = policy_plan.parse(["target qwen.policy", "policy longmem", "input text: text",
                                    "input alt: text", "let flag = stripped_empty(text)",
                                    "return alt if flag", "return text"])
        native = composition_plan.parse("target qwen.compose\n"
                                        "project inputs = prepare(input.request) as native_inputs\n"
                                        "native forward decide from inputs:\n    emit output as scores\n"
                                        "project flag = decision(scores) as artifact")
        packet = dict(text="material", alt="fallback")
        # Keep an opaque result by identity and derive the bool at the host projection.
        raw = SimpleNamespace(scores=[-0.25, 0.5])
        model = Mock(return_value=raw)

        def prepare(edge):
            self.assertIs(edge.frame.request, packet)
            self.assertIs(edge.value, False)  # installed operation completed
            return {"input_ids": [[len(edge.frame.artifacts["text"])]]}

        def decision(output):
            self.assertIs(output, raw)
            return output.scores[1] > output.scores[0]

        def at_port(edge):
            if (edge.frame.op, edge.phase) == ("stripped_empty", "after"):
                result = native_program.execute(native, model, {}, request=edge,
                                                projections={"prepare": prepare, "decision": decision})
                return Projection(result.artifacts["flag"])

        with handoffs(at_port, name="native_decision") as receipts:
            result = policy.execute(program, packet)
        self.assertEqual(result["value"], "fallback")
        self.assertEqual(result["trace"][-1], {"return": "alt", "if": "flag", "taken": True})
        self.assertEqual(len(result["trace"]), 2)
        model.assert_called_once_with(input_ids=[[8]])
        self.assertEqual([r["owner"] for r in receipts], ["host"])

    @unittest.skipUnless(CHECKPOINT, "set RA_INTERPRETER_HANDOFF_CHECKPOINT for the live base model")
    def test_live_read_selection_generation_and_check_once(self):
        from residual_assembly.backends.qwen35.engine import Engine
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = Engine(CHECKPOINT)
        reader = NativeSearch(engine)
        packet = json.loads((HERE / "lamp.json").read_bytes())
        ops = Mock(wraps=search_evidence)
        with patch.object(reader, "read", wraps=reader.read) as read, patch.object(
            engine.model, "generate", wraps=engine.model.generate
        ) as generate:
            out = example().run(packet, reader, evidence_ops=ops)
        read.assert_called_once()
        generate.assert_called_once()
        ops.collect_evidence.assert_called_once()
        ops.check_claim.assert_called_once()
        result = out["search"]
        self.assertEqual(result["status"], "returned")
        proposal, = out["proposals"]
        claim = proposal["claim"]
        self.assertTrue(claim)
        self.assertNotEqual(claim, packet["question"])
        _, consumed, cited = ops.check_claim.call_args.args
        self.assertEqual(consumed, claim)
        self.assertIs(cited, result["artifacts"]["cited"])
        self.assertIs(ops.collect_evidence.call_args.args[2][0][0], result["artifacts"]["finding"])
        address = result["artifacts"]["finding"]["address"]
        prompt = engine.tok.decode(generate.call_args.kwargs["input_ids"][0])
        self.assertIn(packet["question"], prompt)
        self.assertIn(packet["notes"][address], prompt)
        for other in packet["notes"].keys() - {address}:
            self.assertNotIn(packet["notes"][other], prompt)
