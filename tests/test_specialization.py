"""Check the archived comparisons and exercise the example's binding without weights."""
import importlib.util
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

from residual_assembly.compiler import compile_program

ROOT = Path(__file__).resolve().parents[1] / "examples/specialization"


class SpecializationTest(unittest.TestCase):
    def test_paired_scores(self):
        counts = runpy.run_path(str(ROOT / "verify.py"))["verify"]()
        combined = [sum(pair) for pair in zip(counts["stress", "depots"],
                                               counts["replication", "depots"])]
        self.assertEqual(combined, [320, 193, 232, 318, 86, 0])

    def test_plans(self):
        for task, pairs in (("depots", [["a", "b"], ["c", "d"]]),
                            ("ledger", [["a", "c"], ["b", "d"]])):
            plan = compile_program(ROOT / f"{task}.ra")
            calls = [x for x in plan["native_program"] if x["op"] == "forward"]
            self.assertEqual([x["sites"]["inputs"] for x in calls], pairs + [["left", "right"]])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch", "transformers")),
                         "requires Qwen extras")
    def test_receiver_gets_soft_operands(self):
        import torch

        run = runpy.run_path(str(ROOT / "run.py"))["run"]

        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding.from_pretrained(torch.eye(11))
                self.model = SimpleNamespace(embed_tokens=self.emb, layers=[], norm=None)
                self.received = []

            def get_output_embeddings(self):
                return self.emb

            def forward(self, input_ids, use_cache, logits_to_keep):
                received = self.emb(input_ids)
                slots = (input_ids[0] < 10).nonzero().flatten()[-2:]
                self.received.append(received[0, slots])
                logits = torch.zeros(1, 1, 11)
                logits[0, 0, (6, 2, 10)[len(self.received)-1]] = 2
                return SimpleNamespace(logits=logits)

        model = Stub()
        engine = SimpleNamespace(model=model, body=model.model, head=model.emb,
                                 encode=lambda s: [int(c) if c.isdigit() else 10 for c in s],
                                 tok=SimpleNamespace(decode=lambda ids: str(ids[0])))
        result = run(engine, "depots", [6, 0, 9, 7])
        self.assertEqual(result, {"left": "6", "right": "2", "answer": "10"})
        self.assertEqual(model.received[0].argmax(-1).tolist(), [6, 0])
        self.assertEqual(model.received[1].argmax(-1).tolist(), [9, 7])
        logits = torch.eye(10)[[6, 2]] * 2
        torch.testing.assert_close(model.received[2][:, :10], logits.softmax(-1))
        self.assertFalse(model.emb._forward_hooks)
