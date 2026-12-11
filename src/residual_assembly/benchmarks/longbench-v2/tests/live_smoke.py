#!/usr/bin/env python3
"""Fresh synthetic writer and game computations on a provisioned local CPU."""
import json
from pathlib import Path
from unittest import TestCase, main

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._longbench.support import checkpoint, sha
from residual_assembly.policies._longbench.inputs import original

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent


class LiveSmoke(TestCase):
    def run_case(self, program, name, row=None):
        packet = {"row":row} if row is not None else json.loads((HERE / (name + ".json")).read_bytes())
        return execute(compile_program(BUNDLE / (program + ".ra")), packet, checkpoint())

    def test_unscoped_forward(self):
        run = self.run_case("qwen-choice", "passage")
        scores, = (s["value"] for s in run["trace"] if s.get("call") == "unscoped_writer_scores")
        self.assertEqual(len(scores), 4)
        # This is a live interface check on a fresh row, without a grading key.
        self.assertEqual(scores.count(max(scores)), 1)
        print(json.dumps(dict(fixture="passage", ordered_trained_logits=scores, value=run["value"])))
        self.assertEqual(run["value"], "Answer: \\boxed{" + "ABCD"[scores.index(max(scores))] + "}")

    def test_compiled_game(self):
        run = self.run_case("scoped", "game")
        totals, = (s["value"] for s in run["trace"] if s.get("call") == "game_totals")
        self.assertEqual(list(sorted(totals.values())), [-3, 2, 4, 8, 15])
        print(json.dumps(dict(fixture="game", player_totals=totals, value=run["value"])))
        self.assertEqual(run["value"], "Answer: \\boxed{B}")

    def named_game(self, change, expected_totals):
        row = json.loads((HERE / "game.json").read_bytes())["row"]
        row["question"] = "In the Amber Atlas software manual, which of the following players earned the most gold?"
        doc = json.loads(row["document"])
        change(doc)
        row["document"] = "Amber Atlas. Amber Atlas. " + json.dumps(doc)
        expected = "  Shelf note.\nAnswer: \\boxed{D}\n "
        row["native_observation"] = dict(prompt_sha256=sha(original(row).encode()), prediction=expected)
        result = self.run_case("qwen-choice", "game", row)
        self.assertEqual(result["value"], expected)
        totals, = (s["value"] for s in result["trace"] if s.get("call") == "game_totals")
        self.assertEqual(totals, expected_totals)
        calls = [s.get("call") for s in result["trace"]]
        self.assertNotIn("unscoped_writer_scores", calls)
        self.assertIn("native_bypass", calls)

    def test_invalid_game_carries_native(self):
        self.named_game(lambda doc: doc["round_records"][0]["responses"].pop(), {})

    def test_tied_game_carries_native(self):
        def tie(doc):
            doc["player_data"][0]["utility"] = doc["player_data"][1]["utility"][:]
        self.named_game(tie, dict(zip((f"player_{i}" for i in range(5)), [8, 8, 2, -3, 15])))


if __name__ == "__main__":
    main(verbosity=2)
