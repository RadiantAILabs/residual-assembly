"""Safe synthetic regressions for the installed policy compiler and runtime."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._longbench import game, ops
from residual_assembly.policies._longbench.inputs import original, parts
from residual_assembly.policies._longbench.support import sha
from gym_mcqa import _parse_answer_letter_strict_boxed

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
NAMES = ("scoped", "qwen-choice")


def fixture(name):
    return json.loads((HERE / (name + ".json")).read_bytes())["row"]


def run(name, row):
    return execute(compile_program(BUNDLE / (name + ".ra")), {"row":row})


def with_native(row, text):
    return dict(row, native_observation=dict(prompt_sha256=sha(original(row).encode()), prediction=text))


class PolicyTests(unittest.TestCase):
    def test_plan_roundtrip(self):
        pins = json.loads((BUNDLE / "receipts/source-pins.json").read_bytes())["plan_checks"]
        verified = set()
        with tempfile.TemporaryDirectory() as temp:
            for src in (*BUNDLE.rglob("*.ra"), *BUNDLE.rglob("*.tq")):
                config = compile_program(src)
                path = Path(temp) / src.with_suffix(".tqc").name
                path.write_text(json.dumps(build_plan(config)))
                self.assertEqual(load_plan(path), config)
                if src.stem in pins:
                    self.assertEqual(sha(src.read_bytes()), pins[src.stem]["source_sha256"])
                    data = json.dumps(build_plan(config), sort_keys=True, separators=(",", ":")).encode()
                    self.assertEqual(sha(data), pins[src.stem]["canonical_plan_sha256"])
                    verified.add(src.stem)
        self.assertEqual(verified, set(pins))
        self.assertEqual(len(verified), 5)

    def test_lazy_compiler(self):
        code = ("import sys; from residual_assembly.compiler import compile_program; from pathlib import Path;"
                "compile_program(Path(sys.argv[1]));"
                "assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
        subprocess.run([sys.executable, "-B", "-c", code, str(BUNDLE/"qwen-choice.ra")], check=True)

    def test_weight_free_whitespace_and_guards(self):
        row = fixture("bypass")
        with patch.dict(os.environ, {}, clear=True):
            for name in NAMES:
                actual = run(name, row)
                self.assertEqual(actual["value"].encode(), b"  Filed.\nAnswer: \\boxed{\\text{A}}\n\t")
                calls = {s.get("call") for s in actual["trace"]}
                self.assertFalse(calls & {"signed_grid_scores","equal_grid_views","unscoped_writer_scores"})

    def test_unparsed_native_is_not_repaired(self):
        row = with_native(fixture("bypass"), "\t A\n")
        for name in NAMES:
            text = run(name, row)["value"]
            self.assertEqual(text, "\t A\n")
            self.assertIsNone(_parse_answer_letter_strict_boxed(text.strip(), set("ABCD"))[0])

    def test_official_last_box(self):
        text = "Answer: \\boxed{A} then \\boxed{\\text{B: the blue shelf}}"
        self.assertEqual(_parse_answer_letter_strict_boxed(text.strip(), set("ABCD"))[0], "B")
        tail = text + " \\boxed{"
        self.assertIsNone(_parse_answer_letter_strict_boxed(tail.strip(), set("ABCD"))[0])

    def test_refuse_grading_fields(self):
        for name in NAMES:
            with self.assertRaisesRegex(ValueError, "expected prompt or document/question/options"):
                run(name, dict(fixture("bypass"), answer="D"))

    def test_stale_native(self):
        row = fixture("bypass")
        row["question"] += " "
        for name in NAMES:
            with self.assertRaisesRegex(ValueError, "exact input prompt"):
                run(name, row)

    def test_lossless_original_inputs(self):
        row = fixture("passage")
        row["options"][0] = " wool – indigo  "
        raw = original(row)
        self.assertEqual(parts(raw), (row["document"], row["question"], row["options"]))
        self.assertEqual(ops.named_windows({"prompt":raw}), ops.named_windows(row))

    def test_scoped_renaming_permutation_and_id_invariance(self):
        for index, subject in enumerate(("Cobalt Ledger", "Pine Catalogue", "Silver Map", "River Index")):
            row = fixture("passage")
            for key in ("document", "question"):
                row[key] = row[key].replace("Amber Atlas", subject)
            answer = row["options"].pop(2)
            row["options"].insert(index, answer)
            row["id"] = "unused-by-route-" + str(10671 + index)
            trace = run("scoped", row)
            self.assertEqual(trace["value"], ops.boxed("ABCD"[index]))
            self.assertNotIn("carry", {s.get("let") for s in trace["trace"]})

    def test_repeated_source_tie_preserves_native(self):
        row = fixture("passage")
        row["options"][0] = row["options"][2]
        row = with_native(row, " Verbatim.\n")
        for name in NAMES:
            self.assertEqual(run(name, row)["value"], " Verbatim.\n")

    def test_scope_boundaries(self):
        row = fixture("passage")
        public = ops.public(row)
        b = ops.named_windows(row)
        self.assertEqual(b["anchor"], "Amber Atlas")
        self.assertEqual(len(b["windows"]), 2)
        for wide, narrow in zip(*b["windows"], strict=True):
            self.assertLessEqual(wide[0], narrow[0])
            self.assertLessEqual(narrow[1], wide[1])
            self.assertIn(b["anchor"], public.document[narrow[0]:narrow[1]])
        self.assertEqual(ops.signed_grid_scores(b)[2], [3,3])
        self.assertTrue(ops.calibrated_gate(b))

    def test_weak_local_support(self):
        row = fixture("passage")
        row["document"] = row["document"].replace("copper cedar circles", "copper cedar triangles")
        self.assertFalse(ops.calibrated_gate(ops.named_windows(row)))

    def test_two_source_bypass(self):
        row = fixture("passage")
        row["question"] = "In the software manual, what differences do the two cases report on Amber Atlas?"
        row["document"] = "The first case: " + row["document"] + "\nThe second case: " + row["document"]
        self.assertTrue(ops.public(row).compact)
        self.assertIsNone(ops.named_windows(row))

    def test_masked_max_and_tie(self):
        self.assertEqual(ops.unique_letter([-2., 1., 1., -3.]), "")
        self.assertEqual(ops.unique_letter([-2., -1., -9., -3.]), "B")

    def test_game_scope_and_named_gate_are_disjoint(self):
        row = fixture("game")
        row["question"] = "In the Amber Atlas software manual, which of the following players earned the most gold?"
        row["document"] = "Amber Atlas. Amber Atlas. " + row["document"]
        self.assertTrue(game.scope(row))
        binding = ops.named_windows(row)
        self.assertEqual([len(o) for o in binding["options"]], [2]*4)
        self.assertFalse(ops.calibrated_gate(binding))

    def test_integer_series_player_identity(self):
        row = fixture("game")
        scope = game.scope(row)
        self.assertEqual(game.operands(scope, "B")["player_3"], [-3])
        self.assertEqual(game.operands(scope, "C")["player_4"], [15])
        scope["document"]["round_records"][0]["winner"] = 8
        self.assertEqual(game.operands(scope, "A")["player_1"], [1])
        scope["document"]["round_records"][0]["responses"].pop()
        self.assertEqual(game.operands(scope, "B"), {})

    def test_all_players_versus_offered_and_second_rank(self):
        options = ["player_3","player_2","player_0","player_1"]
        vals = dict(zip(options, [10, 0, 20, -5]), player_4=30)
        self.assertIsNone(game.choose("Who earned most gold?", options, vals))
        self.assertEqual(game.choose("Which listed player earned most gold?", options, vals), "C")
        self.assertEqual(game.choose("Who earned second most gold?", options, vals), "C")
        self.assertEqual(game.choose("Who earned least gold?", options, vals), "D")
        vals["player_0"] = 30
        self.assertIsNone(game.choose("Who earned second most gold?", options, vals))

    def test_new_input_needs_configured_source(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                run("qwen-choice", fixture("passage"))
            row = fixture("bypass")
            del row["native_observation"]
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                run("scoped", row)

    def test_wrong_checkpoint_fails_before_inference(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"QWEN_MODEL":root}):
            Path(root, "REVISION").write_text("different-model\n")
            with self.assertRaisesRegex(ValueError, "checkpoint revision"):
                run("qwen-choice", fixture("passage"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
