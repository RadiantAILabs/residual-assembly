#!/usr/bin/env python3
"""Focused policy, receipt corruption and producer-adapter tests. No model calls."""
from copy import deepcopy
import json
import os
import sys
import unittest
from types import SimpleNamespace

from prepare import ROOT, d, load_json, prepare, unique
from produce import capture_search, native_stop_ids, public_case
from verify import runner, verify


def entry(cohort, index):
    lines = (ROOT / "fixtures" / (cohort + ".jsonl")).read_text().splitlines()
    return json.loads(lines[index])


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_policy = staticmethod(runner("policy", os.environ.get("GPQA_TEST_CORE") == "1"))

    def setUp(self):
        self.rotation_pin = (ROOT / "fixtures/synthetic-rotations.sha256").read_text().strip()
        self.example = load_json(ROOT / "fixtures/cli-example.json")

    def output(self, packet):
        return self.run_policy(packet)[0]

    def test_prepare_and_literal_example(self):
        capture = load_json(ROOT / "fixtures/synthetic-capture.json")
        self.assertEqual(prepare(capture, rotation_sha256=self.rotation_pin), self.example)
        expected = load_json(ROOT / "fixtures/cli-expected.json")
        text = self.output(self.example)
        self.assertEqual((text, len(text.encode()), d.text_sha(text)),
                         (expected["value"], expected["utf8_bytes"], expected["sha256"]))

    def test_corrupt_literal_or_markers(self):
        for key, value in (("text", "Answer: B"), ("markers", ["B"]), ("markers", [None, "A"])):
            with self.subTest(key=key, value=value):
                p = deepcopy(self.example)
                p["row"]["native"][key] = value
                with self.assertRaises(ValueError):
                    self.output(p)

    def test_literal_fallback_preserves_every_byte(self):
        p = self.example
        native = p["row"]["native"]
        text = "Earlier Answer: D\nSynthetic result.\n**Answer:** A\n"
        native.update(text=text, markers=["D", "A"], sha256=d.text_sha(text))
        p["row"]["views"][1]["logits"] = [9, 1, 0, 2]
        self.assertEqual(self.output(p), text)
        del native["text"]
        self.assertEqual(self.output(p), "sha256:" + d.text_sha(text))

    def test_all_ties_use_display_order(self):
        p = self.example
        for v in p["row"]["views"]:
            v["logits"] = [0.0] * 4
        text, s = self.run_policy(p)
        self.assertEqual([r[0] for r in s["panel"]], ["A", "B", "C"])
        self.assertEqual(text, "Answer: A")

    def test_partial_tie_and_disagreeing_seconds(self):
        p = self.example
        # Original A and B tie at first on the ABCD display.
        p["row"]["views"][0]["logits"] = [5, 5, 4, 3]
        self.assertEqual(self.output(p), "Answer: B")
        # On CDAB, C precedes B in a tie at second even though B has a smaller original index.
        p["row"]["views"][2]["logits"] = [4, 2, 5, 4]
        text, s = self.run_policy(p)
        self.assertTrue(s["repeated"])
        self.assertEqual(s["runner"], "")
        self.assertEqual(text, "Answer: A")

    def test_conflicting_seconds_and_schema_abstention(self):
        # Real disjoint physics. C/C/C with seconds A/D/D keeps C.
        e = entry("physics12", 7)
        text, s = self.run_policy(e)
        self.assertEqual((s["native"], s["repeated"], s["runner"]), ("C", True, ""))
        self.assertEqual(text, "sha256:" + e["row"]["native"]["sha256"])
        e = entry("development26", 23)
        text, s = self.run_policy(e)
        self.assertEqual(s["panel"], [])
        self.assertEqual(text, "sha256:" + e["row"]["native"]["sha256"])

    def test_genuine_guard_and_separate_rank_change(self):
        text, s = self.run_policy(entry("development26", 25))
        self.assertEqual((s["pair"], s["native"], s["forward"], s["reverse"], s["match"],
                          s["incumbent"], s["runner"], text), (["A", "D"], "A", "D", "D", "D", "D", "", "Answer: D"))
        text, s = self.run_policy(entry("development26", 24))
        self.assertEqual((s["pair"], s["incumbent"], s["runner"], text), ([], "D", "B", "Answer: B"))

    def test_reverse_disagreement_and_ground_condition(self):
        _, s = self.run_policy(entry("physics12", 9))
        self.assertEqual((s["match"], s["forward"], s["reverse"], s["agree"]), ("C", "C", "A", False))
        p = entry("development26", 25)
        g = p["row"]["guard"]["reverse"]["ground"]
        g["value_fold_sha256"] = d.EMPTY
        _, s = self.run_policy(p)
        self.assertEqual((s["reverse"], s["incumbent"]), ("", "A"))

    def test_negative_and_tied_blind_margins(self):
        p = entry("development26", 25)
        match = p["row"]["guard"]["match"]
        self.assertTrue(all(yes < no for yes, no in match["yes_no"]))
        self.assertEqual(self.run_policy(p)[1]["match"], "D")
        match["yes_no"] = [[0, 2], [3, 5]]
        _, s = self.run_policy(p)
        self.assertEqual((s["match"], s["incumbent"]), ("A", "A"))

    def test_deferred_blind_or_writer(self):
        for name in ("blind", "forward", "reverse", "match"):
            with self.subTest(name=name):
                p = entry("development26", 25)
                p["row"]["guard"][name] = None
                if name == "blind":
                    p["row"]["guard"]["match"] = None
                self.assertEqual(self.run_policy(p)[1]["incumbent"], "A")

    def test_reject_unbound_parent_and_evidence_order(self):
        for mode in ("blind", "notes", "writer", "score", "span", "token", "omitted"):
            with self.subTest(mode=mode):
                p = entry("development26", 25)
                guard = p["row"]["guard"]
                if mode == "blind":
                    guard["match"]["prediction_sha256"] = d.EMPTY
                elif mode == "notes":
                    guard["match"]["note_sha256"].reverse()
                elif mode == "writer":
                    guard["reverse"]["writer_sources"].reverse()
                elif mode == "score":
                    guard["forward"]["first_yes_no"].reverse()
                elif mode == "span":
                    guard["reverse"]["writer_sources"][0]["note_chars"][0] = 1
                elif mode == "token":
                    guard["forward"]["writer"]["single_token"] = 32
                else:
                    p["row"]["guard"] = None
                with self.assertRaises(ValueError):
                    self.output(p)

    def test_reject_incomplete_rotations_false_indices_and_scores(self):
        for mode in ("missing", "partial", "permutation", "swapped", "bool", "nan", "inf", "overflow", "range", "index"):
            with self.subTest(mode=mode):
                p = deepcopy(self.example)
                views = p["row"]["views"]
                if mode == "missing":
                    views.clear()
                elif mode == "partial":
                    views.pop()
                elif mode == "permutation":
                    views[2]["order"] = [0, 2, 1, 3]
                elif mode == "swapped":
                    views.reverse()
                elif mode == "range":
                    views[0]["ranges"][0][1] = 20
                elif mode == "index":
                    views[0]["order"][0] = False
                else:
                    views[0]["logits"][0] = {"bool": True, "nan": float("nan"), "inf": float("inf"),
                                             "overflow": 10**1000}[mode]
                with self.assertRaises(ValueError):
                    self.output(p)

    def test_reject_private_or_staged_fields(self):
        for field in ("id", "selected", "matched", "winner", "gold", "eligible", "final_answer", "correct"):
            p = deepcopy(self.example)
            p["row"][field] = "A"
            with self.assertRaises(ValueError):
                self.output(p)
        self.example["answer"] = "A"
        with self.assertRaises(ValueError):
            self.output(self.example)
        with self.assertRaises(ValueError):
            json.loads('{"row":null,"row":null}', object_pairs_hook=unique)

    def test_mixed_rotation_cannot_be_imported(self):
        capture = load_json(ROOT / "fixtures/synthetic-capture.json")
        capture["rotations"]["views"][0].update(prompt_sha256=d.EMPTY, logits=[1, 3, 2, 4])
        with self.assertRaisesRegex(ValueError, "rotation receipt fingerprint"):
            prepare(capture, rotation_sha256=self.rotation_pin)

    def test_partial_cohort_cannot_be_ranked(self):
        p = entry("physics3", 0)
        with self.assertRaises(ValueError):
            self.output(p)

    def test_prepare_requires_same_sources_and_actual_native_bytes(self):
        base = load_json(ROOT / "fixtures/synthetic-capture.json")
        for field in ("id", "model_manifest", "source_sha256", "native_generation", "gate"):
            with self.subTest(field=field):
                p = deepcopy(base)
                if field == "native_generation":
                    p["native"]["raw_generation"] = "</think>Answer: B<|im_end|>"
                elif field == "gate":
                    p["search"] = {"eligible": True}
                else:
                    p["rotations"][field] = "altered"
                with self.assertRaises(ValueError):
                    prepare(p, rotation_sha256=self.rotation_pin)

    def test_producer_routes_real_call_roles_without_a_scorer(self):
        # Synthetic native indicates a second candidate in the reasoning channel.
        cap = load_json(ROOT / "fixtures/synthetic-capture.json")
        n = cap["native"]
        n["raw_generation"] = "The best answer is D.</think>Answer: A<|im_end|>"
        calls = []
        def stub(role, packet):
            calls.append((role, packet))
            return dict(status="returned", value="Synthetic independent prediction.")
        search = capture_search(cap["case"]["id"], public_case(cap["case"]), n, stub)
        self.assertEqual([c[0] for c in calls], ["forward", "reverse", "blind", "match"])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(list(calls[0][1]["notes"]), ["B", "C"])
        self.assertEqual(calls[2][1]["notes"], {"A": calls[2][1]["question"]})
        self.assertIn("Synthetic independent prediction.", search["match"]["packet"]["question"])

    def test_native_stopping_conventions_without_a_draw(self):
        config = SimpleNamespace(eos_token_id=248044)
        tokenizer = SimpleNamespace(eos_token_id=248046)
        self.assertEqual(native_stop_ids(config, tokenizer), {248044})
        self.assertEqual(native_stop_ids(config, tokenizer, "model-and-tokenizer"), {248044, 248046})
        from prepare import native_receipt
        boundary = deepcopy(load_json(ROOT / "fixtures/synthetic-capture.json")["native"])
        boundary.update(native_stop_ids=[248044], stop="length", token_ids=[1] * 32767 + [248046],
                        raw_generation="</think>Answer: A<|im_end|>", prediction="Answer: A<|im_end|>")
        self.assertTrue(native_receipt(boundary)["thinking_closed"])
        boundary["native_stop_ids"] = [248044, 248046]
        with self.assertRaises(ValueError):
            native_receipt(boundary)
        base = load_json(ROOT / "fixtures/synthetic-capture.json")
        for token, end in [(248044, "<|endoftext|>"), (248046, "<|im_end|>")]:
            cap = deepcopy(base)
            cap["native"]["token_ids"][-1] = token
            cap["native"]["raw_generation"] = "</think>Answer: A" + end
            self.assertEqual(prepare(cap, rotation_sha256=self.rotation_pin), self.example)

    def test_archived_vectors_and_model_free_imports(self):
        summary = verify(os.environ.get("GPQA_TEST_CORE") == "1")
        self.assertEqual(summary["cohorts"]["development26"]["correct"]["rank"], 19)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)


if __name__ == "__main__":
    unittest.main()
