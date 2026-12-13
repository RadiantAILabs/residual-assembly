import json
import re
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from residual_assembly.contracts import literal_trace, search_trace


class Tokenizer:
    eos_token_id = 0

    def __init__(self):
        self.pieces = ["<eos>"]

    def __len__(self):
        return len(self.pieces)

    def __call__(self, text, **kwargs):
        ids, offsets = [], []
        for match in re.finditer(r" ?[a-z]+|.", text, re.S):
            piece = match.group()
            if piece not in self.pieces:
                self.pieces.append(piece)
            ids.append(self.pieces.index(piece))
            offsets.append(match.span())
        return {"input_ids": ids, "offset_mapping": offsets}

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[token] for token in ids)


def literal(data="sun cow"):
    tokenizer = Tokenizer()
    prompt = "Input: " + data + "\nOutput:"
    encoded = tokenizer(prompt)
    first, second = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if 6 < b <= 7 + len(data)
                     and re.fullmatch(r" [a-z]+", prompt[a:b])]
    schedule = [second, first]
    source = encoded["input_ids"]
    tokens = [source[second], source[first], 0]
    steps = []
    for index, token in enumerate(tokens):
        position = schedule[index] if index < 2 else None
        row = dict(source_token_position=position, emitted=token, model_winner=token,
                   read_sites=[[27, position], [31, position]] if position is not None else [])
        if position is not None:
            row["source_token"] = source[position]
        if index:
            row["input_feedback"] = [tokens[index-1]]
        steps.append(row)
    return tokenizer, dict(prompt=prompt, source_schedule=schedule, steps=steps, input_ids=source, tokens=tokens,
                           stop="EOS", line=tokenizer.decode(tokens[:-1]))


class LiteralChainTests(unittest.TestCase):
    def test_fits_observed_composition_and_leaves_missing_evidence_open(self):
        tok, run = literal()
        check = lambda: literal_trace.assess("pair_swap", "sun cow", run, tok)
        self.assertEqual(check()["status"], "satisfied")
        del run["steps"][1]["input_feedback"]
        gap = check()
        self.assertTrue(gap["exact_answer"])
        self.assertEqual(gap["status"], "incomplete")
        self.assertEqual(gap["first_unobserved"]["boundary"], "decoder.feedback")

    def test_right_word_from_wrong_duplicate_address(self):
        tok, run = literal("sun sun")
        run["steps"][0]["read_sites"][1][1] = run["source_schedule"][1]
        report = literal_trace.assess("pair_swap", "sun sun", run, tok)
        self.assertTrue(report["exact_answer"])
        self.assertEqual(report["first_divergence"]["boundary"], "writer.read_sites")
        self.assertEqual(report["first_divergence"]["step"], 1)

    def test_correct_address_wrong_winner_and_corrected_emission(self):
        tok, run = literal()
        run["steps"][0]["model_winner"] = run["tokens"][1]
        report = literal_trace.assess("pair_swap", "sun cow", run, tok)
        self.assertTrue(report["exact_answer"])
        self.assertEqual(report["first_divergence"]["boundary"], "writer.winner")

    def test_release_extra_word_whitespace_and_cap(self):
        tok, run = literal()
        run["tokens"][-1] = run["tokens"][0]
        run["steps"][-1].update(model_winner=run["tokens"][-1], emitted=run["tokens"][-1])
        run.update(line=tok.decode(run["tokens"]), stop="cap")
        result = literal_trace.assess("pair_swap", "sun cow", run, tok)
        self.assertEqual(result["correct_addressed_emissions"], 2)
        self.assertEqual(result["first_divergence"]["boundary"], "release.output")
        space = tok(" ")["input_ids"][0]
        run["tokens"][-1] = space
        run["steps"][-1].update(model_winner=space, emitted=space)
        run.update(line=tok.decode(run["tokens"]), stop="cap")
        self.assertEqual(literal_trace.assess("pair_swap", "sun cow", run, tok)["first_divergence"]["boundary"],
                         "program.stop")
        run["tokens"].append(0)
        run["steps"].append(dict(source_token_position=None, read_sites=[], model_winner=0,
                                 emitted=0, input_feedback=[space]))
        run["stop"] = "EOS"
        self.assertEqual(literal_trace.assess("pair_swap", "sun cow", run, tok)["status"], "satisfied")

    def test_early_stop_and_corrupt_receipt(self):
        tok, run = literal()
        run["tokens"] = [0]
        run["steps"] = run["steps"][:1]
        run["steps"][0].update(model_winner=0, emitted=0)
        run["line"] = ""
        report = literal_trace.assess("pair_swap", "sun cow", run, tok)
        self.assertTrue(any(r["boundary"] == "content.complete" and r["status"] == "fail" for r in report["observations"]))
        run["tokens"].append(0)
        with self.assertRaises(ValueError):
            literal_trace.assess("pair_swap", "sun cow", run, tok)


class SearchChainTests(unittest.TestCase):
    def setUp(self):
        notes = {"A": "Wax is green.", "B": "Green means go."}
        self.reference = dict(notes=notes, reads=[dict(name="wax", address="A", using=[], values=["green"]),
                                                  dict(name="action", address="B", using=["wax"])], answers=["go"])
        second_prompt = "Question\n\nFacts in hand:\nwax: green\nSource text: Wax is green.\n\nNotes:\nA. Wax is green."
        self.run_result = dict(trace=[
            dict(op="read", mode="direct", name="wax", using=[], address="A", selected_address="A", source_text=notes["A"],
                 value="green", prompt="Question\n\nNotes:\nA. Wax is green."),
            dict(op="read", mode="unread", name="action", using=["wax"], address="B", selected_address="B", source_text=notes["B"],
                 value="go", prompt=second_prompt), dict(op="return", name="action", value="go")],
            status="returned", value="go")

    def test_source_producer_consumer_and_final_answer_are_separate(self):
        assess = lambda: search_trace.assess(self.reference, self.run_result)
        self.assertEqual(assess()["status"], "satisfied")
        second = self.run_result["trace"][1]
        second["address"] = "A"
        self.assertTrue(assess()["exact_answer"])
        self.assertEqual(assess()["first_divergence"]["boundary"], "read.address")
        second["prompt"] = "Question\n\nNotes:\nwax: green\nSource text: Wax is green."
        self.assertEqual(assess()["first_divergence"]["boundary"], "read.received_facts")

    def test_missing_source_and_unseen_scorer_do_not_pass(self):
        self.run_result["trace"][0]["mode"] = "relation"
        self.assertEqual(search_trace.assess(self.reference, self.run_result)["status"], "incomplete")
        self.run_result["trace"].pop(1)
        self.assertEqual(search_trace.assess(self.reference, self.run_result)["first_divergence"]["boundary"],
                         "program.read_count")

    def test_catalog_exit_status(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "ref.json").write_text(json.dumps(self.reference))
            args = [sys.executable, "-m", "residual_assembly.contracts", "search.read", "--trace",
                    str(path / "run.json"), "--input", str(path / "ref.json")]
            for outcome, run in ((0, self.run_result), (1, dict(self.run_result, value="stop")),
                                 (2, deepcopy(self.run_result))):
                if outcome == 2:
                    run["trace"][0].pop("prompt")
                (path / "run.json").write_text(json.dumps(run))
                finished = subprocess.run(args, capture_output=True, text=True)
                self.assertEqual(finished.returncode, outcome, finished.stderr)
                self.assertIn("observations", json.loads(finished.stdout))
