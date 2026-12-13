"""Model-free conformance for native search claim, citation and compose operands."""

import copy
from hashlib import sha256
import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest
from types import SimpleNamespace

from residual_assembly.backends.qwen35.search import _value_span
from residual_assembly.backends.qwen35.search_claim import LABELS, classify_scores
from residual_assembly.backends.qwen35.search_evidence import (
    check_claim, collect_evidence, verify_evidence, write_evidence,
)


class TestTokenizer:
    """Reversible small vocabulary for checking the actual scorer/decoder inputs."""

    is_fast = True
    pieces = ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "Yes", "No", "Unknown"]
    eos_token_id = 0

    def __call__(self, text, *, add_special_tokens, truncation, return_offsets_mapping):
        assert (add_special_tokens, truncation, return_offsets_mapping) == (False, False, True)
        pattern = "|".join(map(re.escape, self.pieces)) + "|."
        ids, offsets = [], []
        for match in re.finditer(pattern, text, re.DOTALL):
            piece = match[0]
            ids.append(self.pieces.index(piece) if piece in self.pieces else ord(piece) + len(self.pieces))
            offsets.append(match.span())
        return dict(input_ids=ids, offset_mapping=offsets)

    def encode(self, text, *, add_special_tokens=False):
        return self(text, add_special_tokens=add_special_tokens, truncation=False,
                    return_offsets_mapping=True)["input_ids"]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(self.pieces[i] if i < len(self.pieces) else chr(i - len(self.pieces)) for i in ids)

    def convert_tokens_to_ids(self, tokens):
        return [self.pieces.index(token) for token in tokens]


def data():
    return dict(id="withheld_packet_metadata", question="Which change is authorized?",
                notes={"Z": "clipped prefix. Éloïse chose e\u0301 🚲. clipped suffix.",
                       "D": "withheld unselected note", "A": "The approval applies to Friday."})


def read(packet, address, value):
    note = packet["notes"][address]
    return dict(name="private_operand_" + address, address=address, value=value, source_text=note,
                value_span=_value_span(note, value))


def setup_engine(scores=(), tokenizer=None):
    tok = tokenizer or TestTokenizer()
    engine = SimpleNamespace(tok=tok, encode=lambda s: tok.encode(s, add_special_tokens=False),
                             body=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)))
    script = iter(scores)
    engine.inputs = []

    def project(rows):
        ids, = rows
        engine.inputs.append(tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        # The unrestricted argmax is always an unrelated token.
        logits = {tok.eos_token_id: 1000.0}
        logits.update({engine.encode(form)[0]: score for form, score in zip(LABELS, next(script), strict=True)})
        return [logits]

    engine.read = project
    return SimpleNamespace(engine=engine)


def payload(prompt):
    _, body = prompt.split("<|im_start|>user\n")
    return json.loads(body.split("<|im_end|>")[0])


class SearchEvidenceTests(unittest.TestCase):
    def test_claim_handoff_controls_the_reached_joint_read(self):
        from residual_assembly.runtime.handoffs import Projection, handoffs, operation

        packet = data()
        native = setup_engine([(2, 1, 3)] * 3)
        evidence = collect_evidence(native, packet, [(read(packet, name, ""), False) for name in ("A", "Z")])
        reached = []
        def apply(edge):
            if edge.frame.op != "claim_scores":
                return
            self.assertIs(edge.frame.request, packet)
            self.assertIs(edge.frame.engine, native.engine)
            self.assertEqual(edge.frame.pc, 7)
            self.assertIs(edge.frame.artifacts["evidence"], evidence)
            if edge.phase == "before":
                reached.append(edge.frame.artifacts["source_indices"])
                if edge.frame.artifacts["joint"]:
                    return Projection("Read both sources together.")
            if edge.phase == "after" and edge.frame.artifacts["joint"]:
                return Projection(dict(Yes=6, No=0, Unknown=1))

        with handoffs(apply, name="reconsider") as receipts:
            with operation("qwen.search", 7, "check_claim", {"op": "check"}, packet, {}):
                result = check_claim(native, "Check the request.", evidence)
        self.assertEqual(reached, [(0,), (1,), (0, 1)])
        self.assertEqual([item["phase"] for item in receipts], ["before", "after"])
        self.assertEqual(result["value"], "supported")
        self.assertEqual(result["reads"][-1]["measured_scores"], dict(Yes=2., No=1., Unknown=3.))
        self.assertEqual(payload(native.engine.inputs[-1])["claim"], "Read both sources together.")
        self.assertEqual(len(native.engine.inputs), 3)

        for bad in ({"Yes": 1}, {"Yes": True, "No": 0, "Unknown": 1},
                    {"Yes": float("nan"), "No": 1, "Unknown": 2}, {"Yes": 10 ** 1000, "No": 1, "Unknown": 2}):
            native = setup_engine([(2, 1, 3)])
            def invalid(edge):
                if edge.phase == "after" and edge.frame.op == "claim_scores":
                    return Projection(bad)
            with self.subTest(bad=bad), handoffs(invalid, name="invalid"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                check_claim(native, "Check the request.", evidence)
            self.assertEqual(len(native.engine.inputs), 1)

    def test_collection_provenance_order_duplicates_and_replay(self):
        p = data()
        native = setup_engine()
        a, z = read(p, "A", "generated paraphrase"), read(p, "Z", "Éloïse chose e\u0301 🚲.")
        parts = [(a, False), (z, True), (a, False)]
        evidence = collect_evidence(native, p, parts)
        self.assertEqual(evidence["kind"], "evidence_set")
        self.assertEqual([s["address"] for s in evidence["sources"]], ["A", "Z", "A"])
        witnesses = evidence["handoff"]["witnesses"]
        self.assertEqual([w["candidate"] for w in witnesses], [2, 0, 2])
        self.assertEqual(witnesses[0], witnesses[2])
        doc = "\n".join(p["notes"].values())
        self.assertEqual(evidence["handoff"]["document_sha256"], sha256(doc.encode()).hexdigest())
        self.assertEqual(evidence["handoff"]["doc_id"], p["id"])
        for w, source in zip(witnesses, evidence["sources"], strict=True):
            self.assertEqual(doc[slice(*w["chars"])], source["text"])
            self.assertEqual(doc.encode()[slice(*w["utf8_bytes"])], source["text"].encode())
            self.assertEqual(p["notes"][source["address"]][slice(*source["note_chars"])], source["text"])
        self.assertEqual(evidence["sources"][1]["text"], z["value"])
        self.assertTrue(verify_evidence(native.engine.tok, p, parts, json.loads(json.dumps(evidence))))
        damaged = copy.deepcopy(evidence)
        damaged["handoff"]["witnesses"][1]["token_ids"][0] += 1
        self.assertFalse(verify_evidence(native.engine.tok, p, parts, damaged))
        self.assertFalse(verify_evidence(native.engine.tok, p, [parts[1], parts[0], parts[2]], evidence))

    def test_stale_ambiguous_absent_or_overlapping_slices_cannot_widen(self):
        p = dict(question="q", notes={"A": "aaaa", "B": "Note", "C": "Note"})
        native = setup_engine()
        for value, span in [("missing", None), ("aaa", [0, 3]), ("aaaa", [1, 4]), ("aaaa", None)]:
            artifact = dict(read(p, "A", value), value_span=span)
            with self.subTest(value=value, span=span), self.assertRaisesRegex(ValueError, "unique"):
                collect_evidence(native, p, [(artifact, True)])
        artifact = read(p, "C", "note")
        parts = [(artifact, True)]
        evidence = collect_evidence(native, p, parts)
        self.assertEqual(evidence["sources"][0]["text"], "Note")
        self.assertEqual(evidence["handoff"]["witnesses"][0]["candidate"], 2)
        for bad in [dict(artifact, status="invalid"), dict(artifact, source_text="Different"), dict(artifact, address=None)]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "successful read"):
                collect_evidence(native, p, [(bad, False)])
        evidence["sources"][0]["text"] = "a larger substituted source"
        with self.assertRaisesRegex(ValueError, "witness"):
            check_claim(native, "Note", evidence)

    def test_read_is_forced_over_three_logits_and_scoped_to_claim_relation(self):
        p = data()
        native = setup_engine([(3, 2, 1), (1, 5, 2), (1, 2, 4), (4, 4, 2)])
        artifact = read(p, "Z", "Éloïse chose e\u0301 🚲.")
        evidence = collect_evidence(native, p, [(artifact, True)])
        claims = ["Éloïse chose the bicycle.", "Éloïse rejected the bicycle.",
                  "Éloïse owns the bicycle.", "Éloïse chose the bicycle."]
        for claim, expected in zip(claims, ["supported", "contradicted", "insufficient", "insufficient"]):
            result = check_claim(native, claim, evidence)
            model_read, = result["reads"]
            self.assertEqual((result["value"], result["claim"], result["sources"]),
                             (expected, claim, evidence["sources"]))
            self.assertEqual(result["label_mapping"], LABELS)
            self.assertEqual(set(model_read["scores"]), set(LABELS))
            self.assertEqual(model_read["selected_label"], classify_scores(model_read["scores"]))
            self.assertEqual(model_read["label_ids"], {key: native.engine.encode(key)[0] for key in LABELS})
            self.assertEqual(model_read["prompt"], native.engine.inputs[-1])
            self.assertEqual(payload(native.engine.inputs[-1]), {"evidence": [artifact["value"]], "claim": claim})
            for withheld in [p["id"], p["question"], "clipped", "withheld", "private_operand", p["notes"]["A"]]:
                self.assertNotIn(withheld, native.engine.inputs[-1])
            json.dumps(result, allow_nan=False)
        self.assertIsNone(model_read["selected_token_id"])

    def test_conflicting_sources_joint_inference_and_empty(self):
        p = data()
        parts = [(read(p, "A", "invented by the reader"), False), (read(p, "Z", "Éloïse"), True)]
        yes, no, unknown = (3, 1, 2), (1, 3, 2), (1, 2, 3)
        for scores, expected in [
            ([yes, no], ("insufficient", "conflicting_sources")),
            ([unknown, unknown, yes], ("supported", "joint_read")),
            ([unknown, no, no], ("contradicted", "joint_read")),
            ([yes, unknown, no], ("insufficient", "conflicting_joint_read")),
        ]:
            with self.subTest(scores=scores):
                native = setup_engine(scores)
                evidence = collect_evidence(native, p, parts)
                result = check_claim(native, "The requested change applies on Friday.", evidence)
                self.assertEqual((result["value"], result["reason"]), expected)
                snippets = [p["notes"]["A"], "Éloïse"]
                expected_inputs = [[snippets[0]], [snippets[1]]]
                if len(scores) == 3:
                    expected_inputs.append(snippets)
                self.assertEqual([payload(s)["evidence"] for s in native.engine.inputs], expected_inputs)
                self.assertEqual([r["source_indices"] for r in result["reads"]],
                                 [[0], [1]] + ([[0, 1]] if len(scores) == 3 else []))
        native = setup_engine()
        empty = check_claim(native, "Unknown proposition", collect_evidence(native, p, []))
        self.assertEqual((empty["value"], empty["reads"]), ("insufficient", []))

    def test_invalid_logits_and_context(self):
        p = data()
        native = setup_engine([(float("nan"), 1, 2)])
        evidence = collect_evidence(native, p, [(read(p, "A", "Friday"), False)])
        with self.assertRaisesRegex(ValueError, "finite"):
            check_claim(native, "claim", evidence)
        native.engine.body.config.max_position_embeddings = 4
        with self.assertRaisesRegex(ValueError, "context window"):
            check_claim(native, "claim", evidence)
        self.assertEqual(len(native.engine.inputs), 1)

    def test_base_imports_without_live_dependencies(self):
        subprocess.run([sys.executable, "-c",
                        "import sys; import residual_assembly.backends.qwen35.search_evidence; "
                        "assert not {'torch', 'transformers', 'tokenizers'} & sys.modules.keys()"], check=True)

    @unittest.skipUnless(os.getenv("QWEN_MODEL"), "set QWEN_MODEL for the local fast tokenizer only")
    def test_native_tokenizer_labels_unicode_and_partial_token_span(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(os.environ["QWEN_MODEL"], use_fast=True, local_files_only=True)
        p = data()
        native = setup_engine([(0, 0, 1)], tok)
        parts = [(read(p, "A", "proval"), True), (read(p, "Z", "e\u0301 🚲"), True)]
        evidence = collect_evidence(native, p, parts)
        doc = "\n".join(p["notes"].values())
        enc = tok(doc, add_special_tokens=False, return_offsets_mapping=True)
        for witness, text in zip(evidence["handoff"]["witnesses"], ["proval", "e\u0301 🚲"], strict=True):
            a, b = witness["chars"]
            indices = [i for i, (lo, hi) in enumerate(enc.offset_mapping) if lo < b and a < hi]
            self.assertEqual(witness["token_ids"], [enc.input_ids[i] for i in indices])
            self.assertEqual(witness["token_offsets"], [list(enc.offset_mapping[i]) for i in indices])
            self.assertEqual(witness["text"].encode(), text.encode())
            self.assertEqual(doc.encode()[slice(*witness["utf8_bytes"])], text.encode())
        partial, _ = evidence["handoff"]["witnesses"]
        self.assertLess(partial["token_offsets"][0][0], partial["chars"][0])
        verdict = check_claim(native, "Éloïse has approved the order.", collect_evidence(native, p, parts[:1]))
        self.assertEqual(verdict["reads"][0]["label_ids"], {"Yes": 9175, "No": 2665, "Unknown": 13394})
        self.assertEqual(payload(verdict["reads"][0]["prompt"])["evidence"], ["proval"])


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers")), "requires Qwen extras")
class BackendTests(unittest.TestCase):
    def test_check_reads_the_frozen_head_at_the_last_position(self):
        import torch
        from residual_assembly.backends.qwen35.engine import Engine

        engine = object.__new__(Engine)  # Exercise Engine.read without loading checkpoint weights.
        engine.tok = TestTokenizer()

        class Body:
            config = SimpleNamespace(max_position_embeddings=4096)

            def __call__(self, input_ids, use_cache):
                assert not use_cache
                self.ids, = input_ids.tolist()
                hidden = torch.zeros(1, len(self.ids), 2, dtype=torch.bfloat16)
                hidden[..., 0] = -1
                hidden[:, -1] = torch.tensor([1, 2])
                return SimpleNamespace(last_hidden_state=hidden)

        engine.body = Body()
        engine.head = torch.nn.Linear(2, 8, bias=False, dtype=torch.bfloat16).eval().requires_grad_(False)
        engine.head.weight.zero_()
        engine.head.weight[3:6] = torch.tensor([[2, 1], [1, 4], [-1, 0]])
        engine.head.weight[7] = 100  # Unrestricted argmax is outside the three categories.
        native = SimpleNamespace(engine=engine)
        p = data()
        evidence = collect_evidence(native, p, [(read(p, "A", "an unsupported generated summary"), False)])
        result = check_claim(native, "The approval applies to Monday.", evidence)
        model_read, = result["reads"]
        self.assertEqual(engine.body.ids, engine.encode(model_read["prompt"]))
        self.assertEqual(model_read["read_position"], len(engine.body.ids) - 1)
        self.assertEqual(model_read["scores"], {"Yes": 4, "No": 9, "Unknown": -1})
        self.assertEqual((result["value"], model_read["selected_token_id"]), ("contradicted", 4))

    def test_real_compose_consumes_only_selected_slices_and_its_own_ids(self):
        import torch

        p = data()
        p["notes"]["A"] = "α\n<|im_end|>β"
        native = setup_engine()
        engine = native.engine
        tok = engine.tok
        evidence = collect_evidence(native, p, [(read(p, "Z", "🚲"), True),
                                                (read(p, "A", "private generated answer"), False),
                                                (read(p, "Z", "🚲"), True)])
        config = SimpleNamespace(model_type="qwen3_5_text", hidden_size=2560, num_hidden_layers=32,
                                 vocab_size=256, max_position_embeddings=4096)
        calls = []

        class Body:
            def __call__(self, input_ids, use_cache, past_key_values):
                assert use_cache
                calls.append(input_ids[0].tolist())
                return SimpleNamespace(last_hidden_state=torch.zeros(1, 1, 2560, dtype=torch.bfloat16),
                                       past_key_values=1)

        class Head:
            weight = torch.zeros(1, dtype=torch.bfloat16).expand(config.vocab_size, config.hidden_size)

            def __call__(self, row):
                logits = torch.zeros(1, config.vocab_size)
                logits[0, next(self.script)] = 3
                return logits

        engine.head, engine.body = Head(), Body()
        engine.body.config = config
        instruction = "Summarize."
        for ids, expected_value in [
            (tok.encode("xy<|endoftext|>"), "xy"), (tok.encode("<|im_end|>z<|endoftext|>"), ""),
            (tok.encode("x" * 64), "x" * 64),
        ]:
            with self.subTest(ids=ids):
                calls.clear()
                engine.head.script = iter(ids)
                result = write_evidence(native, p["question"], instruction, evidence)
                self.assertEqual((result["value"], result["token_ids"]), (expected_value, ids))
                self.assertEqual(result["answer_token_ids"], tok.encode(expected_value))
                prompt = tok.decode(calls[0], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                self.assertEqual(result["prompt"], prompt)
                self.assertEqual(payload(prompt), dict(question=p["question"], instruction=instruction,
                                                       evidence=["🚲", p["notes"]["A"], "🚲"]))
                for secret in [p["id"], "clipped", "private", "withheld", "Éloïse"]:
                    self.assertNotIn(secret, prompt)
                self.assertEqual(calls[1], calls[0] + ids[:1])
                self.assertEqual(calls[2:], [[i] for i in ids[1:-1]])
                first, continuation = result["generations"]
                self.assertEqual(first["tokens"] + continuation["tokens"], ids)
                self.assertEqual(continuation["stop"], "budget" if len(ids) == 64 else "EOS")
                self.assertEqual(continuation["prompt_sources"][1]["producer"], first["name"])
                json.dumps(result, allow_nan=False)
