"""Model-free conformance for staged search, including its native decode and scorer boundaries."""

import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35 import search
from residual_assembly.backends.qwen35.search_prompts import InvalidField, label_token, parse_field


def read(name, mode="direct", using=(), **kwargs):
    return dict(op="read", name=name, question="Where?", using=list(using), mode=mode, **kwargs)


def emission(first, rest):
    return dict(first_raw=first, raw_text=first + rest)


def request(notes):
    return dict(question="The request.", notes=notes)


class SearchTests(unittest.TestCase):
    def test_generated_value_offsets_are_unambiguous(self):
        self.assertEqual(search._value_span("The Élan enters.", "élan"), [4, 8])
        self.assertIsNone(search._value_span("The cue is unique.", "a paraphrase"))
        self.assertIsNone(search._value_span("aaaa", "aaa"))

    def test_packet_shape(self):
        packet = request({"B": "Second", "A": "First"})
        search.validate_packet(dict(packet, id="case"))
        self.assertEqual(list(packet["notes"]), ["B", "A"])
        for invalid in [[], {}, dict(packet, id=1), dict(packet, gold="A"), dict(packet, program=[]),
                        dict(packet, notes=["X"]), dict(packet, question=" "), request({"A": False}),
                        request({"Z": ""}), *(request({k: "Text"}) for k in ["AB", "É", "a", 1])]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                search.validate_packet(invalid)

    def test_field_parser_requires_terminated_first_field_and_actual_address(self):
        notes = {"X": "original"}
        self.assertEqual(parse_field(" X: paraphrase  \r\nsecond line", " X", notes), ("paraphrase", "X"))
        self.assertEqual(parse_field(" value<|im_end|>tail", " v"), ("value", None))
        for raw, first, reason in [
            (" X: unfinished", " X", "unterminated_at_budget"),
            (" X: a\n", " A", "invalid_generated_note_label"),
            (" Y: a\n", " X", "invalid_generated_note_label"),
            (" X\n", " X", "missing_field_delimiter"),
            (" X: <|unknown|>\n", " X", "empty_or_control_field"),
            (" X: \n", " X", "empty_or_control_field"),
        ]:
            with self.subTest(raw=raw), self.assertRaisesRegex(InvalidField, reason):
                parse_field(raw, first, notes)

    def test_ambiguous_label_boundaries(self):
        engine = Mock()
        engine.tok.decode.return_value = " A"
        for standalone, packed in [([3, 4], [1, 3, 4]), ([4], [2, 4]), ([4], [1, 5])]:
            engine.encode.side_effect = [standalone, packed]
            with self.assertRaisesRegex(ValueError, "exact token"):
                label_token(engine, "Note", [1], " A")
        engine.encode.side_effect = [[4]]
        engine.tok.decode.return_value = "A"
        with self.assertRaisesRegex(ValueError, "exact token"):
            label_token(engine, "Note", [1], " A")

    def test_history_scope_and_unmodified_unread_prompt(self):
        packet = request({"Z": "note one", "C": "note two", "B": "note three", "A": "note four"})
        steps = [read("first"), read("second"), read("again"), read("last", "unread", using=["first"]),
                 dict(op="return", name="last")]
        native = Mock()
        native.read.side_effect = [emission(" Z", ": one\n"), emission(" A", ": two\n"),
                                   emission(" Z", ": repeat\n"), emission(" C", ": invented\n")]
        result = search._execute(steps, packet, native)
        event = result["trace"][-2]
        self.assertEqual((event["prior_read_addresses"], event["eligible"]), (["Z", "A", "Z"], ["C", "B"]))
        self.assertEqual((result["status"], result["address"], result["value"]), ("returned", "C", "invented"))
        self.assertEqual(result["artifacts"]["last"]["source_text"], "note two")
        self.assertEqual(event["prompt"],
            "<|im_start|>system\nAnswer the relation question using the notes and the facts in hand. "
            "Reply on one line: Note <letter>: <short answer>. Copy the short answer from the supporting note."
            "<|im_end|>\n<|im_start|>user\nOriginal request: The request.\n\nFacts in hand:\nfirst: one"
            "\nSource text: note one\n\nNotes:\nZ. note one\nC. note two\nB. note three\nA. note four"
            "\n\nRelation question: Where?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nNote")

    def test_relation_key_and_all_candidate_prompts(self):
        packet = request({"B": "left", "A": "right"})
        steps = [dict(op="ground", name="term", question="Which?"), read("link"),
                 read("copy", "relation", ["link", "term"], key="find {term} and {link} in {term}"),
                 dict(op="return", name="term")]
        native = Mock()
        native.ground.return_value = emission("na", "me{link}.<|endoftext|>")
        native.read.side_effect = [emission(" A", ": reference\n"), emission(" A", ": another value\n")]
        result = search._execute(steps, packet, native)
        self.assertEqual((result["value"], result["address"]), ("name{link}.", None))
        self.assertEqual(result["trace"][0]["prompt"],
            "<|im_start|>system\nAnswer the relation question by copying a short phrase from the original request. "
            "Return only that phrase.<|im_end|>\n<|im_start|>user\nOriginal request: The request."
            "\n\nRelation question: Which?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        event = result["trace"][-2]
        self.assertEqual((event["prior_read_addresses"], event["eligible"]), (["A"], ["B", "A"]))
        self.assertEqual(event["relation_key"], "find name{link}. and reference in name{link}.")
        prefix, suffixes = native.read.call_args.args[-1]
        self.assertEqual(prefix,
            "<|im_start|>system\nRetrieve evidence for the request, one record at a time. An evidence record "
            "can establish a link needed to interpret a later record, or supply part of the requested answer. "
            "Match the referent and conditions. Use only the supplied evidence and candidate. Reply Yes or No."
            "<|im_end|>\n<|im_start|>user\nRequest: The request.\n\nEvidence already in hand:\n"
            "- link: reference\nSource text: right\n- term: name{link}.\n\nRetrieval target: "
            "find name{link}. and reference in name{link}.\n\n")
        self.assertEqual(suffixes, ["Candidate: " + text +
            "\nDoes this candidate supply the retrieval target for the request, given the held evidence?"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" for text in ["left", "right"]])

    def test_empty_and_invalid_stop_with_partial_trace(self):
        for mode in ("direct", "relation", "unread"):
            native = Mock()
            args = {"key": "literal"} if mode == "relation" else {}
            steps = [read("x", mode, **args), dict(op="return", name="x")]
            result = search._execute(steps, request({}), native)
            self.assertEqual((result["status"], result["trace"][0]["eligible"]), ("empty", []))
            native.read.assert_not_called()
        native = Mock()
        native.read.return_value = emission(" Z", ": answer\n")
        steps = [read("a"), read("b", "unread"), dict(op="return", name="b")]
        result = search._execute(steps, request({"Z": "z"}), native)
        self.assertEqual((result["status"], list(result["artifacts"]), native.read.call_count), ("empty", ["a"], 1))
        native.read.return_value = emission("!", " Z: answer\n")
        result = search._execute(steps, request({"Z": "z"}), native)
        self.assertEqual((result["status"], result["failed_stage"], result["trace"][0]["raw_text"]),
                         ("invalid", "a", "! Z: answer\n"))
        self.assertFalse(result["artifacts"])


class FixtureTokenizer:
    """Single test tokens for the labels, a generated phrase and EOS, plus literal characters."""
    pieces = ("<|endoftext|>", " Z", " A", " B", ": freely written", "Yes", "No")
    eos_token_id = 0

    def encode(self, text):
        ids = []
        while text:
            for i, piece in enumerate(self.pieces):
                if text.startswith(piece):
                    ids.append(i)
                    text = text[len(piece):]
                    break
            else:
                ids.append(32 + ord(text[0]))
                text = text[1:]
        return ids

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Raw token stream must be preserved")
        return "".join(self.pieces[i] if i < len(self.pieces) else chr(i - 32) for i in ids)


QWEN = all(importlib.util.find_spec(p) for p in ("torch", "transformers"))


@unittest.skipUnless(QWEN, "requires Qwen extras, no checkpoint")
class NativeTests(unittest.TestCase):
    def engine(self, projections):
        import torch

        class Cache:
            batch = 1

            def reorder_cache(self, indices):
                assert indices.tolist() == [0] * len(indices)
                self.batch = len(indices)

        class Body:
            config = SimpleNamespace(model_type="qwen3_5_text", hidden_size=2560, num_hidden_layers=32,
                                     vocab_size=256, max_position_embeddings=4096, _attn_implementation="eager")

            def __init__(self):
                self.calls = []

            def set_attn_implementation(self, method):
                self.config._attn_implementation = method

            def __call__(self, input_ids, use_cache, past_key_values=None):
                assert use_cache
                cache = past_key_values or Cache()
                assert cache.batch == len(input_ids)
                self.calls.append((self.config._attn_implementation, input_ids.tolist(), cache))
                # Two nonzero coordinates distinguish float32 projection and the nonpadding row.
                hidden = torch.zeros(*input_ids.shape, 2560, dtype=torch.bfloat16)
                hidden[:, :, 0] = 1
                hidden[:, :, 1] = input_ids
                return SimpleNamespace(last_hidden_state=hidden, past_key_values=cache)

        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.zeros(256, 2560, dtype=torch.bfloat16)
                self.weight[5, 0] = 1 / 128
                self.weight[5, 1] = 1
                self.weight[6, 1] = 2
                self.script = iter(projections)

            def forward(self, row):
                logits = torch.full((1, 256), -100, dtype=torch.bfloat16)
                for i, score in next(self.script).items():
                    logits[0, i] = score
                return logits

        tok = FixtureTokenizer()
        return SimpleNamespace(body=Body(), model=object(), head=Head(), tok=tok, encode=tok.encode)

    def test_unread_changes_only_the_first_projection(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = self.engine([{2: 11, 3: 4, 1: 4}, {4: 23}, {0: 3}])
        native = NativeSearch(engine)
        prompt = "The prompt ends with Note"
        ids = engine.encode(prompt)
        out = native.read(prompt, {"A": "a", "B": "b", "Z": "z"}, "unread", ["B", "Z"], None)
        self.assertEqual(out["selection"]["unrestricted"]["raw_token"], " A")
        self.assertEqual(out["selection"]["lead_over_runner_up"], 0)
        self.assertEqual(out["raw_text"], " B: freely written<|endoftext|>")
        self.assertEqual([call[1] for call in engine.body.calls], [[ids], [ids + [3]], [[4]]])
        self.assertEqual(out["generations"][1]["prompt_sources"][-1]["producer"], "locate_note")
        json.dumps(out, allow_nan=False)

    def test_direct_preserves_unrestricted_nonlabel_and_18_token_budget(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = self.engine([{77: 10, 1: 8}] + [{4: 3}] * 18)
        out = NativeSearch(engine).read("Note", {"Z": "z"}, "direct", ["Z"], None)
        self.assertEqual(out["token_ids"], [77] + [4] * 18)
        self.assertIsNone(out["selection"]["address"])
        self.assertEqual(out["generations"][-1]["stop"], "budget")
        self.assertEqual(engine.body.calls[1][1], [engine.encode("Note") + [77]])

    def test_relation_can_revisit_an_address_omitted_from_using(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        # An unspaced Z is a valid unrestricted direct read. The later read supplies a spaced Z.
        bare_z = 32 + ord("Z")
        engine = self.engine([{bare_z: 8}, {4: 2}, {0: 2}, {4: 2}, {0: 2}])
        steps = [read("first"), read("again", "relation", key="literal"), dict(op="return", name="again")]
        result = search._execute(steps, request({"Z": "same text", "A": "same text"}), NativeSearch(engine))
        first, second, _ = result["trace"]
        self.assertEqual((first["address"], first["first_raw"]), ("Z", "Z"))
        self.assertEqual((second["prior_read_addresses"], second["eligible"]), (["Z"], ["Z", "A"]))
        self.assertEqual((result["status"], result["address"], second["first_raw"]), ("returned", "Z", " Z"))
        self.assertIn("\nEvidence already in hand:\n(none)\n\nRetrieval target: literal\n", second["selection"]["prefix"])
        self.assertEqual(second["selection"]["lead_over_runner_up"], 0)

    def test_ground_token_handoff_and_budget(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = self.engine([{77: 5}] + [{76: 2}] * 12)
        out = NativeSearch(engine).ground("query")
        self.assertEqual(out["token_ids"], [77] + [76] * 12)
        self.assertEqual(engine.body.calls[1][1], [engine.encode("query") + [77]])

    def test_sdpa_branches_projection_rank_and_eager_receiver(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch
        from residual_assembly.backends.qwen35.search_relation import score_relation

        engine = self.engine([{4: 8}, {0: 1}])
        # Last nonpad character controls the No logit. Padding and the best ties are out of order.
        labels = list("ZABCD")
        suffixes = ["12345a", "b", "xyz", "aaaa", "ccc"]
        result = score_relation(engine, labels, "prefix\n", suffixes)
        self.assertEqual((result["address"], result["lead_over_runner_up"]), ("Z", 0))
        self.assertEqual(result["batches"], [[1, 2, 4, 3], [0]])
        self.assertEqual([c["label"] for c in result["candidates"]], labels)
        for i, row in enumerate(result["candidates"]):
            last_id = ord(suffixes[i][-1]) + 32
            self.assertEqual((row["yes"], row["no"], row["margin"]),
                             (last_id + 1 / 128, 2 * last_id, 1 / 128 - last_id))
        first, batch, last = engine.body.calls
        self.assertEqual([x[0] for x in engine.body.calls], ["sdpa"] * 3)
        self.assertEqual(batch[1][0], engine.encode("b") + [0] * 3)
        self.assertEqual((first[2].batch, batch[2].batch, last[2].batch), (1, 4, 1))
        self.assertIsNot(first[2], last[2])
        out = NativeSearch(engine).read("Note", {"Z": "again"}, "relation", ["Z"], ("prefix\n", ["suffix"]))
        self.assertIsNone(out["selection"]["lead_over_runner_up"])
        self.assertEqual(out["raw_text"], " Z: freely written<|endoftext|>")
        self.assertEqual(engine.body.calls[-2][:2], ("eager", [engine.encode("Note") + [1]]))
        self.assertEqual(out["generations"][0]["prompt_sources"][-1]["producer"], "relation_scorer")
        json.dumps(out, allow_nan=False)

    def test_scorer_restores_attention_on_failure(self):
        from residual_assembly.backends.qwen35.search_relation import score_relation

        engine = self.engine([])
        engine.head.weight[5, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            score_relation(engine, ["Z"], "pre", ["post"])
        self.assertEqual(engine.body.config._attn_implementation, "eager")

    def test_invalid_scorer_boundaries_and_context_fail_before_prefill(self):
        from residual_assembly.backends.qwen35.search_relation import score_relation

        engine = self.engine([])
        with self.assertRaisesRegex(ValueError, "prefix/suffix token boundary"):
            score_relation(engine, ["A"], "Y", ["es"])
        engine.body.config.max_position_embeddings = 5
        with self.assertRaisesRegex(ValueError, "context window"):
            score_relation(engine, ["A"], "abc", ["xyz"])
        self.assertFalse(engine.body.calls)

    @unittest.skipUnless(importlib.util.find_spec("residual_assembly.compiler.search_plan"), "requires search compiler")
    def test_live_entry_validates_priors_and_uses_one_engine_per_request(self):
        steps = [read("a"), read("next", "unread"), dict(op="return", name="next")]
        packet = request({"A": "a", "B": "b"})
        script = [{2: 1}, {4: 1}, {0: 1}] * 2
        with patch("residual_assembly.backends.qwen35.engine.Engine",
                   side_effect=lambda _: self.engine(script)) as factory:
            with self.assertRaises(ValueError):
                search.live_search({"search_steps": [read("x", using=["later"]), *steps]}, "fixture", packet)
            with self.assertRaises(ValueError):
                search.live_search({"search_steps": steps}, "fixture", dict(packet, artifacts={}))
            factory.assert_not_called()
            for _ in range(2):
                result = search.live_search({"search_steps": steps}, "fixture", packet)
                self.assertEqual((result["status"], result["address"]), ("returned", "B"))
            self.assertEqual(factory.call_count, 2)
