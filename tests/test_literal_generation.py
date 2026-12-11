"""Guard the compiled word order, source coordinate basis and free readout."""

import hashlib
import importlib.util
import json
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35 import literal_runtime
from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.generation_plan import parse

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/literal"


class CharacterTokenizer:
    """One token per ASCII character so every two-letter word spans two positions."""

    def encode(self, text, **kwargs):
        return list(text.encode("ascii"))

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=self.encode(text),
                               offset_mapping=[(i, i + 1) for i in range(len(text))])


class LiteralGenerationTests(unittest.TestCase):
    def test_compiled_programs_and_bank_manifest(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "literal.tqc"
            for name in ("pair-swap", "deinterleave", "mixed-reversal"):
                config = compile_program(EXAMPLES / f"{name}.ra")
                self.assertEqual(config, {"literal_order": name.replace("-", "_")})
                plan = build_plan(config)
                path.write_text(json.dumps(plan))
                self.assertEqual(load_plan(path), config)
                self.assertEqual(plan["read"]["blocks"], [27, 31])
                plan["read"]["bank"]["sha256"] = "0" * 64
                path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    load_plan(path)

    def test_invalid_programs(self):
        source = (EXAMPLES / "pair-swap.ra").read_text()
        for old, new in (("pair_swap", "task"), ("aligned(input)", "input.prompt"),
                         ("using fitted", "using block[27].head[1]"), ("source.next", "other.next"),
                         ("using value", "using source"), ("release", "return_lf")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                parse(source.replace(old, new))

    def test_orders_preserve_word_pieces_and_occurrences(self):
        # Prompt digests come from the frozen runner on these exact data bytes.
        for order, data, indices, prompt_sha in (
            ("pair_swap", "ab c ab d", [1, 0, 3, 2],
             "723f1952fdfb0c7b3aa430844deea6d4964de4b09aafc156f5aa8a2b19f81f29"),
            ("deinterleave", "ab c ab d e", [0, 2, 4, 1, 3],
             "180f025bc6ef27ecf9110bb2513f5ec4c994a709336f9f8aab034212ec50a39b"),
            ("mixed_reversal", "9 ab 00 c ab 42", [2, 1, 0],
             "af305a2bc4cedf73198520bf7552a19f496b1968cb18a941e89b74daf113503f"),
        ):
            with self.subTest(order=order):
                bound = literal_runtime.bind(CharacterTokenizer(), order, data)
                self.assertEqual(hashlib.sha256(bound["prompt"].encode()).hexdigest(), prompt_sha)
                start = bound["data_start"]
                self.assertEqual(bound["prompt"][start:], data + "\nOutput:")
                self.assertTrue(bound["prompt"][:start].endswith("\n\nInput: "))
                words = bound["words"]
                self.assertEqual([data[a:b] for a, b in (w["chars"] for w in words)],
                                 [s for s in data.split() if s.isalpha()])
                expected = []
                for i in indices:
                    a, b = words[i]["chars"]
                    expected.extend(range(start + a, start + b))
                self.assertEqual(bound["source_schedule"], expected)
                self.assertGreater(min(expected), bound["stem_length"])

    def test_raw_input_grammar(self):
        for order, data in (
            ("pair_swap", "a b c"), ("deinterleave", "a 2"), ("mixed_reversal", "2 3"),
            *(("mixed_reversal", s) for s in ("a\n", "A", "a\tb", "", "a  b", " a", "a ", "a -3", "é")),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                literal_runtime.bind(CharacterTokenizer(), order, data)

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers")), "requires Qwen extras")
    def test_independent_model_forwards_and_cleanup(self):
        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
        from residual_assembly.backends.qwen35.literal_attention import addressed
        from residual_assembly.backends.qwen35.operators.writes import GatedWriter

        config = Qwen3_5TextConfig(attn_implementation="eager", vocab_size=16, hidden_size=16,
                                   intermediate_size=32, head_dim=8, num_hidden_layers=32,
                                   layer_types=["full_attention"] * 32)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(17)
            a = SimpleNamespace(body=Qwen3_5TextModel(config).to(torch.bfloat16).eval())
            b = deepcopy(a)
            writer = GatedWriter(torch.ones(2, 2, 16))
            ids = torch.tensor([[1, 2, 3]])
            native_attention = qm.eager_attention_forward

            def forward(engine, **kwargs):
                return engine.body(input_ids=ids, use_cache=False, **kwargs).last_hidden_state

            native = forward(b)
            with ExitStack() as first, ExitStack() as second:
                read_a = first.enter_context(addressed(a, writer, 0))
                self.assertIs(qm.eager_attention_forward, native_attention)
                self.assertTrue(torch.equal(forward(b), native))
                read_b = second.enter_context(addressed(b, writer, 1))
                self.assertFalse(torch.equal(forward(a, **read_a), native))
                first.close()  # First call finishes while the other context is still active.
                self.assertTrue(torch.equal(forward(a), native))
                self.assertFalse(torch.equal(forward(b, **read_b), native))
            self.assertTrue(torch.equal(forward(b), native))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with addressed(a, writer, 0):
                    raise RuntimeError("interrupted")
            self.assertTrue(torch.equal(forward(a), native))
            self.assertIs(qm.eager_attention_forward, native_attention)

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers")), "requires Qwen extras")
    def test_free_readout_release_and_native_boundaries(self):
        import torch

        # Source IDs are 3 and 4. The head can disagree, stop early, or run past exhaustion.
        for winners, stop in (([8, 4, 5, 2], "LF"), ([2], "LF"), ([7], "EOS"),
                              ([6], "EOS"), ([5] * 12, "cap")):
            with self.subTest(stop=stop, winners=winners):
                tokenizer = Mock(eos_token_id=6)
                pieces = {2: " suffix\n\n", 4: " b", 5: " x", 6: "<eos>", 7: "<end>", 8: " other"}
                tokenizer.decode.side_effect = lambda ids, **kw: "".join(pieces[i] for i in ids)
                engine = SimpleNamespace(tok=tokenizer, model=SimpleNamespace(
                    config=SimpleNamespace(eos_token_id=None),
                    generation_config=SimpleNamespace(eos_token_id=[7])),
                    body=Mock(return_value=SimpleNamespace(past_key_values=object(),
                                                           last_hidden_state=torch.zeros(1, 1, 1))),
                    head=Mock(side_effect=[torch.eye(9)[[i]] for i in winners]))
                bound = dict(input_ids=[1, 3, 4], stem_length=1, source_schedule=[1, 2])
                with patch("residual_assembly.backends.qwen35.literal_attention.addressed",
                           return_value=nullcontext({})) as read:
                    out = literal_runtime.generate(engine, object(), bound)
                self.assertEqual(out["tokens"], winners)
                self.assertEqual(out["stop"], stop)
                self.assertEqual(out["body_forwards"], len(winners) + 1)
                expected_reads = [1, 2][:len(winners)]
                self.assertEqual([call.args[-1] for call in read.call_args_list], expected_reads)
                self.assertEqual([s["source_token_position"] for s in out["steps"]],
                                 expected_reads + [None] * (len(winners) - len(expected_reads)))
                self.assertEqual(out["steps"][0]["source_token"], 3)
                self.assertEqual(out["steps"][0]["emitted"], winners[0])
                inputs = [c.kwargs["input_ids"].tolist() for c in engine.body.call_args_list]
                self.assertEqual(inputs, [[[1]], [[3, 4]], *([[i]] for i in winners[:-1])])
                if stop == "LF":
                    self.assertEqual(out["line"], " suffix" if len(winners) == 1 else " other b x suffix")
                if stop == "EOS":
                    self.assertEqual(out["line"], "")
