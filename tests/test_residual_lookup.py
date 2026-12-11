"""Exercise the qualified program through its compiler, CLI and free-output cursor."""
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35 import lookup_request as grammar
from residual_assembly.backends.qwen35 import residual_lookup
from residual_assembly.compiler import build_plan, compile_program, load_plan, residual_lookup_plan
from residual_assembly.runtime import qexec

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/lookup/residual-predecessor-v3.ra"
EXTRAS = all(importlib.util.find_spec(p) for p in ("torch", "safetensors"))


class ResidualLookupTests(unittest.TestCase):
    def test_frozen_plan_roundtrip(self):
        config = compile_program(EXAMPLE)
        plan = build_plan(config)
        self.assertEqual((config["block"], config["gain"], config["limit"]), (0, .5, 16))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "program.tqc"
            path.write_text(json.dumps(plan))
            self.assertEqual(build_plan(load_plan(path)), plan)
            for bad in (dict(operands=None), dict(stop="forced LF"), dict(assets_sha256={}),
                        dict(operands=dict(config, gain=1)), dict(operands=dict(config, block=False))):
                path.write_text(json.dumps(dict(plan, **bad)))
                with self.assertRaises(ValueError):
                    load_plan(path)
        for old, new in (("canonical worked", "original"), ("ordered identity", "regex"),
                         ("block 0", "block 1"), ("gain 0.5", "gain 1"), ("release", "return lf"),
                         ("    emit greedy", "emit greedy"), ("limit 16", "limit 1")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                residual_lookup_plan.parse(EXAMPLE.read_text().replace(old, new))

    def test_request_and_piece_coordinates(self):
        for template in (grammar.WORKED, grammar.DIRECT, grammar.PARAPHRASED):
            # The learned selection deliberately points to "ab" instead of the true predecessor "be".
            prompt = template.format(data="ab box be 3 box", anchor="box", ordinal="second")
            req = grammar.parse(prompt)
            self.assertEqual((req.data, req.anchor, req.ordinal), ("ab box be 3 box", "box", "second"))
            canonical = grammar.parse(req.canonical)
            offsets = [(i, i + 1) for i in range(len(req.canonical))]
            original = [(i, i + 1) for i in range(len(prompt))]
            tags = [0] * len(offsets)
            tags[canonical.start:canonical.start+3] = [1, 2, 0]
            choice = dict(source=canonical.start, tags=tags)
            self.assertEqual(grammar.source_positions(choice, offsets, req, original),
                             [req.start, req.start + 1])
            self.assertEqual(grammar.source_positions(dict(choice, source=-1), offsets, req, original), [])
            with self.assertRaises(ValueError):
                grammar.source_positions(dict(choice, source=canonical.start+1), offsets, req, original)
            with self.assertRaises(ValueError):
                grammar.source_positions(choice, offsets, req, original[:req.start])
            with self.assertRaises(ValueError):
                grammar.parse(prompt.rstrip("\n"))

    def test_cli_passes_original_bytes_and_rejects_external_operands(self):
        with TemporaryDirectory() as tmp:
            plan = Path(tmp) / "program.tqc"
            plan.write_text(json.dumps(build_plan(compile_program(EXAMPLE))))
            prompt = Path(tmp) / "prompt"
            original = grammar.DIRECT.format(data="cat 3 box ship 8 box", ordinal="first", anchor="box")
            prompt.write_bytes(original.encode())
            argv = ["ra-run", str(plan), "--model", tmp, "--prompt-file", str(prompt)]
            with patch.object(sys, "argv", argv), patch.object(residual_lookup, "execute", return_value={}) as run:
                with redirect_stdout(io.StringIO()):
                    qexec.main()
                run.assert_called_once_with(load_plan(plan), Path(tmp), original)
            for args in (argv[:-2], [*argv, "--anchor", "box"], [*argv, "--ordinal", "1"],
                         [*argv, "--words", "cat"], [*argv, "--cache-trace", tmp], [*argv, "--cap", "2"]):
                with self.subTest(args=args), patch.object(sys, "argv", args):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        qexec.main()

    @unittest.skipUnless(EXTRAS and importlib.util.find_spec("transformers"), "requires Qwen extras")
    def test_model_load_preserves_caller_thread_pools(self):
        from residual_assembly.backends.qwen35 import engine

        prompt = grammar.WORKED.format(data="cat box dog box", anchor="box", ordinal="second")
        with patch.object(engine.torch, "set_num_threads", side_effect=AssertionError("changed intraop")), \
             patch.object(engine.torch, "set_num_interop_threads", side_effect=AssertionError("changed interop")), \
             patch.object(engine.AutoTokenizer, "from_pretrained", side_effect=OSError("loading tokenizer")):
            with self.assertRaisesRegex(OSError, "loading tokenizer"):
                residual_lookup.execute(compile_program(EXAMPLE), Path("checkpoint"), prompt)

    @unittest.skipUnless(EXTRAS, "requires Qwen extras")
    def test_order_and_relative_readout(self):
        import torch
        from residual_assembly.backends.qwen35.operators.lookup import LookupReadouts, ordered_choice

        bank = LookupReadouts().bank
        tags = torch.tensor([1, 1, 1, 2, 0, 1, 2, 1, 1])
        # Two matching starts get their mass from the continuation or start respectively.
        identity = torch.tensor([100., -3., 2., 10., -5., -6., -6., 10., 110.])
        scope = torch.tensor([False, True, True, True, True, True, True, True, False])
        for ordinal, pair in (("first", (2, 1)), ("second", (7, 5))):
            select = ordered_choice(tags, identity, scope, ordinal, bank["previous"])
            self.assertEqual((select["anchor"], select["source"]), pair)

    @unittest.skipUnless(EXTRAS, "requires Qwen extras")
    def test_normalized_read_feedback_release_and_stops(self):
        import torch
        from torch import nn

        class Body(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Identity()])
                self.norm = lambda hidden: hidden * 2
                self.inputs = []
                self.cache = object()

            def forward(self, ids, past_key_values=None, use_cache=True):
                self.inputs.append((ids.tolist(), past_key_values, use_cache))
                hidden = self.layers[0](ids[:, :, None].to(torch.bfloat16))
                return SimpleNamespace(last_hidden_state=self.norm(hidden), past_key_values=self.cache)

        tok = Mock(eos_token_id=6)
        pieces = {4: " other", 5: " ", 6: "", 7: " tail\nmore"}
        tok.decode.side_effect = lambda ids, **kwargs: "".join(pieces[t] for t in ids)
        for schedule, winners, stop, consumed in (
            ([0, 1], [4, 4, 5, 7], "LF", [0, 1]), ([0, 1], [7], "LF", [0]),
            ([0, 1], [6], "EOS", [0]), ([], [5] * 16, "cap", []),
        ):
            with self.subTest(stop=stop, schedule=schedule):
                body = Body()
                head = Mock(side_effect=[torch.eye(8)[[t]] for t in winners])
                out = residual_lookup.generate(SimpleNamespace(body=body, head=head, tok=tok),
                                               dict(ids=[1, 2, 3], positions=schedule),
                                               compile_program(EXAMPLE))
                self.assertEqual((out["tokens"], out["stop"], out["consumed_positions"]),
                                 (winners, stop, consumed))
                self.assertEqual([d["addressed_position"] for d in out["decisions"]],
                                 consumed + [None] * (len(winners) - len(consumed)))
                self.assertEqual(out["first_line"], out["text"].partition("\n")[0])
                self.assertEqual(body.inputs, [([[1, 2, 3]], None, True)]
                                 + [([[t]], body.cache, True) for t in winners[:-1]])
                native = [6] + [2*t for t in winners[:-1]]
                expected = [(x + 2*(schedule[i]+1)) / 2 if i < len(schedule) else x
                            for i, x in enumerate(native)]
                self.assertEqual([call.args[0].item() for call in head.call_args_list], expected)
                self.assertFalse(body.layers[0]._forward_hooks)
