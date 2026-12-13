from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from residual_assembly.compiler import build_plan, compile_program, load_plan

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/literal"
TORCH = importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")


def run_fixture(boundary, reader, primary_tokens, fitted_tokens, *, miss_return=False):
    import torch
    from residual_assembly.backends.qwen35 import literal_runtime, literal_attention

    calls = []
    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding.from_pretrained(torch.eye(8))
            self.norm = torch.nn.Identity()

        def forward(self, input_ids, past_key_values=None, use_cache=True, mode="release"):
            cache = [] if past_key_values is None else past_key_values
            calls.append((list(cache), input_ids[0].tolist(), mode))
            i = len(cache)-1
            cache.append(input_ids[0].tolist())
            token = 0 if i < 0 else (primary_tokens[i] if mode == "primary" else
                    fitted_tokens[i] if mode == "fitted" else 6 if i >= 3 else 4)
            state = self.norm(torch.eye(8)[token].reshape(1,1,-1))
            return SimpleNamespace(last_hidden_state=state, past_key_values=cache)

    pieces = ["?", "a", "b", "c", "d", "e", "\n", "<end>"]
    tok=SimpleNamespace(eos_token_id=7, decode=lambda ids, **opts: "".join(pieces[i] for i in ids))
    def head(state):
        if miss_return and state.argmax().item() == 6 and len(calls)==4:
            return torch.eye(8)[[3]]
        return state
    engine=SimpleNamespace(body=Body(),head=head,encode=lambda s:[6],tok=tok,
                           model=SimpleNamespace(config=SimpleNamespace(),generation_config=SimpleNamespace()))
    @contextmanager
    def addressed(engine, writer, pos, *, observations):
        is_primary = isinstance(writer, literal_attention.SingleHead)
        observations.extend([[layer,pos] for layer in ([27] if is_primary else [27,31])])
        yield {"mode":"primary" if is_primary else "fitted"}
    bound=dict(input_ids=[1,1,2],source_schedule=[1,2],stem_length=1)
    with patch.object(literal_attention,"addressed",addressed):
        out=literal_runtime._generate(engine,object(),bound,None,boundary=boundary,reader=reader)
    return out, calls, engine


class ReturnTests(unittest.TestCase):
    def test_compiles_explicit_boundary_and_preserves_old_operands(self):
        cfg=compile_program(EXAMPLES/"mixed-reversal-return.ra")
        self.assertEqual(cfg,dict(literal_order="mixed_reversal",literal_boundary="return_lf"))
        self.assertEqual(compile_program(EXAMPLES/"mixed-reversal.ra"),{"literal_order":"mixed_reversal"})
        with TemporaryDirectory() as td:
            dest=Path(td)/"example.tqc"
            plan=build_plan(cfg)
            dest.write_text(json.dumps(plan))
            self.assertEqual(load_plan(dest),cfg)
            plan["boundary"]="truncate output"
            dest.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_plan(dest)
        for bad in ("truncate","return",None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_plan(dict(literal_order="mixed_reversal",literal_boundary=bad))

    @unittest.skipUnless(TORCH,"requires Qwen extras")
    def test_uses_the_model_head_and_later_releases_if_newline_loses(self):
        for miss, expected in ((False,[1,2,6]),(True,[1,2,3,6])):
            out, calls, engine=run_fixture("return_lf","fitted",[],[1,2],miss_return=miss)
            self.assertEqual(out["tokens"],expected)
            self.assertEqual(out["stop"],"LF")
            self.assertEqual([s.get("return_lf_input") for s in out["steps"]].count(6),1)
            self.assertEqual(out["steps"][2]["read_sites"],[])
            self.assertFalse(engine.body.norm._forward_pre_hooks)
            self.assertEqual(out["body_forwards"],len(calls))

    @unittest.skipUnless(TORCH,"requires Qwen extras")
    def test_early_eos_never_writes_boundary(self):
        out,_,_=run_fixture("return_lf","fitted",[],[7])
        self.assertEqual(out["stop"],"EOS")
        self.assertFalse(any("return_lf_input" in s for s in out["steps"]))


    def test_the_compiled_return_checks_both_actual_embedding_and_actual_winner(self):
        from residual_assembly.contracts.literal_trace import assess
        from test_trajectory_contracts import literal

        tok, run = literal()
        tok.encode = lambda text, **kwargs: tok(text)["input_ids"]
        lf, = tok.encode("\n")
        run["literal_boundary"] = "return_lf"
        run["stop"] = "LF"
        run["tokens"][-1] = lf
        last = run["steps"][-1]
        last.update(model_winner=lf, emitted=lf, return_lf_input=lf)
        config = dict(literal_order="pair_swap", literal_boundary="return_lf")

        def check():
            return assess("pair_swap", "sun cow", run, tok, config=config)

        self.assertEqual(check()["status"], "satisfied")
        for field, boundary in (("model_winner", "return.model_winner"), ("return_lf_input", "return.embedding")):
            last[field] = 0
            self.assertTrue(check()["exact_answer"])
            self.assertEqual(check()["first_divergence"]["boundary"], boundary)
            last[field] = lf
        del run["literal_boundary"]
        self.assertEqual(check()["first_divergence"]["boundary"], "program.boundary")


class RetryTests(unittest.TestCase):
    def test_compiled_fallback_keeps_primary_and_fitted_owners(self):
        cfg=compile_program(EXAMPLES/"pair-swap-retry.ra")
        self.assertEqual(cfg["literal_reader"],"retry_fitted")
        plan=build_plan(cfg)["read"]
        self.assertEqual(plan["primary"]["head"],1)
        self.assertEqual(plan["fallback"]["blocks"],[27,31])
        for bad in ("whole source","",None):
            with self.assertRaises(ValueError):
                build_plan(dict(cfg,literal_reader=bad))

    @unittest.skipUnless(TORCH,"requires Qwen extras")
    def test_retries_before_emission_from_untouched_cache(self):
        out,calls,_=run_fixture("return_lf","retry_fitted",[1,5],[3,2])
        self.assertEqual(out["tokens"],[1,2,6])
        self.assertEqual(out["body_forwards"],5)
        self.assertEqual([s["primary"]["retry"] for s in out["steps"][:2]],[False,True])
        self.assertEqual(calls[2][:2],calls[3][:2])
        self.assertEqual(calls[-1][0],[[1],[1,2],[1]])
        self.assertEqual(calls[-1][1],[2])
        self.assertEqual(out["steps"][1]["read_sites"],[[27,2],[31,2]])
        self.assertEqual(out["steps"][0]["read_sites"],[[27,1]])

    @unittest.skipUnless(TORCH,"requires Qwen extras")
    def test_two_losing_writers_do_not_force_the_source_token(self):
        out,_,_=run_fixture("return_lf","retry_fitted",[1,5],[1,3])
        self.assertEqual(out["tokens"],[1,3,6])
        self.assertEqual(out["steps"][1]["model_winner"],3)

    @unittest.skipUnless(TORCH, "requires Qwen extras")
    def test_native_policy_can_change_retry_and_boundary_without_mutating_checkpoint(self):
        import torch
        from test_generation_stage_handoffs import small_engine
        from residual_assembly.backends.qwen35.literal_runtime import execute_literal, load_writer
        from residual_assembly.runtime.handoffs import Projection, handoffs

        engine = small_engine()
        config = compile_program(EXAMPLES / "pair-swap-retry.ra")
        lf, = engine.encode("\n")
        before = engine.body.embed_tokens.weight[lf].clone()

        def handler(edge):
            op, step = edge.frame.op, edge.frame.pc
            if op == "retry_read":
                return Projection(step == 1)
            if op == "return_lf":
                edge.value.zero_()
                return Projection(edge.value)
            if op == "emit":
                return Projection(ord("x") if step < 2 else engine.tok.eos_token_id)

        with handoffs(handler, name="stage_overrides"):
            run = execute_literal(config, engine, load_writer(), "red blue")
        self.assertEqual(run["body_forwards"], 5)
        self.assertEqual([row["primary"]["retry"] for row in run["steps"][:2]], [False, True])
        self.assertIsNone(run["steps"][-1]["return_lf_input"])
        self.assertTrue(torch.equal(engine.body.embed_tokens.weight[lf], before))
