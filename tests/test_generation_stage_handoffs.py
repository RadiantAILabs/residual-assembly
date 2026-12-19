"""Exercise synchronous handoffs on the public decoders and the native model they share."""

from importlib import util
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.handoffs import Projection, handoffs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXTRAS = all(util.find_spec(p) for p in ("torch", "transformers"))
CHECKPOINT = os.environ.get("RA_GENERATION_STAGE_CHECKPOINT")


def address_example():
    spec = util.spec_from_file_location("generation_source_address", EXAMPLES / "handoffs/generation_source_address.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tokenizer:
    eos_token_id = 0
    extra = {" red": 128, " blue": 129, " fox": 130}

    def __call__(self, text, **kwargs):
        pieces = list(re.finditer(r" red| blue| fox|[\s\S]", text))
        ids = [self.extra.get(m[0], ord(m[0][-1])) for m in pieces]
        return SimpleNamespace(input_ids=ids, offset_mapping=[m.span() for m in pieces])

    def encode(self, text, **kwargs):
        return self(text).input_ids

    def get_vocab(self):
        return {**{chr(i): i for i in range(1, 128)}, **self.extra, "<eos>": 0}

    def decode(self, ids, **kwargs):
        pieces = {v: k for k, v in self.extra.items()}
        return "".join(pieces.get(i, chr(i)) for i in ids if i or not kwargs.get("skip_special_tokens"))

    def batch_decode(self, rows, **kwargs):
        return [self.decode(ids, **kwargs) for ids in rows]


def small_engine():
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from residual_assembly.backends.qwen35.engine import Engine

    cfg = Qwen3_5TextConfig(vocab_size=132, hidden_size=32, intermediate_size=32, head_dim=8,
                            num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
                            linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1,
                            linear_num_value_heads=2, max_position_embeddings=1024, attn_implementation="eager",
                            tie_word_embeddings=True, eos_token_id=0)
    engine = Engine.__new__(Engine)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(149)
        engine.model = Qwen3_5ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)
    engine.body, engine.head = engine.model.model, engine.model.get_output_embeddings()
    engine.tok = Tokenizer()
    return engine


@unittest.skipUnless(EXTRAS, "requires Qwen extras")
class GenerationHandoffs(unittest.TestCase):
    def check_native_address(self, engine, prompt):
        from residual_assembly.backends.qwen35.transfer_runtime import execute_prompt

        example = address_example()
        program = compile_program(EXAMPLES / "handoffs/generation-source-address.ra")
        native = example.address_handler(program)
        cfg = compile_program(EXAMPLES / "read-backwards.ra")
        ids = engine.encode(prompt)
        addressed, reads, native_outputs, head_shapes, inputs, query_shapes = [], [], [], [], [], []
        cache = []

        def handler(edge):
            self.assertIs(edge.frame.request, prompt)
            self.assertIs(edge.frame.artifacts["engine"], engine)
            self.assertIs(edge.frame.artifacts["model"], engine.model)
            if edge.frame.op == "address":
                self.assertEqual(edge.frame.parent.op, "request")
                addressed.append(edge.value)
                return native(edge)
            if edge.frame.op == "read":
                reads.append(edge.details["position"])
            if edge.frame.op == "emit":
                inputs.append(edge.details["input_ids"].tolist()[0])
                cache.append(edge.details["cache"])
                if edge.frame.pc == 0:
                    return Projection(ids[0])

        sites = {"token_boundary": lambda m, a, out: native_outputs.append(out),
                 "logits": lambda m, a, out: head_shapes.append(tuple(out.shape)),
                 "module:model.layers.27.self_attn.q_proj": lambda m, a, out: query_shapes.append(tuple(out.shape))}
        with handoffs(handler, name="native_source") as receipts:
            out = execute_prompt(engine, cfg, prompt, sites=sites)
        self.assertEqual(len(native_outputs), 1)
        self.assertEqual(len(head_shapes), 1 + len(out["tokens"]))
        self.assertEqual(len(query_shapes), len(head_shapes))
        self.assertEqual(addressed, list(range(len(ids) - 1, len(ids) - len(inputs) - 1, -1)))
        selected = int(native_outputs[0].logits[0, -1, ids].argmax())
        self.assertEqual(reads, [selected] + addressed[1:])
        self.assertEqual([s["source_token_position"] for s in out["steps"]], reads)
        self.assertEqual(inputs, [ids] + [[t] for t in out["tokens"][:-1]])
        self.assertGreaterEqual(len(inputs), 2)
        self.assertEqual(inputs[1], [ids[0]])
        self.assertTrue(all(c is cache[0] for c in cache))
        self.assertEqual([r["op"] for r in receipts], ["address", "emit"])
        self.assertFalse(engine.model._forward_hooks)
        self.assertFalse(engine.head._forward_hooks)
        return addressed[0], reads[0]

    def test_compiled_native_forward_inside_attention(self):
        self.check_native_address(small_engine(), "abcd")

    @unittest.skipUnless(CHECKPOINT, "set RA_GENERATION_STAGE_CHECKPOINT for the live 4B checkpoint")
    def test_checkpoint_native_forward_inside_attention(self):
        from residual_assembly.backends.qwen35.engine import Engine
        self.assertEqual(self.check_native_address(Engine(CHECKPOINT), "1 + "), (2, 0))

    def test_spans_clean_prefill_edits_address_release_and_boundary(self):
        import torch
        from residual_assembly.backends.qwen35.transfer_runtime import execute_prompt

        engine = small_engine()
        cfg = dict(binding="data_words", address="forward", stop="data_line",
                   b12=[dict(op="scale", gain=0.5)], post27=[dict(op="h1_gain", gain=2.0)],
                   prefill_cache="clean", boundary_until="source_end")
        request = "1 2\na"
        events, prefills, calls, caches = [], [], [], []
        def intercept(edge):
            op, step = edge.frame.op, edge.frame.pc
            events.append((op, step))
            self.assertIs(edge.frame.request, request)
            if op == "request" and edge.phase == "before":
                return Projection("1 2\nb")
            if op == "read":
                self.assertEqual(edge.frame.artifacts["prompt_ids"][-1], ord("b"))
                prefills.append(edge.details["pass_name"])
                return Projection(torch.zeros_like(edge.value))
            if op == "b12":
                self.assertEqual(edge.details["pass_name"], "decision")
                return Projection(edge.value * 0.5)
            if op == "post27" or op == "release":
                return Projection(edge.value.clone())
            if op == "boundary":
                self.assertEqual(edge.value, step == 0)
                return Projection(False)
            if op == "retain_cache":
                self.assertIs(edge.value, calls[0][1])
            if op == "boundary_readout":
                self.assertFalse(edge.value["suppressed"])
            if op == "emit":
                caches.append(edge.details["cache"])
                return Projection([ord("c"), engine.tok.eos_token_id][step])

        def body(module, args, kwargs, output):
            calls.append((kwargs["input_ids"][0].tolist(), output.past_key_values))
        with engine.body.register_forward_hook(body, with_kwargs=True), handoffs(intercept, name="edit"):
            out = execute_prompt(engine, cfg, request, trace_scores=True)
        self.assertEqual(prefills, ["clean_prefill", "decision"])
        self.assertEqual([e for e in events if e[0] in ("source_slots", "b12", "post27", "release")],
                         [("source_slots", -1), ("post27", 0), ("b12", 0), ("post27", 0),
                          ("release", 1), ("post27", 1)])
        self.assertEqual(out["tokens"], [ord("c"), 0])
        self.assertEqual(out["stop"], "EOS")
        self.assertEqual([v[0] for v in calls], [engine.encode("1 2\nb")] * 2 + [[ord("c")]])
        self.assertIs(calls[0][1], caches[0])
        self.assertIs(caches[0], caches[1])
        self.assertIsNot(caches[0], calls[1][1])
        self.assertEqual([op for op, _ in events].count("retain_cache"), 1)
        self.assertEqual([op for op, _ in events].count("boundary_readout"), 2)

    def test_invalid_projection_unwinds_at_first_reached_port(self):
        import torch
        from residual_assembly.backends.qwen35.transfer_runtime import execute_prompt

        engine = small_engine()
        cfg = compile_program(EXAMPLES / "read-backwards.ra")
        baseline = execute_prompt(engine, cfg, "abc")
        for op, value in (("address", True), ("address", -1), ("source_slots", [99]),
                          ("read", torch.empty(0)), ("emit", engine.head.weight.shape[0])):
            with self.subTest(op=op, value=value):
                phases = []
                def invalid(edge):
                    phases.append((edge.frame.op, edge.phase))
                    if edge.frame.op == op and edge.phase == "after":
                        return Projection(value)
                with self.assertRaisesRegex(ValueError, "Invalid projection"), handoffs(invalid, name="invalid"):
                    execute_prompt(engine, cfg, "abc", sites={"logits": lambda m, a, out: None})
                self.assertIn((op, "error"), phases)
                self.assertEqual(phases[-1], ("request", "error"))
                self.assertFalse(engine.head._forward_hooks)
        with handoffs(lambda edge: None, name="observe"):
            self.assertEqual(execute_prompt(engine, cfg, "abc"), baseline)
        self.assertEqual(execute_prompt(engine, cfg, "abc"), baseline)

    def test_literal_schedule_writer_and_unedited_release(self):
        import torch
        from residual_assembly.backends.qwen35.literal_runtime import live_literal

        engine = small_engine()
        data = "a b"
        cfg = compile_program(EXAMPLES / "literal/pair-swap.ra")
        calls, visited, blocks = [], [], []
        fitted_reads = []
        native_ids = torch.tensor([[3, 7]])
        with torch.inference_mode():
            expected = engine.model(native_ids, use_cache=False).logits

        def edit(edge):
            op, step = edge.frame.op, edge.frame.pc
            self.assertIs(edge.frame.request, data)
            if op == "source_schedule":
                return Projection(edge.value[::-1])
            if op == "address":
                visited.append(edge.value)
            if op == "read":
                block = edge.details["block"]
                fitted_reads.append((step, block))
                if step == 0 and block == 27:
                    nested = engine.model(input_ids=native_ids, use_cache=False)
                    self.assertTrue(torch.equal(nested.logits, expected))
                return Projection(edge.value.clone())
            if op == "writer":
                if step == 1:
                    return Projection(torch.zeros_like(edge.value))
            if op == "release":
                self.assertEqual(step, 2)
            if op == "emit":
                if step == 1:
                    self.assertEqual(edge.value, 0)
                return Projection([ord("c"), ord("d"), 10][step])

        def body(module, args, kwargs):
            if kwargs["use_cache"]:
                calls.append((kwargs["input_ids"].tolist()[0], kwargs.get("past_key_values")))
        with patch("residual_assembly.backends.qwen35.engine.Engine", return_value=engine), \
             engine.body.register_forward_pre_hook(body, with_kwargs=True), handoffs(edit, name="literal"):
            out = live_literal(cfg, "checkpoint", data, sites={
                "block[27].full_attention": lambda m, a, output: blocks.append(m.layer_idx)})
        self.assertEqual(out["source_schedule"], visited)
        self.assertEqual([s.get("source_token") for s in out["steps"]], [ord("a"), ord("b"), None])
        self.assertEqual(fitted_reads, [(0, 27), (0, 31), (1, 27), (1, 31)])
        self.assertEqual((out["line"], out["stop"], len(blocks), out["body_forwards"]), ("cd", "LF", 5, 4))
        self.assertEqual([c[0] for c in calls[2:]], [[ord("c")], [ord("d")]])
        self.assertTrue(all(c[1] is calls[1][1] for c in calls[1:]))

    def test_reversal_reads_tail_and_fixed_final_decision(self):
        import torch
        from residual_assembly.runtime.qrun import live

        engine = small_engine()
        words = ["red", "blue"]
        cfg = dict(address="external", suppress=True, scale=1.0)
        visits, ids, widths = [], [], []
        def handle(edge):
            self.assertIs(edge.frame.request, words)
            op, step = edge.frame.op, edge.frame.pc
            visits.append((op, step))
            if op == "address":
                return Projection(step)
            if op == "read":
                self.assertEqual(edge.details["slot"], step)
                return Projection(torch.zeros_like(edge.value))
            if op == "suppress":
                return Projection(True)
            if op == "writer":
                self.assertEqual(edge.details["norms"]["addressed_gated_l2"], 0)
            if op == "emit":
                return Projection([0, 129, 10][step])
        def observe(m, args, kwargs):
            ids.append(kwargs["input_ids"].tolist())
        with patch("residual_assembly.backends.qwen35.engine.Engine", return_value=engine), \
             engine.body.register_forward_pre_hook(observe, with_kwargs=True), handoffs(handle, name="tail"):
            out = live(cfg, "checkpoint", words, sites={"logits": lambda m, a, v: widths.append(v.shape[0])})
        self.assertEqual(out["tokens"], [0, 129, 10])
        self.assertEqual([r[0][-1] for r in ids[1:]], [0, 129])
        self.assertEqual(widths, [4] * 5)
        self.assertIn(("release", 2), visits)
        self.assertEqual([e for e in visits if e[0] == "suppress"], [("suppress", 0)])
        self.assertNotIn(("writer", 2), visits)

    def test_occurrence_selected_span_embeddings_lf_and_release(self):
        import torch
        from residual_assembly.backends.qwen35 import occurrence

        engine = small_engine()
        data = "a x b x"
        for finish in ("return_lf", "native"):
            seen, inputs = [], []
            def dispatch(edge):
                op, step = edge.frame.op, edge.frame.pc
                seen.append(op)
                self.assertEqual(edge.frame.request, {"data": data, "anchor": "x", "ordinal": 2})
                if op == "predecessor":
                    self.assertEqual(edge.value, (4, 4))
                    self.assertEqual(int(edge.frame.artifacts["address"].occurrences[0]), 2)
                    return Projection((0, 0))
                if op == "read":
                    self.assertTrue(torch.equal(edge.value, engine.body.embed_tokens.weight[ord("a")]))
                    return Projection(engine.body.embed_tokens.weight[ord("c")])
                if op == "return_lf":
                    self.assertTrue(torch.equal(edge.value, engine.body.embed_tokens.weight[10]))
                if op == "write":
                    expected = engine.body.embed_tokens.weight[ord("c") if step == 0 else 10]
                    self.assertTrue(torch.equal(edge.value, expected))
                if op == "writer" and step == 0:
                    expected = engine.body.norm(engine.body.embed_tokens.weight[ord("c")])
                    self.assertTrue(torch.equal(edge.value[0], expected))
                if op == "emit":
                    return Projection(ord("c") if step == 0 else 10)
            def pre(m, a, kwargs):
                inputs.append(kwargs["input_ids"].tolist())
            with patch("residual_assembly.backends.qwen35.engine.Engine", return_value=engine), \
                 engine.body.register_forward_pre_hook(pre, with_kwargs=True), handoffs(dispatch, name="lookup"):
                out = occurrence.execute(dict(finish=finish), "checkpoint", data, "x", 2)
            self.assertEqual(inputs[1:], [[[ord("c")]]])
            self.assertEqual((out["start"], out["end"], out["tokens"], out["stop"]), (0, 0, [ord("c"), 10], "LF"))
            self.assertEqual(out["boundary_write"], finish == "return_lf")
            second = ["return_lf", "write"] if finish == "return_lf" else ["release"]
            self.assertEqual(seen, ["request", "predecessor", "address", "read", "write", "writer", "emit",
                                    *second, "writer", "emit", "request"])

    def test_residual_selector_remap_capture_writer_and_release(self):
        import torch
        from residual_assembly.backends.qwen35 import lookup_request, residual_lookup

        engine = small_engine()
        cfg = compile_program(EXAMPLES / "lookup/standalone-space.ra")
        prompt = lookup_request.DIRECT.format(data="a x b x", anchor="x", ordinal="second")
        reached, head_rows = [], []
        chosen = {}
        def select(engine, req, canonical, *, word_boundary):
            self.assertEqual(word_boundary, cfg["word_boundary"])
            engine.body(inputs_embeds=engine.body.embed_tokens(torch.tensor([canonical.input_ids])), use_cache=True)
            positions = [i for i, (lo, hi) in enumerate(canonical.offset_mapping)
                         if req.relative((lo, hi)) and req.canonical[lo:hi].isalpha()]
            a, _, b, x = positions
            tags = [int(i in positions) for i in range(len(canonical.input_ids))]
            chosen.update(alternate=a, source=b)
            return dict(tags=tags, source=b, anchor=x), dict(word_boundary=word_boundary)

        def dispatch(edge):
            self.assertIs(edge.frame.request, prompt)
            op = edge.frame.op
            reached.append(op)
            if op == "selector":
                self.assertEqual(edge.value, chosen["source"])
                return Projection(chosen["alternate"])
            if op == "source_schedule":
                self.assertEqual(edge.frame.artifacts["bound"]["source_char_ranges"], [[0, 1]])
            if op == "capture":
                return Projection(torch.zeros_like(edge.value))
            if op == "read":
                self.assertEqual(torch.count_nonzero(edge.value).item(), 0)
            if op == "writer":
                return Projection(torch.ones_like(edge.value))
            if op == "emit":
                return Projection([ord("y"), 10][edge.frame.pc])
            if op == "writer_result":
                self.assertEqual(edge.value["first_line"], "y")

        with patch("residual_assembly.backends.qwen35.operators.lookup.LookupReadouts.select",
                   autospec=True, side_effect=lambda _, *args, **kw: select(*args, **kw)) as selector, \
             patch("residual_assembly.backends.qwen35.engine.Engine", return_value=engine), handoffs(dispatch, name="mix"):
            out = residual_lookup.execute(cfg, "checkpoint", prompt, sites={
                "logits": lambda m, args, out: head_rows.append(args[0])})
        selector.assert_called_once()
        self.assertEqual(reached, ["request", "bind", "selector", "source_schedule", "capture", "address",
                                   "read", "writer", "emit", "release", "writer", "emit", "writer_result", "request"])
        self.assertEqual((out["stop"], out["tokens"], out["consumed_positions"]), ("LF", [121, 10], out["positions"]))
        self.assertEqual(out["decisions"][0]["source_token_id"], ord("a"))
        self.assertEqual((out["cost"]["body_forwards"], out["cost"]["head_forwards"]), (3, 2))
        self.assertTrue(all(torch.all(row == 1) for row in head_rows))

    def test_compose_source_order_named_artifacts_and_scheduler_recovery(self):
        import torch
        from residual_assembly.backends.qwen35 import composition, composition_batch
        from residual_assembly.compiler.composition_plan import parse
        from test_composition_batch import native_engine

        engine = native_engine()
        cfg = parse("""target qwen.compose
generate first from input.tokens for 2:
    capture attention block[3].head[1] at decision 0 as focus
    capture final_norm at decision 1 as donor
    emit tokens as pieces
generate next from pieces + prompt_argmax(focus) for 1:
    replace final_norm at decision 0 from donor
    emit tokens as second
generate sibling from input.tokens for 1:
    emit tokens as third
""")
        prompt = "357"
        ordered, seen = [], []
        def edit(edge):
            self.assertIs(edge.frame.request, prompt)
            op, step = edge.frame.op, edge.frame.pc
            seen.append(op)
            if op == "generate":
                if edge.phase == "before":
                    ordered.append(edge.value["name"])
                return
            if op == "request":
                return
            self.assertEqual(edge.frame.parent.op, "generate")
            self.assertEqual(edge.frame.instruction["name"], ordered[-1])
            if op == "capture":
                return Projection(torch.zeros_like(edge.value))
            if op == "capture_attention":
                self.assertIs(edge.value, edge.frame.artifacts["attention"]["focus"])
            if op == "prompt_argmax":
                self.assertIs(edge.details["address"], edge.frame.artifacts["attention"]["focus"])
                return Projection(17)
            if op == "prompt" and ordered[-1] == "next":
                self.assertEqual(edge.value, [13, 14, 17])
            if op == "replace":
                self.assertTrue(torch.equal(edge.value, torch.zeros_like(edge.value)))
                self.assertIs(edge.details["donor"], edge.frame.artifacts["residuals"]["donor"])
            if op == "emit" and ordered[-1] == "first":
                return Projection(11 + step)
            if op == "emit_tokens" and ordered[-1] == "first":
                self.assertEqual(edge.value, [11, 12])
                return Projection([13, 14])

        outputs = []
        for execution in ("sequential", "batched", "shared-batched", "scheduled"):
            ordered.clear()
            with handoffs(edit, name="compose"):
                if execution == "scheduled":
                    out = composition_batch.execute_scheduled(cfg, engine, prompt, mode="shared", batch_policy="candidate",
                                                              waves=[[0, 2], [1]])
                else:
                    out = composition.execute(cfg, engine, prompt, execution=execution, batch_policy="candidate")
            self.assertEqual(ordered, ["first", "next", "sibling"])
            first, second, sibling = out["generations"]
            self.assertEqual(first["tokens"], [11, 12])
            self.assertEqual(first["steps"][1]["input_ids"], [11])
            self.assertEqual(first["exported_tokens"], [13, 14])
            self.assertEqual(second["steps"][0]["input_ids"], [13, 14, 17])
            self.assertEqual(second["tokens"], [0])
            self.assertEqual(out["execution"]["counters"]["body_forwards"], 4)
            if execution != "sequential":
                self.assertIn("active stage handoffs", out["execution"]["fallbacks"][0])
                self.assertEqual(out["execution"]["batch_policy"], "exact")
                self.assertEqual(out["execution"]["requested_batch_policy"], "candidate")
            outputs.append(out["generations"])
        self.assertTrue(all(g == outputs[0] for g in outputs))
        self.assertIn("capture_attention", seen)
        restored = composition.execute(cfg, engine, prompt, execution="batched")
        self.assertEqual(restored["execution"]["fallbacks"], [])

    def test_occurrence_missing_predecessor_stops_before_writer(self):
        from residual_assembly.backends.qwen35 import occurrence

        engine = small_engine()
        events = []
        with patch("residual_assembly.backends.qwen35.engine.Engine", return_value=engine), \
             handoffs(lambda edge: events.append((edge.frame.op, edge.phase)), name="observe"):
            with self.assertRaisesRegex(ValueError, "missing occurrence"):
                occurrence.execute(dict(finish="native"), "checkpoint", "a x", "x", 2)
        self.assertEqual(events, [("request", "before"), ("predecessor", "after"), ("request", "error")])

    def test_occurrence_machine_routes_count_head_and_only_emits_for_active_lanes(self):
        import torch
        from residual_assembly.backends.qwen35.occurrence import Machine

        engine = small_engine()
        ids = [engine.encode("a x b x")] * 2
        reached = []
        def route(edge):
            self.assertIs(edge.frame.request["ids"], ids)
            op, step = edge.frame.op, edge.frame.pc
            if op == "read" and edge.details["lane"] == 0:
                self.assertEqual(edge.details["weights"].shape[0], 2)
                return Projection(torch.zeros_like(edge.value))
            if op == "write":
                return Projection(edge.value.clone())
            if op == "emit":
                lane = edge.details["lane"]
                reached.append((step, lane))
                return Projection(0 if lane == 0 else [ord("b"), 10][step])

        with handoffs(route, name="lanes"):
            first, second = Machine(engine).run(ids, ["x"] * 2, [2] * 2, ["count_head", "copy_return"])
        self.assertEqual(reached, [(0, 0), (0, 1), (1, 1)])
        self.assertEqual((first["stop"], second["stop"]), ("EOS", "LF"))

    def test_overlapping_transfer_scopes_restore_eager_on_last_exit(self):
        from contextvars import Context
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
        from residual_assembly.backends.qwen35.transfer_runtime import eager_read

        # Both applications use the same physical attention module. Finish the
        # first scope while the second still owns a suspended read.
        attn = small_engine().body.layers[27].self_attn
        q = torch.zeros(1, 16, 1, 8)
        kv = torch.zeros(1, 4, 1, 8)
        native = qm.eager_attention_forward
        def forward():
            mixture, _ = qm.eager_attention_forward(attn, q, kv, kv, None, scaling=1)
            return float(mixture[0, 0, 0, 0])
        a, b = Context(), Context()
        first = eager_read(attn, lambda m, mix, w, v: mix + 1)
        second = eager_read(attn, lambda m, mix, w, v: mix + 2)
        a.run(first.__enter__)
        try:
            b.run(second.__enter__)
            try:
                self.assertEqual([a.run(forward), b.run(forward), forward()], [1, 2, 0])
            finally:
                a.run(first.__exit__, None, None, None)
            self.assertEqual(b.run(forward), 2)
        finally:
            b.run(second.__exit__, None, None, None)
        self.assertIs(qm.eager_attention_forward, native)

    @unittest.skipUnless(CHECKPOINT, "set RA_GENERATION_STAGE_CHECKPOINT for the live 4B checkpoint")
    def test_checkpoint_standalone_space_pieces_survive_stage_observation(self):
        from residual_assembly.backends.qwen35.residual_lookup import execute

        cfg = compile_program(EXAMPLES / "lookup/standalone-space.ra")
        request = (EXAMPLES / "lookup/standalone-space.txt").read_bytes().decode()
        pieces = []
        def observe(edge):
            self.assertIs(edge.frame.request, request)
            if edge.frame.op == "selector":
                scores = edge.frame.artifacts["canonical_scores"]
                self.assertEqual(scores["word_boundary"], "literal_space_reset")
            if edge.frame.op == "read":
                pieces.append(edge.frame.artifacts["bound"]["ids"][edge.details["position"]])
        with handoffs(observe, name="observe_reset") as receipts:
            out = execute(cfg, CHECKPOINT, request)
        self.assertEqual(receipts, [])
        self.assertEqual(out["source_char_ranges"], [[15, 18], [18, 20]])
        self.assertEqual(pieces, [2906, 656])
        self.assertEqual(out["tokens"][:2], pieces)
        self.assertEqual(out["first_line"], "icaob")
        self.assertEqual(out["cost"]["body_forwards"], len(out["tokens"]) + 1)
        self.assertEqual(out["cost"]["head_forwards"], len(out["tokens"]))
