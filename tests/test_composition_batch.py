"""Hybrid-cache branching, strict numerical policy and real compose conformance."""

from copy import deepcopy
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from residual_assembly.compiler import compile_program
from residual_assembly.compiler.composition_plan import parse

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/composition"
EXTRAS = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))
SIBLINGS = """\
target qwen.compose
generate lookup from input.tokens for 1:
    emit tokens as value
    capture final_norm at decision 0 as donor
generate continuation from input.tokens + value for 2:
    emit tokens as native
generate replay from input.tokens + value for 2:
    replace final_norm at decision 0 from donor
    capture final_norm at decision 0 as applied
    emit tokens as repeated
"""
WAVES = [[0], [1, 2]]


def native_engine():
    """Stock request path and hybrid layers with a small vocabulary and inner widths."""
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, Qwen3_5Tokenizer
    from residual_assembly.backends.qwen35.engine import Engine

    cfg = Qwen3_5TextConfig(vocab_size=32, hidden_size=2560, intermediate_size=8, head_dim=8,
                            num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
                            linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1,
                            linear_num_value_heads=2, max_position_embeddings=32, attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        model = Qwen3_5ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)
    engine = Engine.__new__(Engine)
    engine.model, engine.body, engine.head = model, model.model, model.get_output_embeddings()
    vocab = {char: i for i, char in enumerate("0123456789abcdefghijklmnopqrstuv")}
    engine.tok = Qwen3_5Tokenizer(vocab=vocab, merges=[], eos_token=None)
    return engine


@unittest.skipUnless(EXTRAS, "requires Qwen extras")
class ScheduleTests(unittest.TestCase):
    def test_attention_barrier_then_complete_and_proper_forks(self):
        from residual_assembly.backends.qwen35.composition import execute

        source = Path(__file__).parent / "fixtures/composition/attention-prefix.ra"
        config = compile_program(source)
        engine = native_engine()
        serial = execute(config, engine, "357")["generations"]
        self.assertNotEqual(serial[-2]["steps"][0]["input_ids"], serial[-1]["steps"][0]["input_ids"])
        for policy in ("exact", "candidate"):
            with self.subTest(policy=policy):
                result = execute(config, engine, "357", execution="shared-batched", batch_policy=policy)
                report = result["execution"]
                self.assertEqual(report["fallbacks"], [])
                self.assertEqual(result["generations"][:2], serial[:2])
                self.assertEqual(report["groups"][0]["generations"], ["producer"])
                self.assertEqual(report["groups"][0]["body_batch_widths"], [1, 1])
                counts = report["counters"]
                self.assertEqual(counts["resident_attention_edges"], 1)
                self.assertEqual(counts["shared_prefills"] - counts["proper_prefix_prefills"], 1)
                self.assertEqual(counts["verification_body_forwards"], 0)
                self.assertEqual(counts["verification_head_forwards"], 0)
                if policy == "exact":
                    self.assertEqual(result["generations"], serial)
                    self.assertEqual(counts["proper_prefix_prefills"], 0)
                else:
                    self.assertEqual(counts["proper_prefix_prefills"], 1)
                    self.assertEqual(counts["proper_prefix_positions"], 3)
                    self.assertEqual(counts["suffix_token_positions"], 6)
                    left, right = result["generations"][-2:]
                    for actual, reference in zip((left, right), serial[-2:]):
                        self.assertEqual(actual["steps"][0]["input_ids"], reference["steps"][0]["input_ids"])

    def test_attention_payload_reaches_native_embedding_before_trace(self):
        import torch
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.composition_attention import ResidentAddress, _observe
        from residual_assembly.backends.qwen35.composition_lanes import Lane

        engine = native_engine()
        config = compile_program(EXAMPLES / "attention-read.ra")
        serial = execute(config, engine, "357")["generations"]
        gathered, terms, prompts, embeddings, events = [], [], [], [], []

        def profile(frame, event, value):
            code = frame.f_code
            if code is _observe.__code__ and event == "c_call" and value.__name__ == "index_select":
                gathered.append((value.__self__, frame.f_locals["position"]))
            elif code is _observe.__code__ and event == "return":
                events.append(frame.f_locals["table"]["focus"])
            elif code is Lane.resolve.__code__ and event == "c_call" and value is torch.cat:
                terms.append(tuple(frame.f_locals["terms"]))
            elif code is Lane.resolve.__code__ and event == "return":
                prompts.append(value.prompt)
            elif code is torch.nn.Embedding.forward.__code__ and event == "call":
                embeddings.append(frame.f_locals["input"])
                events.append("embed")
            elif code is ResidentAddress.render_capture.__code__ and event == "call":
                events.append("trace")

        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            out = execute(config, engine, "357", execution="shared-batched")
        finally:
            sys.setprofile(previous)
        self.assertEqual(out["generations"], serial)
        first, decode, address, consumer, render = events
        self.assertEqual([first, decode, consumer, render], ["embed", "embed", "embed", "trace"])
        self.assertIs(gathered[0][0], prompts[0])
        self.assertIs(gathered[0][1], address.position)
        emitted, selected = terms[0]
        self.assertIs(selected, address.selected)
        self.assertEqual(emitted.tolist(), serial[0]["tokens"])
        self.assertEqual(embeddings[-1].data_ptr(), prompts[-1].data_ptr())
        self.assertEqual(embeddings[-1].tolist(), [emitted.tolist() + selected.tolist()])
        counts = out["execution"]["counters"]
        self.assertEqual((counts["resident_attention_edges"], counts["cuda_attention_edges"],
                          counts["resident_token_edges"], counts["source_order_fallbacks"]), (1, 0, 1, 0))

    def test_attention_scopes_and_shared_addressed_consumers(self):
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        terms = "pieces + prompt_argmax(last) + prompt_argmax(first) + prompt_argmax(last)"
        config = parse(f"""target qwen.compose
generate seed from input.tokens for 1:
    emit tokens as prefix
generate producer from prefix + input.tokens for 2:
    capture attention block[27].head[1] at decision 1 as last
    capture attention block[3].head[2] at decision 0 as first
    capture final_norm at decision 0 as donor
    emit tokens as pieces
generate independent from prefix + input.tokens for 1:
    emit tokens as other
generate receiver from {terms} for 1:
    replace final_norm at decision 0 from donor
    emit tokens as one
generate sibling from {terms} for 1:
    emit tokens as two""")
        for text in ("3", "87535"):
            reference = execute(config, engine, text)["generations"]
            producer_prompt = reference[0]["tokens"] + engine.encode(text)
            producer = reference[1]
            donor, last, first = producer["captures"]
            self.assertEqual([donor["artifact"], last["artifact"], first["artifact"]], ["donor", "last", "first"])
            self.assertEqual(first["source_ids"], producer_prompt)
            self.assertEqual(last["source_ids"], producer_prompt + producer["tokens"][:1])
            self.assertNotEqual(first["weights_sha256"], last["weights_sha256"])
            for mode, policy in (("batched", "exact"), ("shared-batched", "exact"), ("shared-batched", "candidate")):
                with self.subTest(text=text, mode=mode, policy=policy):
                    out = execute(config, engine, text, execution=mode, batch_policy=policy)
                    work = out["execution"]
                    self.assertFalse(work["fallbacks"])
                    self.assertEqual(work["counters"]["resident_attention_edges"], 6)
                    self.assertEqual(work["counters"]["shared_prefills"], int(mode == "shared-batched"))
                    self.assertEqual(work["counters"]["verification_body_forwards"], 0)
                    group = next(g for g in work["groups"] if "producer" in g["generations"])
                    self.assertEqual(group["generations"], ["producer"])
                    self.assertEqual(group["body_batch_widths"], [1, 1])
                    if policy == "exact":
                        self.assertEqual(out["generations"], reference)
                    else:
                        for i in (3, 4):
                            self.assertEqual(out["generations"][i]["prompt_sources"], reference[i]["prompt_sources"])

    def test_attention_hook_fallback_and_early_eos(self):
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.composition_batch import Work

        engine = native_engine()
        config = compile_program(EXAMPLES / "attention-read.ra")
        for mode in ("sequential", "batched", "shared-batched"):
            inputs = []

            def shift(module, args, output):
                inputs.append(args[0].tolist())
                return output.roll(len(inputs), dims=-1)

            with engine.body.embed_tokens.register_forward_hook(shift):
                out = execute(config, engine, "357", execution=mode)
            self.assertEqual(out["execution"]["actual"], "sequential")
            if mode == "sequential":
                self.assertNotIn("source_order_fallbacks", out["execution"]["counters"])
                self.assertNotIn("resident_attention_edges", out["execution"]["counters"])
                expected = out["generations"], inputs
            else:
                self.assertEqual(out["execution"]["counters"]["resident_attention_edges"], 0)
                self.assertEqual(out["execution"]["counters"]["source_order_fallbacks"], 1)
                self.assertIn("hooks", out["execution"]["fallbacks"][0])
                self.assertEqual((out["generations"], inputs), expected)

        clean = execute(config, engine, "357", execution="batched")
        self.assertEqual(clean["execution"]["actual"], "scheduled")
        engine.tok.eos_token_id = clean["generations"][0]["tokens"][0]
        native_body = Work.body
        for policy in ("exact", "candidate"):
            with patch.object(Work, "body", autospec=True, side_effect=native_body) as body:
                with self.assertRaisesRegex(ValueError, "first reached EOS before a declared binding"):
                    execute(config, engine, "357", execution="shared-batched", batch_policy=policy)
                self.assertEqual(body.call_count, 1)

    def test_module_attention_callback_keeps_both_receiver_visits(self):
        from functools import wraps
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        config = compile_program(Path(__file__).parent / "fixtures/composition/attention-prefix.ra")
        native = qwen.eager_attention_forward
        for fail in (False, True):
            for mode in ("sequential", "shared-batched"):
                visits = []

                @wraps(native)
                def counted(module, query, *args, **kwargs):
                    if module.layer_idx == 3:
                        visits.append(query.shape[-2])
                        if fail and len(visits) == 5:
                            raise RuntimeError("second twin visited")
                    return native(module, query, *args, **kwargs)

                with patch.object(qwen, "eager_attention_forward", counted):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "second twin visited"):
                            execute(config, engine, "357", execution=mode)
                    else:
                        report = execute(config, engine, "357", execution=mode)["execution"]
                        self.assertEqual(report["actual"], "sequential")
                        if mode != "sequential":
                            self.assertIn("custom eager", report["fallbacks"][0])
                if mode == "sequential":
                    expected = visits
                else:
                    self.assertEqual(visits, expected)

    def test_nonfinite_predecessor_never_publishes_into_observed_program(self):
        import torch
        from residual_assembly.backends.qwen35.composition import execute

        source = """target qwen.compose
generate seed from input.tokens for 1:
    capture final_norm at decision 0 as donor
    emit tokens as pieces
generate receiver from pieces for 1:
    replace final_norm at decision 0 from donor
    capture attention block[3].head[1] at decision 0 as focus
    emit tokens as answer
"""
        engine = native_engine()
        with torch.no_grad():
            engine.body.norm.weight[0] = float("nan")
        for policy in ("exact", "candidate"):
            calls = []

            def observe(frame, event, value):
                if event == "call" and frame.f_code is torch.nn.Embedding.forward.__code__:
                    calls.append("embed")
                if (event == "call" and frame.f_code is torch.nn.Linear.forward.__code__
                        and frame.f_locals["self"] is engine.head):
                    calls.append("project")

            previous = sys.getprofile()
            try:
                sys.setprofile(observe)
                with self.assertRaisesRegex(ValueError, "Nonfinite final normalized prediction state"):
                    execute(parse(source), engine, "357", execution="shared-batched", batch_policy=policy)
            finally:
                sys.setprofile(previous)
            self.assertEqual(calls, ["embed"])

    def test_registered_attention_changes_address_or_raises_in_source_order(self):
        from transformers import AttentionInterface
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        config = compile_program(EXAMPLES / "attention-read.ra")

        def callback(module, *args, **kwargs):
            mixture, weights = qwen.eager_attention_forward(module, *args, **kwargs)
            visits.append((module.layer_idx, tuple(weights.shape)))
            if module.layer_idx == 27 and weights.shape[-2:] == (1, 4):
                weights = weights.clone()
                weights[0, 1, 0].zero_()
                weights[0, 1, 0, 2] = peak
            return mixture, weights

        with patch.dict(AttentionInterface._global_mapping):
            AttentionInterface.register("eager", callback)
            for peak in (1., -1.):
                for mode in ("sequential", "shared-batched"):
                    visits = []
                    if peak < 0:
                        with self.assertRaisesRegex(ValueError, "Invalid attention probability"):
                            execute(config, engine, "357", execution=mode)
                    else:
                        out = execute(config, engine, "357", execution=mode)
                        self.assertEqual(out["execution"]["actual"], "sequential")
                        read = out["generations"][1]["prompt_sources"][1]["address"]
                        self.assertEqual((read["source_position"], read["selected_id"], read["weight"]), (2, 7, 1.))
                        if mode == "sequential":
                            reference = out["generations"]
                        else:
                            self.assertEqual(out["generations"], reference)
                            self.assertIn("eager attention", out["execution"]["fallbacks"][0])
                    if mode == "sequential":
                        expected_visits = visits
                    else:
                        self.assertEqual(visits, expected_visits)

    def test_plan_and_waves_checked_even_before_fallback(self):
        from residual_assembly.backends.qwen35.composition_batch import execute_scheduled

        config = parse(SIBLINGS)
        for waves in ([[0, 1], [2]], [[0], [1]], [[0], [2, 2]], [[True], [1, 2]], [[0], [], [1, 2]]):
            with self.subTest(waves=waves), self.assertRaises(ValueError):
                execute_scheduled(config, object(), "x", waves=waves, mode="batched")
        bad = deepcopy(config)
        bad["generations"][2]["bindings"][0]["name"] = "value"
        with self.assertRaisesRegex(ValueError, "expected final_norm"):
            execute_scheduled(bad, object(), "x", waves=WAVES, mode="shared")

    def test_shape_and_artifact_identity_are_distinct(self):
        from residual_assembly.backends.qwen35.composition_batch import _groups

        def lane(name):
            return SimpleNamespace(call={"prompt": [name]}, prompt=SimpleNamespace(numel=lambda: 3))

        a, b, c, d = [lane(name) for name in ("a", "b", "a", "d")]
        self.assertEqual(list(_groups([a, b, c, d], "shared")), [([a, c], True), ([b, d], False)])

    def test_fork_copies_all_writable_state_across_lanes(self):
        import torch
        from transformers import Qwen3_5TextConfig
        from transformers.cache_utils import DynamicCache
        from residual_assembly.backends.qwen35.composition_batch import _fork

        config = Qwen3_5TextConfig(num_hidden_layers=32)
        cache = DynamicCache(config=config)
        original = torch.arange(12).view(1, 2, 3, 2).float()
        for i, kind in enumerate(config.layer_types):
            if kind == "full_attention":
                cache.update(original, original + 10, i)
            else:
                cache.update_conv_state(original.flatten(1, 2), i)
                cache.update_recurrent_state(original, i)
        _fork(cache, 3, torch.device("cpu"))
        for layer in cache.layers:
            states = ((layer.keys, layer.values) if hasattr(layer, "keys")
                      else (layer.conv_states[0], layer.recurrent_states[0]))
            for state in states:
                self.assertEqual(state.shape[0], 3)
                reference = state[0].clone()
                state[1].fill_(-1)
                self.assertTrue(torch.equal(state[0], reference))
                self.assertTrue(torch.equal(state[2], reference))

    def test_first_source_failure_and_stateful_head_fallback(self):
        import torch
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.composition_batch import execute_scheduled

        engine = native_engine()
        model = engine.model
        source = """target qwen.compose
generate seed from input.tokens for 1:
    emit tokens as a
generate earlier from a for 1000:
    emit tokens as b
generate later from input.tokens for 1000:
    emit tokens as c"""
        for policy in ("exact", "candidate"):
            with self.assertRaisesRegex(ValueError, "earlier exceeds"):
                execute_scheduled(parse(source), engine, "357", waves=[[0, 2], [1]], mode="shared",
                                  batch_policy=policy)
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode
        from residual_assembly.backends.qwen35.composition_batch import _unsupported

        engine.body.embed_tokens.max_norm = 0.5
        self.assertIn("max_norm", _unsupported(engine, parse(SIBLINGS)["generations"]))
        engine.body.embed_tokens.max_norm = None
        self.assertIsNone(_unsupported(engine, parse(SIBLINGS)["generations"]))
        for mode_type in (TorchFunctionMode, TorchDispatchMode):
            class Port(mode_type):
                def __torch_function__(self, func, types, args=(), kwargs=None):
                    return func(*args, **(kwargs or {}))

                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    return func(*args, **(kwargs or {}))

            with Port():
                self.assertIn("override mode", _unsupported(engine, parse(SIBLINGS)["generations"]))

        class StatefulHead(torch.nn.Linear):
            visits = 0

            def forward(self, row):
                self.visits += 1
                torch.rand(1)
                return super().forward(row).roll(self.visits, dims=-1)

        head = StatefulHead(2560, 32, bias=False, dtype=torch.bfloat16).eval().requires_grad_(False)
        model.set_output_embeddings(head)
        engine.head = head
        config = parse(SIBLINGS)
        torch.manual_seed(123)
        expected = execute(config, engine, "357")["generations"]
        rng = torch.get_rng_state()
        for policy in ("exact", "candidate"):
            head.visits = 0
            torch.manual_seed(123)
            result = execute_scheduled(config, engine, "357", waves=WAVES, mode="shared", batch_policy=policy)
            self.assertEqual(result["generations"], expected)
            self.assertEqual(result["execution"]["actual"], "sequential")
            self.assertIn("non-native module", result["execution"]["fallbacks"][0])
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(head.visits, 5)

    def test_native_request_schedules_and_registry_extensions_use_source_order(self):
        import torch
        from transformers import AttentionInterface, masking_utils
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        config = parse(SIBLINGS)
        self.assertEqual(engine.encode("357"), [3, 5, 7])
        serial = execute(config, engine, "357")
        for policy, body_calls, head_calls in (("exact", 4, 5), ("candidate", 3, 3)):
            result = execute(config, engine, "357", execution="shared-batched", batch_policy=policy)
            report = result["execution"]
            self.assertEqual(report["actual"], "scheduled")
            self.assertEqual(report["counters"]["shared_prefills"], 1)
            self.assertEqual(report["counters"]["body_forwards"], body_calls)
            self.assertEqual(report["counters"]["head_forwards"], head_calls)
            if policy == "exact":
                self.assertEqual(result["generations"], serial["generations"])

        for registry, native, visits in ((AttentionInterface, qwen.eager_attention_forward, 40),
                                         (masking_utils.AttentionMaskInterface, masking_utils.eager_mask, 5)):
            # register() is a public extension point. Restore both presence and value.
            with patch.dict(registry._global_mapping):
                def callback(*args, **kwargs):
                    calls.append(torch.rand((), generator=rng).item())
                    return native(*args, **kwargs)

                registry.register("eager", callback)
                for mode, policy in (("sequential", "exact"), ("shared-batched", "exact"),
                                     ("shared-batched", "candidate")):
                    calls = []
                    rng = torch.Generator().manual_seed(11)
                    result = execute(config, engine, "357", execution=mode, batch_policy=policy)
                    self.assertEqual(result["execution"]["actual"], "sequential")
                    if mode == "sequential":
                        expected_calls = calls
                        self.assertEqual(len(calls), visits)
                    else:
                        self.assertIn("eager attention or mask", result["execution"]["fallbacks"][0])
                        self.assertEqual(calls, expected_calls)
                    self.assertEqual(result["generations"], serial["generations"])

    def test_request_installs_hook_once_and_returns_original_ids(self):
        from residual_assembly.backends.qwen35.composition import execute

        config = parse(SIBLINGS)
        engine = native_engine()
        for mode, policy in (("sequential", "exact"), ("shared-batched", "exact"),
                             ("shared-batched", "candidate")):
            inputs, encodes = [], []

            def observe(module, args, output):
                inputs.append(args[0].tolist())
                return output.roll(len(inputs), dims=-1)

            def encode(text):
                encodes.append(text)
                self.assertEqual(encodes, ["request"])
                hooks.append(engine.body.embed_tokens.register_forward_hook(observe))
                # Removing the override during encode must still preserve source order.
                del engine.encode
                return [3, 5, 7]

            hooks = []
            engine.encode = encode
            try:
                result = execute(config, engine, "request", execution=mode, batch_policy=policy)
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertEqual(result["execution"]["actual"], "sequential")
            self.assertEqual(inputs[0], [[3, 5, 7]])
            self.assertEqual(len(inputs), 5)
            self.assertEqual(encodes, ["request"])
            if mode == "sequential":
                expected = result["generations"], inputs
            else:
                self.assertEqual((result["generations"], inputs), expected)

    def test_override_mode_sees_exactly_the_serial_operations(self):
        from torch.overrides import TorchFunctionMode
        from residual_assembly.backends.qwen35.composition import execute

        class Observe(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                visits.append(func)
                return func(*args, **(kwargs or {}))

        engine = native_engine()
        config = parse(SIBLINGS)
        for mode in ("sequential", "shared-batched"):
            visits = []
            with Observe():
                result = execute(config, engine, "357", execution=mode)
            self.assertEqual(result["execution"]["actual"], "sequential")
            if mode == "sequential":
                expected = visits
            else:
                self.assertEqual(visits, expected)

    def test_tokenizer_callback_changes_model_during_native_encode(self):
        from tokenizers.pre_tokenizers import PreTokenizer
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        config = parse(SIBLINGS)
        for mode in ("sequential", "shared-batched"):
            encodes, embeddings, hooks = [], [], []

            def observe(module, args, output):
                embeddings.append(args[0].tolist())
                return output.roll(len(embeddings), dims=-1)

            class RequestTokenizer:
                def pre_tokenize(self, pretok):
                    encodes.append(True)
                    hooks.append(engine.body.embed_tokens.register_forward_hook(observe))

            # The public tokenizer and Engine.encode still have their native types.
            engine.tok.backend_tokenizer.pre_tokenizer = PreTokenizer.custom(RequestTokenizer())
            try:
                result = execute(config, engine, "357", execution=mode)
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertEqual(result["execution"]["actual"], "sequential")
            self.assertEqual(encodes, [True])
            self.assertEqual(len(embeddings), 5)
            if mode == "sequential":
                expected = result["generations"], embeddings
            else:
                self.assertIn("hooks", result["execution"]["fallbacks"][0])
                self.assertEqual((result["generations"], embeddings), expected)

    def test_known_eos_failure_skips_later_work(self):
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        config = parse("""target qwen.compose
generate first from input.tokens for 2:
    capture final_norm at decision 1 as missing
    emit tokens as initial
generate later from input.tokens + input.tokens for 8:
    emit tokens as tail""")
        reference = execute(config, engine, "357")
        engine.tok.eos_token_id = reference["generations"][0]["tokens"][0]
        for mode, policy in (("sequential", "exact"), ("batched", "exact"),
                             ("shared-batched", "exact"), ("shared-batched", "candidate")):
            body_calls = []

            def observer(frame, event, arg):
                if (event == "call" and frame.f_code.co_name == "forward"
                        and frame.f_locals.get("self") is engine.body):
                    body_calls.append(frame.f_locals["input_ids"].tolist())

            previous = sys.getprofile()
            try:
                sys.setprofile(observer)
                with self.assertRaisesRegex(ValueError, "first reached EOS before"):
                    execute(config, engine, "357", execution=mode, batch_policy=policy)
            finally:
                sys.setprofile(previous)
            self.assertEqual(body_calls, [[[3, 5, 7]]])

    def test_custom_ids_retain_serial_embedding_errors(self):
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        config = parse(SIBLINGS)
        for ids in ([3.75, 5.0, 7.0], [True, False]):
            for mode in ("sequential", "batched", "shared-batched"):
                with patch.object(engine, "encode", return_value=ids) as encode, self.assertRaises(RuntimeError) as error:
                    execute(config, engine, "request", execution=mode)
                encode.assert_called_once_with("request")
                if mode == "sequential":
                    expected = str(error.exception)
                else:
                    self.assertEqual(str(error.exception), expected)

    def test_live_lanes_compact_cache_and_preserve_unequal_budgets(self):
        import torch
        from residual_assembly.backends.qwen35.composition_batch import Work, _run_group
        from residual_assembly.backends.qwen35.composition_lanes import Lane

        class Cache:
            def __init__(self, previous):
                self.previous = previous

            def reorder_cache(self, indices):
                self.previous = self.previous.index_select(0, indices)

        class Body:
            config = SimpleNamespace(num_hidden_layers=32, hidden_size=1, max_position_embeddings=100)

            def __call__(self, *, input_ids, past_key_values, use_cache):
                previous = input_ids.sum(dim=1)
                if past_key_values:
                    previous = previous + past_key_values.previous
                return SimpleNamespace(last_hidden_state=previous.view(-1, 1, 1).bfloat16(),
                                       past_key_values=Cache(previous))

        class Head:
            weight = torch.zeros(64, 1, dtype=torch.bfloat16)

            def __call__(self, rows):
                return torch.nn.functional.one_hot(rows[:, 0].long() % 64, 64).bfloat16()

        engine = SimpleNamespace(model=object(), body=Body(), head=Head(), tok=SimpleNamespace(eos_token_id=3))
        lanes = []
        for token, limit in ((3, 3), (2, 2), (5, 3)):
            call = dict(name=f"lane{token}", prompt=["s"], limit=limit, bindings=[dict(op="emit", name="out")])
            lanes.append(Lane.resolve(engine, call, {"s": ("p", torch.tensor([token]))}))
        work = Work(engine, "batched", "candidate")
        _run_group(work, lanes, {}, shared=False)
        runs = [lane.render(3) for lane in lanes]
        self.assertEqual([run["tokens"] for run in runs], [[3], [2, 4], [5, 10, 20]])
        self.assertEqual([run["stop"] for run in runs], ["EOS", "budget", "budget"])
        self.assertEqual(work.groups[0]["body_batch_widths"], [3, 2, 1])

    def test_fp16_requires_explicit_cuda(self):
        import torch
        from residual_assembly.backends.qwen35.composition_batch import execute_scheduled

        engine = SimpleNamespace(head=SimpleNamespace(weight=torch.empty(1)))
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            execute_scheduled(parse(SIBLINGS), engine, "x", waves=WAVES, mode="shared", precision="fp16")
        with self.assertRaisesRegex(ValueError, "precision"):
            execute_scheduled(parse(SIBLINGS), engine, "x", waves=WAVES, mode="shared", precision="other")


@unittest.skipUnless(EXTRAS and os.environ.get("RA_COMPOSE_CHECKPOINT"), "set RA_COMPOSE_CHECKPOINT for live 4B")
class FrozenComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from residual_assembly.backends.qwen35.engine import Engine
        cls.engine = Engine(os.environ["RA_COMPOSE_CHECKPOINT"])

    def run_pair(self, config, mode, waves=WAVES, policy="exact"):
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.composition_batch import execute_scheduled

        prompt = "The capital of France is"
        serial = execute(config, self.engine, prompt)
        serial.pop("execution", None)
        scheduled = execute_scheduled(config, self.engine, prompt, waves=waves, mode=mode, batch_policy=policy)
        work = scheduled.pop("execution")
        self.assertEqual(scheduled, serial)
        json.dumps(work, allow_nan=False)
        return scheduled["generations"], work

    def test_shared_and_batched_divergent_branches(self):
        import torch

        state = torch.get_rng_state().clone()
        for mode, policy, body_batches, forks in (
            ("shared", "exact", 0, 1), ("batched", "candidate", 2, 0), ("shared", "candidate", 1, 2),
        ):
            runs, work = self.run_pair(parse(SIBLINGS), mode, policy=policy)
            self.assertNotEqual(runs[1]["tokens"][0], runs[2]["tokens"][0])
            self.assertEqual(runs[2]["captures"][0]["sha256"], runs[0]["captures"][0]["sha256"])
            self.assertEqual(work["counters"]["batched_body_forwards"], body_batches)
            self.assertEqual(work["counters"]["cache_forks"], forks)
            self.assertEqual(work["counters"]["verification_body_forwards"], 0)
            self.assertEqual(work["counters"]["resident_token_edges"], 2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_examples_scheduled_and_source_order(self):
        for file, attention_edges in (("handoff.ra", 0), ("attention-read.ra", 1)):
            _, work = self.run_pair(compile_program(EXAMPLES / file), "shared", [[0], [1]])
            self.assertFalse(work["fallbacks"])
            self.assertEqual(work["counters"]["resident_attention_edges"], attention_edges)
            self.assertEqual(work["counters"]["batched_body_forwards"], 0)
        from residual_assembly.backends.qwen35.composition_batch import execute_scheduled
        with self.assertRaisesRegex(ValueError, "nonempty"):
            execute_scheduled(parse(SIBLINGS), self.engine, "", waves=WAVES, mode="shared")

    def test_early_eos_and_declared_binding(self):
        from residual_assembly.backends.qwen35.composition_batch import execute_scheduled

        # The native continuation on this pinned checkpoint emits period (ID 13).
        eos_token = self.engine.tok.eos_token
        self.addCleanup(setattr, self.engine.tok, "eos_token", eos_token)
        self.engine.tok.eos_token_id = 13
        runs, work = self.run_pair(parse(SIBLINGS), "shared")
        self.assertEqual(runs[1]["stop"], "EOS")
        self.assertEqual(runs[2]["stop"], "budget")
        self.assertEqual(work["groups"][1]["body_batch_widths"], [1, 1])
        unreachable = SIBLINGS.replace("as native", "as native\n    capture final_norm at decision 1 as never")
        with self.assertRaisesRegex(ValueError, "continuation reached EOS before"):
            execute_scheduled(parse(unreachable), self.engine, "The capital of France is",
                              waves=WAVES, mode="shared")


@unittest.skipUnless(EXTRAS and os.environ.get("RA_COMPOSE_CUDA_CHECKPOINT"),
                     "set RA_COMPOSE_CUDA_CHECKPOINT for CUDA FP16 conformance")
class FrozenCudaComposeTests(unittest.TestCase):
    def test_matched_fp16_and_device_edges(self):
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.engine import Engine

        engine = Engine(os.environ["RA_COMPOSE_CUDA_CHECKPOINT"], device="cuda", precision="fp16")
        config, text = parse(SIBLINGS), "The capital of France is"
        serial = execute(config, engine, text, precision="fp16")
        for mode in ("batched", "shared-batched"):
            output = execute(config, engine, text, precision="fp16", execution=mode, batch_policy="candidate")
            self.assertEqual(output["generations"], serial["generations"])
            work = output["execution"]
            self.assertFalse(work["fallbacks"])
            self.assertEqual(work["counters"]["cuda_token_edges"], 2)
            self.assertEqual(work["counters"]["cuda_residual_edges"], 1)
            self.assertGreater(work["counters"]["batched_body_forwards"], 0)
