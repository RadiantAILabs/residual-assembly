"""Conformance to native Transformers forward, generation and PyTorch module hooks."""

import asyncio
import os
import unittest
from collections import Counter, UserDict
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35.native_handoff import available_sites, execute, forward, native_sites


QWEN = all(find_spec(package) for package in ("torch", "transformers"))


class ForwardingTests(unittest.TestCase):
    def test_forward_uses_one_native_call_with_all_inputs(self):
        model = Mock()
        inputs = UserDict(inputs_embeds=object(), attention_mask=object(), model_specific_input=[object()])
        kwargs = dict(past_key_values=object(), custom_option=None, return_dict=False)
        self.assertIs(forward(model, inputs, **kwargs), model.return_value)
        model.assert_called_once_with(**inputs, **kwargs)
        for key, value in (inputs | kwargs).items():
            self.assertIs(model.call_args.kwargs[key], value)

        model.reset_mock()
        forward(model, inputs["inputs_embeds"], **kwargs)
        model.assert_called_once_with(inputs["inputs_embeds"], **kwargs)
        model.reset_mock()
        forward(model, None, **kwargs)
        model.assert_called_once_with(**kwargs)

        model.reset_mock()
        with self.assertRaisesRegex(TypeError, "attention_mask"):
            forward(model, inputs, attention_mask=None)
        model.assert_not_called()
        model.side_effect = RuntimeError("native forward failure")
        with self.assertRaises(RuntimeError) as raised:
            forward(model, inputs)
        self.assertIs(raised.exception, model.side_effect)

    def test_exact_arguments_and_return_object(self):
        model = Mock()
        inputs = UserDict(input_ids=object(), attention_mask=object())
        kwargs = dict(generation_config=object(), logits_processor=[object()], stopping_criteria=[object()],
                      streamer=object(), past_key_values=object(), use_cache=False, custom_option=None)
        self.assertIs(execute(model, inputs, **kwargs), model.generate.return_value)
        model.generate.assert_called_once_with(**inputs, **kwargs)
        for name, value in kwargs.items():
            self.assertIs(model.generate.call_args.kwargs[name], value)

        model.generate.reset_mock()
        execute(model, inputs["input_ids"])
        model.generate.assert_called_once_with(inputs["input_ids"])
        model.generate.reset_mock()
        execute(model, None)
        model.generate.assert_called_once_with()

    def test_duplicate_operands_and_native_exception(self):
        model = Mock()
        with self.assertRaisesRegex(TypeError, "input_ids"):
            execute(model, {"input_ids": 0}, input_ids=1)
        model.generate.assert_not_called()
        error = RuntimeError("native generation failure")
        model.generate.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            execute(model, {})
        self.assertIs(raised.exception, error)


def check_block_edit(case, model):
    """Negating the last block sends the original minimum logit to greedy argmax."""
    import torch

    ids = torch.tensor([[5, 7, 11]], device=model.device)
    kwargs = dict(attention_mask=torch.ones_like(ids), use_cache=True, max_new_tokens=2, do_sample=False,
                  min_new_tokens=2, pad_token_id=0, return_dict_in_generate=True, output_logits=True)
    reference = model.generate(input_ids=ids, **kwargs)
    config = model.config.get_text_config()
    names = available_sites(model)
    expected = {"embeddings", "final_norm", "logits", "token_boundary"}
    for i, kind in enumerate(config.layer_types):
        expected.update((f"block[{i}]", f"block[{i}].{kind}", f"block[{i}].mlp"))
    case.assertCountEqual(names, expected)
    edit_site = f"block[{config.num_hidden_layers - 1}]"
    calls = Counter()
    replacement = None
    caches = []

    def handle(name, module, args, output):
        nonlocal replacement
        calls[name] += 1
        if name == edit_site and calls[name] == 1:
            replacement = -output
            return replacement
        if name == "final_norm" and calls[name] == 1:
            case.assertIs(args[0], replacement)
        if name == "token_boundary":
            caches.append(output.past_key_values)

    hooks_before = [dict(m._forward_hooks) for m in model.modules()]
    with native_sites(model, {name: partial(handle, name) for name in names}):
        edited = execute(model, ids, **kwargs)
    case.assertEqual([dict(m._forward_hooks) for m in model.modules()], hooks_before)
    case.assertEqual(calls, dict.fromkeys(names, 2))
    case.assertIs(caches[0], caches[1])
    case.assertIs(caches[1], edited.past_key_values)
    case.assertEqual(edited.past_key_values.get_seq_length(), ids.shape[1] + 1)
    case.assertTrue(torch.equal(edited.logits[0], -reference.logits[0]))
    case.assertEqual(edited.sequences[0, -2].item(), reference.logits[0].argmin().item())
    case.assertNotEqual(edited.sequences[0, -2].item(), reference.sequences[0, -2].item())


def check_named_forward(case, model):
    import torch

    config = model.config.get_text_config()
    full = config.layer_types.index("full_attention")
    linear = config.layer_types.index("linear_attention")
    attention = f"model.layers.{full}.self_attn"
    delta = f"model.layers.{linear}.linear_attn"
    paths = [f"{attention}.{attr}" for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")]
    paths.extend(f"{delta}.{attr}" for attr in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"))
    for index in (linear, full):
        paths.extend(f"model.layers.{index}.{attr}" for attr in ("input_layernorm", "post_attention_layernorm"))

    names = available_sites(model)
    case.assertFalse(any(name.startswith("module:") for name in names))
    physical = tuple(f"module:{path}" for path, _ in model.named_modules() if path)
    case.assertEqual(available_sites(model, include_named=True), names + physical)
    seen = {}

    def observe(path, module, args, output):
        case.assertIs(module, model.get_submodule(path))
        case.assertNotIn(path, seen)
        seen[path] = output

    inputs = UserDict(input_ids=torch.tensor([[5, 7, 11]], device=model.device))
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    kwargs = dict(use_cache=False, output_hidden_states=True, output_attentions=True)
    handlers = {f"module:{path}": partial(observe, path) for path in paths}
    boundaries = []
    handlers["token_boundary"] = lambda m, args, output: boundaries.append(output)
    with torch.no_grad():
        expected = model(**inputs, **kwargs)
        with native_sites(model, handlers):
            actual = forward(model, inputs, **kwargs)
    case.assertEqual(len(boundaries), 1)
    case.assertIs(actual, boundaries[0])
    case.assertIs(type(actual), type(expected))
    case.assertEqual(actual.keys(), expected.keys())
    case.assertEqual(len(actual.hidden_states), config.num_hidden_layers + 1)
    case.assertEqual(len(actual.attentions), config.layer_types.count("full_attention"))
    for key in ("logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    case.assertEqual(set(seen), set(paths))
    case.assertEqual(seen[f"{attention}.q_proj"].shape[-1], 2 * config.num_attention_heads * config.head_dim)
    qkv_width = 2 * config.linear_num_key_heads * config.linear_key_head_dim
    qkv_width += config.linear_num_value_heads * config.linear_value_head_dim
    case.assertEqual(seen[f"{delta}.in_proj_qkv"].shape[-1], qkv_width)

    # Full attention returns the whole o_proj replacement alongside the native attention weights.
    replacements = []

    def zero_projection(module, args, output):
        replacements.append(torch.zeros_like(output))
        return replacements[-1]

    def check_attention(module, args, output):
        case.assertIs(output[0], replacements[-1])

    with torch.no_grad(), native_sites(model, {
        f"module:{attention}.o_proj": zero_projection,
        f"block[{full}].full_attention": check_attention,
    }):
        edited = forward(model, inputs, **kwargs)
    case.assertEqual(len(replacements), 1)
    case.assertFalse(torch.equal(edited.logits, expected.logits))


@unittest.skipUnless(QWEN, "requires Qwen extras")
class NativeQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            config = Qwen3_5TextConfig(vocab_size=41, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                                       head_dim=16, num_attention_heads=2, num_key_value_heads=1,
                                       linear_key_head_dim=8, linear_value_head_dim=8,
                                       linear_num_key_heads=2, linear_num_value_heads=2,
                                       eos_token_id=None, pad_token_id=0, attn_implementation="eager")
            cls.model = Qwen3_5ForCausalLM(config).to(torch.bfloat16).eval()
        cls.ids = torch.tensor([[5, 7, 11]])

    def test_all_sites_and_local_edit(self):
        check_block_edit(self, self.model)

    def test_named_projections_norms_and_forward_intermediates(self):
        check_named_forward(self, self.model)

    def test_forward_gradients_through_named_projection(self):
        import torch

        projection = self.model.model.layers[1].self_attn.q_proj
        site = "module:model.layers.1.self_attn.q_proj"
        embeddings = self.model.get_input_embeddings()(self.ids).detach().requires_grad_()
        inputs = dict(inputs_embeds=embeddings, labels=self.ids, use_cache=False)
        self.addCleanup(self.model.train, self.model.training)
        self.model.train()

        def scale(module, args, output):
            self.assertTrue(module.training)
            return output * 0.5

        with projection.register_forward_hook(scale):
            reference = self.model(**inputs, return_dict=False)
            expected = torch.autograd.grad(reference[0], (embeddings, projection.weight))
        with native_sites(self.model, {site: scale}):
            result = forward(self.model, inputs, return_dict=False)
        self.assertIsInstance(result, tuple)
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
        gradients = torch.autograd.grad(result[0], (embeddings, projection.weight))
        for value in gradients:
            self.assertTrue(value.isfinite().all())
            self.assertGreater(value.count_nonzero().item(), 0)
        torch.testing.assert_close(gradients, expected, atol=0, rtol=0)

    def test_forward_mutates_supplied_hybrid_cache(self):
        import torch
        from transformers import DynamicCache
        from residual_assembly.backends.qwen35.cache_trace import tensors

        cache = DynamicCache(config=self.model.config)
        reference_cache = DynamicCache(config=self.model.config)
        fields = {"layer.0.conv_states.0", "layer.0.recurrent_states.0", "layer.1.keys", "layer.1.values"}
        with torch.no_grad():
            for ids, length in ((self.ids[:, :-1], 2), (self.ids[:, -1:], 3)):
                inputs = dict(input_ids=ids, attention_mask=torch.ones((1, length), dtype=torch.long))
                reference = self.model(**inputs, past_key_values=reference_cache, use_cache=True)
                result = forward(self.model, dict(inputs, past_key_values=cache), use_cache=True)
                self.assertIs(result.past_key_values, cache)
                self.assertEqual(cache.get_seq_length(), length)
                state = tensors(cache)
                self.assertEqual(state.keys(), fields)
                torch.testing.assert_close(state, tensors(reference_cache), rtol=0, atol=0)
                torch.testing.assert_close(result.logits, reference.logits, rtol=0, atol=0)

    def test_stale_or_inexact_paths_and_forward_failure_cleanup(self):
        attn = self.model.model.layers[1].self_attn
        prefix = "module:model.layers.1.self_attn."
        site = prefix + "q_proj"
        self.assertIn(site, available_sites(self.model, include_named=True))
        observer = Mock(return_value=None)
        with attn.k_proj.register_forward_hook(observer):
            before = dict(attn.k_proj._forward_hooks)
            with patch.object(attn, "q_proj", None):
                for bad in (site, prefix + "k_proj.weight", prefix + "k_proj.head[0]",
                            "model.layers.1.self_attn.k_proj", "module:model.layers.*.self_attn.k_proj",
                            "module:model.layers.0.linear_attn.v_proj"):
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        with native_sites(self.model, {prefix + "k_proj": observer, bad: observer}):
                            self.fail("scope entered with an unavailable path")
                    self.assertEqual(dict(attn.k_proj._forward_hooks), before)
            failure = RuntimeError("projection hook failed")
            with self.assertRaises(RuntimeError) as raised:
                with native_sites(self.model, {prefix + "k_proj": Mock(side_effect=failure)}):
                    forward(self.model, self.ids)
            self.assertIs(raised.exception, failure)
            self.assertEqual(dict(attn.k_proj._forward_hooks), before)
            observer.assert_called_once()

            # An invalid training label fails in the native loss, after the projection ran.
            scoped = Mock(return_value=None)
            bad_labels = self.ids.new_full(self.ids.shape, self.model.config.vocab_size)
            with self.assertRaises(IndexError):
                with native_sites(self.model, {prefix + "k_proj": scoped}):
                    forward(self.model, self.ids, labels=bad_labels, use_cache=False)
            scoped.assert_called_once()
            self.assertEqual(dict(attn.k_proj._forward_hooks), before)

    def test_sampled_generation_native_processors_stopping_cache_and_rng(self):
        import torch
        from transformers import GenerationConfig
        from residual_assembly.backends.qwen35.cache_trace import tensors

        config = GenerationConfig(do_sample=True, temperature=0.8, max_new_tokens=8, pad_token_id=0,
                                  return_dict_in_generate=True, output_scores=True, output_logits=True,
                                  output_attentions=True, use_cache=True)

        def ban_zero(input_ids, scores):
            scores[:, 0] = -torch.inf
            return scores

        def stop(input_ids, scores):
            return input_ids.shape[1] == self.ids.shape[1] + 3

        kwargs = dict(generation_config=config, attention_mask=torch.ones_like(self.ids),
                      logits_processor=[ban_zero], stopping_criteria=[stop])
        outputs = []
        attn = []
        logits = []

        def boundary(module, args, output):
            self.assertIs(output.logits, logits[-1])
            self.assertIs(output.attentions[0], attn[-1][1])
            self.assertEqual(output.logits.dtype, torch.bfloat16)
            outputs.append(output)

        handlers = dict.fromkeys(available_sites(self.model), lambda m, args, out: out)
        handlers.update({
            "logits": lambda m, args, out: logits.append(out),
            "block[1].full_attention": lambda m, args, out: attn.append(out),
            "token_boundary": boundary,
        })
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            reference = self.model.generate(self.ids, **kwargs)
            expected_rng = torch.get_rng_state()
            torch.manual_seed(43)
            with native_sites(self.model, handlers):
                result = execute(self.model, self.ids, **kwargs)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

        self.assertIs(type(result), type(reference))
        self.assertEqual(len(outputs), 3)
        self.assertIs(result.past_key_values, outputs[-1].past_key_values)
        self.assertTrue(torch.equal(result.sequences, reference.sequences))
        self.assertTrue(all(scores[0, 0].isneginf() for scores in result.scores))
        for actual, expected in zip(result.logits + result.scores, reference.logits + reference.scores, strict=True):
            self.assertTrue(torch.equal(actual, expected))
        actual_cache, expected_cache = tensors(result.past_key_values), tensors(reference.past_key_values)
        self.assertEqual(actual_cache.keys(), expected_cache.keys())
        for name, actual in actual_cache.items():
            torch.testing.assert_close(actual, expected_cache[name], rtol=0, atol=0)

    def test_structured_replacement_carries_selected_cache(self):
        import torch

        # Both prefixes have the same length. The next native forward must
        # consume the donor cache and just the token selected for the recipient.
        with torch.no_grad():
            donor = self.model(self.ids.flip(1), use_cache=True).past_key_values
        calls = []

        def redirect(module, args, output):
            if not calls:
                calls.append(output.past_key_values)
                return replace(output, past_key_values=donor)
            self.assertIs(output.past_key_values, donor)

        consumed = []

        def record_inputs(module, args, kwargs):
            consumed.append((kwargs["input_ids"], kwargs["past_key_values"]))

        with self.model.register_forward_pre_hook(record_inputs, with_kwargs=True):
            with native_sites(self.model, {"token_boundary": redirect}):
                result = execute(self.model, self.ids, max_new_tokens=2, do_sample=False, return_dict_in_generate=True)
        self.assertEqual(len(consumed), 2)
        self.assertIsNot(calls[0], donor)
        self.assertIs(consumed[1][1], donor)
        self.assertTrue(torch.equal(consumed[1][0], result.sequences[:, -2:-1]))
        self.assertIs(result.past_key_values, donor)

    def test_resume_generation_with_returned_cache(self):
        import torch

        kwargs = dict(do_sample=False, return_dict_in_generate=True, use_cache=True)
        full = self.model.generate(self.ids, max_new_tokens=3, **kwargs)
        first = execute(self.model, self.ids, max_new_tokens=1, **kwargs)
        inputs = dict(input_ids=first.sequences, attention_mask=torch.ones_like(first.sequences),
                      past_key_values=first.past_key_values)
        consumed = []
        with native_sites(self.model, {"embeddings": lambda m, args, out: consumed.append(args[0])}):
            rest = execute(self.model, inputs, max_new_tokens=2, **kwargs)
        self.assertTrue(torch.equal(rest.sequences, full.sequences))
        self.assertIs(rest.past_key_values, first.past_key_values)
        self.assertEqual([ids.shape[1] for ids in consumed], [1, 1])
        self.assertTrue(torch.equal(torch.cat(consumed, dim=1), full.sequences[:, -3:-1]))

    def test_cleanup_after_invalid_site_or_handler_or_forward_error(self):
        def existing(module, args, output):
            return None

        def fail(module, args, output):
            raise RuntimeError("handler failed")

        with self.model.model.embed_tokens.register_forward_hook(existing):
            before = [dict(m._forward_hooks) for m in self.model.modules()]
            for handlers, error in (({"embeddings": existing, "block[0].full_attention": existing}, ValueError),
                                    ({"embeddings": existing, "logits": -1}, TypeError),
                                    ({"embeddings": existing, "logits": fail}, RuntimeError)):
                with self.subTest(handlers=handlers), self.assertRaises(error):
                    with native_sites(self.model, handlers):
                        execute(self.model, self.ids, max_new_tokens=1)
                self.assertEqual([dict(m._forward_hooks) for m in self.model.modules()], before)

    def test_nested_and_overlapping_scopes_on_one_model(self):
        import torch

        head = self.model.get_output_embeddings()
        x = head.weight.new_zeros(1, head.in_features)

        def add_one(module, args, output):
            return output + 1

        def triple(module, args, output):
            return output * 3

        async def run():
            outer_ready, inner_ready = asyncio.Event(), asyncio.Event()

            async def first():
                with native_sites(self.model, {"logits": add_one}):
                    outer_ready.set()
                    await inner_ready.wait()
                    with native_sites(self.model, {"logits": triple}):
                        self.assertTrue((head(x) == 3).all())
                    self.assertTrue((head(x) == 1).all())

            async def second():
                await outer_ready.wait()
                self.assertTrue((head(x) == 0).all())
                with native_sites(self.model, {"logits": lambda m, args, out: out + 5}):
                    inner_ready.set()
                    await asyncio.sleep(0)
                    self.assertTrue((head(x) == 5).all())

            await asyncio.gather(first(), second())

        with torch.inference_mode():
            asyncio.run(run())
            self.assertTrue((head(x) == 0).all())


@unittest.skipUnless(os.getenv("RA_NATIVE_HANDOFF_CHECKPOINT"), "set RA_NATIVE_HANDOFF_CHECKPOINT for live Qwen")
class CheckpointTests(unittest.TestCase):
    def test_all_physical_sites_and_native_decode(self):
        from residual_assembly.backends.qwen35.engine import Engine

        model = Engine(os.environ["RA_NATIVE_HANDOFF_CHECKPOINT"], configure_threads=False).model
        check_block_edit(self, model)
        check_named_forward(self, model)
