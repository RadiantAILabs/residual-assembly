"""Typed attention reads and coordinate checks for the eager Qwen binding."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.composition_plan import parse


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/composition/attention-read.ra"
QWEN = all(importlib.util.find_spec(module) for module in ("torch", "transformers"))


class PlanTests(unittest.TestCase):
    def test_compiled_attention_binding(self):
        config = compile_program(EXAMPLE)
        plan = build_plan(config)
        first, next_call = config["generations"]
        capture = first["bindings"][1]
        self.assertEqual(capture, dict(op="capture_attention", block=27, head=1, decision=1, name="focus"))
        self.assertEqual(next_call["prompt"], ["pieces", dict(op="prompt_argmax", name="focus")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.tqc"
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path), config)
            for key, value in (("head", True), ("block", 2), ("decision", -1)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    plan["operands"]["generations"][0]["bindings"][1] = {**capture, key: value}
                    path.write_text(json.dumps(plan))
                    load_plan(path)

    def test_invalid_sites_reads_and_names(self):
        source = EXAMPLE.read_text()
        for old, new, message in (
            ("head[1]", "head[16]", "full-attention"), ("block[27]", "block[26]", "full-attention"),
            ("decision 1", "decision 2", "budget"), ("as focus", "as pieces", "Duplicate name"),
            ("prompt_argmax(focus)", "focus", "expected tokens"),
            ("prompt_argmax(focus)", "prompt_argmax(answer)", "forward reference"),
            ("prompt_argmax(focus)", "prompt_argmax(pieces)", "expected attention"),
            ("prompt_argmax(focus)", "prompt_argmax(input.tokens)", "expected attention"),
            ("input.tokens for 2", "prompt_argmax(focus) for 2", "forward reference"),
            ("as answer", "as answer\n    replace final_norm at decision 0 from focus", "expected final_norm"),
        ):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                parse(source.replace(old, new))
        config = parse(source)
        config["generations"][1]["prompt"][1]["op"] = "sum"
        with self.assertRaisesRegex(ValueError, "prompt_argmax"):
            build_plan(config)


@unittest.skipUnless(QWEN, "requires Qwen extras")
class CaptureTests(unittest.TestCase):
    def engine(self):
        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        types = ["linear_attention"] * 3 + ["full_attention"]
        config = Qwen3_5TextConfig(attn_implementation="eager", vocab_size=32, hidden_size=32,
                                   intermediate_size=32, head_dim=8, num_hidden_layers=8,
                                   layer_types=types * 2, num_attention_heads=16, num_key_value_heads=4,
                                   linear_key_head_dim=8, linear_value_head_dim=8,
                                   linear_num_key_heads=2, linear_num_value_heads=4)
        body = Qwen3_5TextModel(config).to(torch.bfloat16).eval()
        head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(torch.bfloat16).eval()
        return SimpleNamespace(body=body, model=body, head=head, tok=SimpleNamespace(eos_token_id=-1))

    def test_selected_module_matches_transformers_attentions_with_cache_and_mask(self):
        import torch
        from residual_assembly.backends.qwen35.composition_attention import capture_heads
        from residual_assembly.backends.qwen35.operators.operator_hooks import digest

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(19)
            engine = self.engine()
            body, config = engine.body, engine.body.config
            cache = None
            prompt = [11, 4, 25]
            table = {}
            for step, previous in enumerate(([], [9])):
                ids = prompt + previous
                sites = [dict(name=f"b{b}h{h}s{step}", block=b, head=h, decision=step)
                         for b, h in ((3, 1), (7, 1), (7, 15))]
                with capture_heads(engine, sites, "producer", prompt, previous, table):
                    out = body(input_ids=torch.tensor([previous or prompt]), past_key_values=cache,
                               attention_mask=torch.tensor([[1, 0, 1] + [1] * step]),
                               use_cache=True, output_attentions=True)
                cache = out.past_key_values
                self.assertEqual(len(out.attentions), 2)
                digests = []
                for site in sites:
                    ordinal = config.layer_types[:site["block"]].count("full_attention")
                    expected = out.attentions[ordinal][0, site["head"], -1]
                    self.assertEqual(float(expected[1]), 0)
                    index = max((0, 2), key=lambda pos: float(expected[pos]))
                    artifact = table[site["name"]]
                    self.assertEqual(artifact.origin["weights_sha256"], digest(expected))
                    self.assertEqual(artifact.origin["source_ids"], ids)
                    self.assertEqual(artifact.origin["masked_positions"], [1])
                    self.assertEqual(artifact.origin["prediction_position"], len(ids) - 1)
                    token, read = artifact.read(engine)
                    self.assertEqual((token, read["source_position"], read["weight"]),
                                     (prompt[index], index, float(expected[index])))
                    digests.append(digest(expected))
                self.assertEqual(len(set(digests)), len(sites))

            existing_hooks = dict(body.layers[3].self_attn._forward_hooks)
            with self.assertRaisesRegex(ValueError, "did not execute"):
                with capture_heads(engine, [dict(name="missing", block=3, head=1, decision=0)],
                                   "producer", prompt, [], {}):
                    pass
            self.assertEqual(body.layers[3].self_attn._forward_hooks, existing_hooks)
            for block in (0, 27):
                with self.subTest(block=block), self.assertRaisesRegex(ValueError, "full-attention"):
                    with capture_heads(engine, [dict(name="bad", block=block, head=1, decision=0)],
                                       "producer", prompt, [], {}):
                        self.fail("Incompatible module admitted")

    def test_rebind_attention_read_with_token_and_residual_links(self):
        import torch
        from residual_assembly.backends.qwen35.composition import _generate

        source = """\
target qwen.compose
generate producer from input.tokens for 2:
    capture attention block[3].head[1] at decision 0 as first
    capture attention block[7].head[15] at decision 1 as last
    capture final_norm at decision 1 as donor
    emit tokens as pieces
generate reader from pieces + prompt_argmax(first) for 1:
    replace final_norm at decision 0 from donor
    emit tokens as result
"""
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(19)
            engine = self.engine()
            prompt = [11, 4, 25, 18]
            producer, reader = parse(source)["generations"]
            streams, residuals, rows = {"input.tokens": (None, prompt)}, {}, {}
            first = _generate(engine, producer, streams, residuals, rows)
            self.assertEqual(len(first["tokens"]), 2)
            prompts = []
            for name in ("first", "last"):
                reader["prompt"][1]["name"] = name
                actual_ids = []

                def observe_inputs(module, args, kwargs):
                    actual_ids.append(kwargs["input_ids"][0].tolist())

                with engine.body.register_forward_pre_hook(observe_inputs, with_kwargs=True):
                    second = _generate(engine, reader, streams, residuals, rows)
                read = second["prompt_sources"][1]["address"]
                self.assertEqual(read["weights_sha256"], rows[name].origin["weights_sha256"])
                self.assertEqual(actual_ids, [first["tokens"] + [prompt[read["source_position"]]]])
                self.assertEqual(second["replacements"][0]["applied_sha256"], residuals["donor"].origin["sha256"])
                prompts.append(actual_ids[0])
            self.assertNotEqual(prompts[0], prompts[1])

            engine.tok.eos_token_id = first["tokens"][0]
            with self.assertRaisesRegex(ValueError, "EOS before"):
                _generate(engine, producer, streams, {}, {})

    def test_ties_exclusions_and_malformed_observations(self):
        import torch
        from residual_assembly.backends.qwen35.composition_attention import _observe

        engine = SimpleNamespace(model=SimpleNamespace(name_or_path="unit"), body=SimpleNamespace(
            config=SimpleNamespace(num_attention_heads=16)))
        # Two equal eligible prompt maxima, a masked prompt position and a larger cached key.
        weights = torch.tensor([0., .25, .25, .5], dtype=torch.bfloat16).expand(1, 16, 1, 4)
        mask = torch.tensor([float("-inf"), 0., 0., 0.]).reshape(1, 1, 1, 4)
        inputs = dict(attention_mask=mask, position_ids=torch.tensor([[3]]))

        def observe(kwargs, output, resident):
            table = {}
            ids = [6, 7, 8, 9]
            source = torch.tensor(ids[:3]) if resident else ids
            _observe(SimpleNamespace(layer_idx=3), (), kwargs, (None, output),
                     binding=dict(name="row", head=15, decision=1), engine=engine,
                     generation="p", prompt_size=3, source_ids=source, table=table,
                     cached_ids=ids[3:] if resident else ())
            return table["row"]

        address = observe(inputs, weights, False)
        token, read = address.read(engine)
        self.assertEqual((token, read["source_position"]), (7, 1))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            address.read(SimpleNamespace(model=object()))
        resident = observe(inputs, weights, True)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            resident.token_for(SimpleNamespace(model=object()))
        self.assertEqual(resident.token_for(engine).tolist(), [7])
        self.assertEqual(resident.render_capture([6, 7, 8], [9, 17]), dict(address.origin, emitted_id=17))
        self.assertEqual(resident.render_read(), read)
        # Even zero-weight eligible positions beat masked zeros and the generated key.
        blocked = torch.finfo(mask.dtype).min
        zero = torch.tensor([0., 0., 0., 1.], dtype=torch.bfloat16).expand_as(weights)
        resident = observe(dict(inputs, attention_mask=mask.clamp_min(blocked)), zero, True)
        self.assertEqual(resident.token_for(engine).tolist(), [7])
        for kwargs, output, message in (
            (inputs, None, "weights"), (inputs, weights[:, :4], "weights"),
            (inputs, weights[..., :3], "weights"), (inputs, weights.float(), "weights"),
            ({**inputs, "position_ids": torch.tensor([[0]])}, weights, "query positions"),
            ({"position_ids": inputs["position_ids"]}, weights, "Missing Qwen sequence mask"),
            ({**inputs, "attention_mask": mask.flatten()}, weights, "sequence mask"),
            ({**inputs, "attention_mask": mask.to(torch.bool)}, weights, "sequence mask"),
            ({**inputs, "attention_mask": mask - 1}, weights, "mask value"),
            ({**inputs, "attention_mask": mask.expand(1, 2, 1, 4)}, weights, "cover"),
            ({**inputs, "attention_mask": mask.flip(-1)}, weights, "masked position"),
            ({**inputs, "attention_mask": torch.full_like(mask, -torch.inf)}, weights, "All original"),
            (inputs, torch.full_like(weights, torch.nan), "probability"),
            (inputs, -weights, "probability"),
            (inputs, torch.zeros_like(weights), "normalized"),
        ):
            for resident in (False, True):
                with self.subTest(message=message, resident=resident), self.assertRaisesRegex(ValueError, message):
                    observe(kwargs, output, resident)
