"""Language, dispatch and in-process ownership at stock generation boundaries."""

import io
import json
import sys
import unittest
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.composition_plan import parse
from residual_assembly.runtime import native_program, qexec


EXAMPLES = Path(__file__).resolve().parents[1] / "examples/native"
HANDOFF = "residual_assembly.backends.qwen35.native_handoff"
ENGINE = "residual_assembly.backends.qwen35.engine"
EXTRAS = all(find_spec(p) is not None for p in ("torch", "transformers"))
ROUND_TRIP = """\
target qwen.compose
native generate draft from input.native for 4:
    option return_dict_in_generate = true
    emit tokens as sampled
    emit output as raw
    emit cache as state
project resumed = resume(input.request, input.native, sampled, raw, state) as native_inputs
native generate finish from resumed for native:
    emit output as answer
"""
RESUME = """\
target qwen.compose
native generate draft from input.native for 2:
    option return_dict_in_generate = true
    emit output as raw
resume next_input from input.native after raw
native generate finish from next_input for 2:
    emit output as answer
"""
FORWARD = """\
target qwen.compose
native forward first from input.native:
    emit output as raw
project middle = pick(raw) as artifact
project prepared = wrap(middle) as native_inputs
native forward last from prepared:
    emit output as answer
    emit cache as kv
"""


class PlanTests(unittest.TestCase):
    def test_new_operations_check_the_owner_and_exact_source(self):
        plan = build_plan(parse(FORWARD))
        self.assertEqual([s["owner"] for s in plan["schedule"]], ["model.__call__", "host", "host", "model.__call__"])
        self.assertEqual(plan["artifact_types"]["raw"], "forward_output")
        self.assertEqual(plan["artifact_types"]["middle"], "artifact")
        self.assertEqual(build_plan(parse(RESUME))["artifact_types"]["next_input"], "resumed_inputs")
        for src in (FORWARD.replace("emit cache as kv", "emit tokens as ids"),
                    FORWARD.replace("from prepared:", "from middle:"),
                    FORWARD.replace("from prepared:", "from prepared for 1:"),
                    FORWARD.replace("emit output as raw", "option max_new_tokens = 1\n    emit output as raw"),
                    RESUME.replace("from input.native after", "from input.tokens after"),
                    RESUME.replace("from input.native after", "from alternate after").replace(
                        "resume next_input", "project alternate = identity(input.native) as native_inputs\nresume next_input"),
                    RESUME.replace("after raw", "after draft"),
                    RESUME.replace("native generate finish from next_input for 2:", "native forward finish from next_input:"),
                    FORWARD + "resume invalid from input.native after raw"):
            with self.subTest(src=src), self.assertRaises(ValueError):
                parse(src)

    def test_duplicate_names_in_raw_operands_fail_before_execution(self):
        model, project = Mock(), Mock()
        for src, index, change in ((FORWARD, 0, {"exports": {"output": "first"}}),
                                   (FORWARD, 1, {"name": "raw"}), (FORWARD, 3, {"name": "prepared"}),
                                   (FORWARD, 3, {"exports": {"output": "x", "cache": "x"}}),
                                   (RESUME, 1, {"name": "raw"}), (RESUME, 2, {"name": "next_input"})):
            cfg = parse(src)
            cfg["native_program"][index].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Duplicate name"):
                native_program.execute(cfg, model, {}, projections={"pick": project, "wrap": project})
        self.assertEqual(model.mock_calls, [])
        project.assert_not_called()

    def test_source_order_types_and_plan_integrity(self):
        cfg = parse(ROUND_TRIP)
        plan = build_plan(cfg)
        self.assertEqual(plan["format"], "ra.composition/3")
        self.assertEqual([(s["name"], s["owner"]) for s in plan["schedule"]],
                         [("draft", "model.generate"), ("resumed", "host"), ("finish", "model.generate")])
        self.assertEqual(plan["artifact_types"], {
            "input.native": "native_inputs", "input.tokens": "tokens", "input.request": "request",
            "sampled": "tokens", "raw": "native_output", "state": "cache", "resumed": "native_inputs",
            "answer": "native_output"})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "program.tqc"
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path), cfg)
            for key, value in (("format", "ra.composition/1"), ("format", "ra.composition/2"),
                               ("schedule", []), ("artifact_types", {})):
                path.write_text(json.dumps(dict(plan, **{key: value})))
                with self.assertRaises(ValueError):
                    load_plan(path)
            stale = deepcopy(plan)
            stale["operands"]["native_program"][0]["limit"] = True
            path.write_text(json.dumps(stale))
            with self.assertRaises(ValueError):
                load_plan(path)

    def test_invalid_edges_and_owners(self):
        cases = [
            ("from resumed", "from state"), ("from resumed", "from raw"),
            ("from resumed", "from input.native + sampled"), ("from resumed", "from input.request"),
            ("from resumed", "from prompt_argmax(raw)"),
            ("input.native for 4", "sampled for 4"), ("state) as native_inputs", "draft) as native_inputs"),
            ("state) as native_inputs", "state) as final_norm"), ("emit tokens as sampled", "emit tokens as raw"),
            ("emit tokens as sampled", "capture final_norm at decision 0 as sampled"),
            ("for 4:", "for 0:"), ("return_dict_in_generate = true", "max_new_tokens = 9"),
            ("emit cache as state", "emit cache as state\n    emit cache as alias"),
            ("emit output as answer", "with sites wrap(answer)\n    emit output as answer"),
        ]
        for a, b in cases:
            with self.subTest(change=b), self.assertRaises(ValueError):
                parse(ROUND_TRIP.replace(a, b))
        for binding in ("generate bad from state for 1:\n    emit tokens as x",
                        "generate bad from sampled for 1:\n    replace final_norm at decision 0 from raw\n"
                        "    emit tokens as x"):
            with self.assertRaises(ValueError):
                parse(ROUND_TRIP + binding)

    def test_examples_and_legacy_format(self):
        for source in EXAMPLES.glob("*.ra"):
            with self.subTest(name=source.name):
                self.assertEqual(build_plan(compile_program(source))["format"], "ra.composition/3")
        legacy = compile_program(EXAMPLES.parent / "composition/handoff.ra")
        self.assertEqual(build_plan(legacy)["format"], "ra.composition/2")

    def test_json_option_quoting(self):
        src = "target qwen.compose\nnative generate g from input.native for native:\n"
        cfg = parse(src + '    option stop_strings = ["a#b"]  # stop marker\n    emit output as raw')
        self.assertEqual(cfg["native_program"][0]["options"], {"stop_strings": ["a#b"]})
        for option in ('    option test = __import__("os")', "    option do_sample = false extra",
                       "    option temperature = NaN"):
            with self.assertRaises(ValueError):
                parse(src + option + "\n    emit output as raw")


class Ids(list):
    """A token matrix for inspecting handoffs on a compiler-only installation."""

    def new_tensor(self, rows):
        return Ids(rows)


class Inputs(dict):
    def to(self, device):
        return self


class DispatchTests(unittest.TestCase):
    def setUp(self):
        # Isolate the frontend/driver contract. The optional integration tests
        # below execute with the installed driver and Qwen dependencies.
        self.driver = ModuleType(HANDOFF)

        def forward(model, inputs, *, generation_config=None, **kwargs):
            if generation_config is not None:
                kwargs["generation_config"] = generation_config
            return model.generate(**inputs, **kwargs)

        self.driver.execute = Mock(side_effect=forward)
        self.driver.forward = Mock(side_effect=lambda model, inputs, **kwargs: model(**inputs, **kwargs))
        installed = patch.dict(sys.modules, {HANDOFF: self.driver})
        installed.start()
        self.addCleanup(installed.stop)

    def test_forward_kwargs_and_opaque_artifacts_keep_identity(self):
        cfg = parse(FORWARD)
        mask, option, cache = object(), object(), object()
        inputs = {"attention_mask": mask}
        for opaque in (object(), None, False, {"non-token": mask}, [False, -2]):
            model = Mock(side_effect=[(opaque,), SimpleNamespace(past_key_values=cache, extra=opaque)])
            def wrap(value):
                self.assertIs(value, opaque)
                return {"custom_input": value}
            result = native_program.execute(cfg, model, inputs, projections={"pick": lambda raw: raw[0], "wrap": wrap},
                                            forward_kwargs={"first": {"optional": option}})
            self.assertIs(result.artifacts["middle"], opaque)
            self.assertIs(result.artifacts["kv"], cache)
            self.assertIs(result.artifacts["answer"].extra, opaque)
            self.assertEqual(model.call_args_list[0].kwargs, {"attention_mask": mask, "optional": option})
            self.assertIs(model.call_args_list[1].kwargs["custom_input"], opaque)
            json.dumps(result.report(), allow_nan=False)
        self.driver.execute.assert_not_called()

    def test_native_registries_and_static_duplicates_fail_up_front(self):
        cfg = parse(FORWARD.replace("from prepared:", "from input.native:\n    option use_cache = true"))
        model, host = Mock(), Mock()
        for registries in ({"generation_configs": {"last": object()}}, {"generation_kwargs": {"first": {}}},
                           {"forward_kwargs": {"typo": {}}}, {"forward_kwargs": {"last": {"use_cache": False}}},
                           {"forward_kwargs": {"last": {"generation_config": object()}}},
                           {"forward_kwargs": {"last": {"attention_mask": object()}}}):
            with self.subTest(registries=registries), self.assertRaises(ValueError):
                native_program.execute(cfg, model, {"attention_mask": object()},
                                       projections={"pick": host, "wrap": host}, **registries)
        with self.assertRaisesRegex(ValueError, "native forward"):
            native_program.execute(parse(RESUME), model, {}, forward_kwargs={"draft": {}})
        model.assert_not_called()
        host.assert_not_called()

    def test_single_forward_cache_only_and_missing_cache(self):
        cfg = parse("target qwen.compose\nnative forward prefill from input.native:\n    emit cache as state")
        cache = object()
        model = Mock(side_effect=[{"past_key_values": cache}, {"past_key_values": None}])
        run = native_program.execute(cfg, model, {})
        self.assertIs(run.artifacts["state"], cache)
        self.assertNotIn("tokens", run.steps[0])
        model.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "no past_key_values"):
            native_program.execute(cfg, model, {})
        self.driver.execute.assert_not_called()

    def test_pure_native_forwards_opaque_inputs_and_output_without_ids(self):
        cfg = parse("target qwen.compose\nnative generate g from input.native for native:\n    emit output as result")
        opaque, config, logits_processor = object(), object(), object()
        inputs = {"inputs_embeds": object(), "expert_metadata": object()}
        model = SimpleNamespace(generate=Mock(return_value=opaque))
        result = native_program.execute(cfg, model, inputs, generation_configs={"g": config},
                                        generation_kwargs={"g": {"logits_processor": logits_processor}})
        model.generate.assert_called_once_with(**inputs, generation_config=config, logits_processor=logits_processor)
        self.assertIs(self.driver.execute.call_args.args[1], inputs)
        self.assertIs(result.artifacts["result"], opaque)
        json.dumps(result.report(), allow_nan=False)

    def test_resume_uses_original_request_selected_ids_output_and_cache_by_identity(self):
        inputs = {"input_ids": Ids([[13, 7]]), "attention_mask": object()}
        packet, cache, finished = object(), object(), object()
        # The second ID represents native EOS. No host strip, padding or refill.
        raw = SimpleNamespace(sequences=Ids([[13, 7, 23, 2]]), past_key_values=cache)
        model = SimpleNamespace(generate=Mock(side_effect=[raw, finished]))
        resumed = {"input_ids": Ids([[2]]), "past_key_values": cache, "attention_mask": object()}

        def resume(original, arguments, ids, output, state):
            self.assertIs(original, packet)
            self.assertIs(arguments, inputs)
            self.assertIs(output, raw)
            self.assertIs(state, cache)
            self.assertEqual(ids, [23, 2])
            return resumed

        result = native_program.execute(parse(ROUND_TRIP), model, inputs, request=packet, projections={"resume": resume})
        first, second = model.generate.call_args_list
        self.assertEqual(first.kwargs, dict(inputs, return_dict_in_generate=True, max_new_tokens=4))
        self.assertEqual(second.kwargs, resumed)
        self.assertIs(self.driver.execute.call_args.args[1], resumed)
        self.assertIs(result.artifacts["state"], cache)
        self.assertIs(result.artifacts["answer"], finished)
        self.assertEqual(result.steps[0]["tokens"], [23, 2])

    def test_native_id_concatenation_and_scope_exit(self):
        cfg = parse("""target qwen.compose
native generate first from input.native for 1:
    emit tokens as ids
native generate scoped from input.tokens + ids + ids for 2:
    with sites observe(ids)
    emit tokens as changed
native generate final from changed for 1:
    emit tokens as answer
""")
        events, handles = [], object()

        @contextmanager
        def scope(model, handlers):
            self.assertIs(handlers, handles)
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        self.driver.native_sites = scope

        def generate(input_ids, max_new_tokens):
            ids = input_ids[0]
            events.append(list(ids))
            return [ids + [sum(ids)]]

        model = SimpleNamespace(generate=generate)
        factory = Mock(return_value=handles)
        result = native_program.execute(cfg, model, {"input_ids": Ids([[3, 7]])}, site_scopes={"observe": factory})
        self.assertEqual(events, [[3, 7], "enter", [3, 7, 10, 10], "exit", [30]])
        factory.assert_called_once_with([10])
        self.assertEqual(result.artifacts["answer"], [30])
        self.driver.execute.side_effect = [Ids([[3, 7, 8]]), RuntimeError("failure")]
        with self.assertRaisesRegex(RuntimeError, "failure"):
            native_program.execute(cfg, model, {"input_ids": Ids([[3, 7]])}, site_scopes={"observe": factory})
        self.assertEqual(events[-2:], ["enter", "exit"])

    def test_bad_inputs_options_and_ambiguous_token_exports(self):
        cfg = compile_program(EXAMPLES / "stock.ra")
        model = SimpleNamespace(generate=Mock())
        for inputs, raw in (({"input_ids": [[6]]}, [[5, 1]]), ({"inputs_embeds": object()}, [[6, 1]]),
                            ({"input_ids": [[]]}, [[6, 1]]),
                            ({"input_ids": [[6], [5]]}, [[6], [5]]), ({"input_ids": [[6]]}, [[6, 1], [6, 2]]),
                            ({"input_ids": [[6]]}, [[6, False]])):
            model.generate.return_value = raw
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                native_program.execute(cfg, model, inputs)
        model.config = SimpleNamespace(is_encoder_decoder=True)
        model.generate.return_value = [[6, 1]]
        with self.assertRaisesRegex(ValueError, "encoder-decoder"):
            native_program.execute(cfg, model, {"input_ids": [[6]]})
        model.generate.reset_mock()
        cfg = parse(ROUND_TRIP)
        for options in ({"draft": {"max_length": 7}}, {"other": {}}, {"draft": {"return_dict_in_generate": True}}):
            with self.assertRaises(ValueError):
                native_program.execute(cfg, model, {}, generation_kwargs=options, projections={"resume": Mock()})
            model.generate.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Missing callable"):
            native_program.execute(cfg, model, {})
        with self.assertRaisesRegex(ValueError, "owning the same model"):
            native_program.execute(compile_program(EXAMPLES / "interleaved.ra"), model, {}, engine=Mock())
        model.generate.assert_not_called()

    def test_bad_host_return_and_unavailable_cache(self):
        cfg = parse(ROUND_TRIP)
        model = SimpleNamespace(generate=Mock(return_value=[[1, 2]]))
        with self.assertRaisesRegex(ValueError, "no past_key_values"):
            native_program.execute(cfg, model, {"input_ids": [[1]]}, projections={"resume": Mock()})
        model.generate.return_value = SimpleNamespace(sequences=[[1, 2]], past_key_values=object())
        with self.assertRaisesRegex(ValueError, "native input mapping"):
            native_program.execute(cfg, model, {"input_ids": [[1]]}, request=None, projections={"resume": lambda *a: [1]})
        cfg = parse(ROUND_TRIP.replace("as native_inputs", "as tokens"))
        with self.assertRaisesRegex(ValueError, "integer token IDs"):
            native_program.execute(cfg, model, {"input_ids": [[1]]}, request=None, projections={"resume": lambda *a: [1.5]})

    def test_ra_decoder_receives_native_ids_and_supplies_the_next_native_prompt(self):
        src = """target qwen.compose
native generate draft from input.native for 1:
    emit tokens as first
generate read from input.tokens + first for 1:
    capture attention block[3].head[1] at decision 0 as focus
    emit tokens as read_ids
native generate finish from prompt_argmax(focus) + read_ids for 2:
    emit tokens as final
"""
        model = SimpleNamespace(generate=Mock(side_effect=[[[3, 4, 9]], [[4, 12, 17]]]))
        engine = SimpleNamespace(model=model)
        module = "residual_assembly.backends.qwen35.composition"
        decoder = ModuleType(module)
        decoder._validate_binding = Mock(return_value=object())

        def ra_call(owner, call, streams, residuals, attention, *, dtype):
            self.assertIs(owner, engine)
            ids = [i for ref in call["prompt"] for i in streams[ref][1]]
            self.assertEqual(ids, [3, 4, 9])
            streams["read_ids"] = (call["name"], [ids[0] + ids[-1]])
            attention["focus"] = SimpleNamespace(read=lambda engine: (ids[1], {"source_position": 1}))
            return {"name": call["name"], "token_artifact": "read_ids", "tokens": streams["read_ids"][1]}

        decoder._generate = ra_call
        with patch.dict(sys.modules, {module: decoder, "torch": SimpleNamespace(inference_mode=nullcontext)}):
            run = native_program.execute(parse(src), model, {"input_ids": Ids([[3, 4]])}, engine=engine)
        self.assertEqual(model.generate.call_args.kwargs["input_ids"], [[4, 12]])
        self.assertEqual(run.artifacts["final"], [17])
        self.assertEqual(run.steps[-1]["addresses"], [dict(artifact="focus", prompt_position=0, source_position=1)])

    def test_cli_deployment_reads_bytes_and_combines_original_with_output(self):
        cfg = compile_program(EXAMPLES / "selection.ra")
        engine_module = ModuleType(ENGINE)
        model = SimpleNamespace(generate=Mock(side_effect=[
            SimpleNamespace(sequences=[[1, 9, 6]]), [[9, 6, 5]]]))
        engine = SimpleNamespace(model=model, tok=Mock(side_effect=AssertionError("packet was tokenized")))
        engine_module.Engine = Mock(return_value=engine)
        plugin = ModuleType("selection_service")
        data, original = bytes([255, 9]), object()

        def prepare(owner, payload):
            self.assertIs(owner, engine)
            self.assertEqual(payload, data)
            return {"input_ids": Ids([[1, payload[1]]])}, original

        def select(request, inputs, raw):
            self.assertIs(request, original)
            return {"input_ids": Ids([[inputs["input_ids"][0][1], raw.sequences[0][-1]]])}

        plugin.factory = lambda: native_program.Deployment(prepare=prepare, projections={"select_ids": select})
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {ENGINE: engine_module, plugin.__name__: plugin}):
            path, packet = Path(tmp) / "program.tqc", Path(tmp) / "packet"
            path.write_text(json.dumps(build_plan(cfg)))
            packet.write_bytes(data)
            argv = ["ra-run", str(path), "--model", "checkpoint", "--prompt-file", str(packet),
                    "--deployment", "selection_service:factory"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as trace:
                qexec.main()
        steps = json.loads(trace.getvalue())["steps"]
        self.assertEqual([step["owner"] for step in steps], ["model.generate", "host", "model.generate"])
        self.assertEqual((steps[-1]["prompt_ids"], steps[-1]["tokens"]), ([9, 6], [5]))

    def test_normal_cli_load_tokenize_and_generate(self):
        from residual_assembly.compiler.main import main as compile_cli

        engine = SimpleNamespace(tok=Mock(return_value=Inputs(input_ids=Ids([[8]]))),
                                 model=SimpleNamespace(generate=Mock(return_value=[[8, 121]])))
        engine_module = ModuleType(ENGINE)
        engine_module.Engine = Mock(return_value=engine)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {ENGINE: engine_module}):
            path, prompt = Path(tmp) / "program.tqc", Path(tmp) / "prompt.txt"
            prompt.write_bytes(b"literal\r\n")
            with patch.object(sys, "argv", ["ra-compile", str(EXAMPLES / "stock.ra"), "-o", str(path)]):
                compile_cli()
            argv = ["ra-run", str(path), "--model", "checkpoint", "--prompt-file", str(prompt)]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as trace:
                qexec.main()
            self.assertEqual(json.loads(trace.getvalue())["steps"][0]["tokens"], [121])
            engine.tok.assert_called_once_with("literal\r\n", add_special_tokens=False, return_tensors="pt")
            engine.model.generate.assert_called_once_with(input_ids=[[8]])
            with patch.object(sys, "argv", argv + ["--execution", "batched"]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    qexec.main()


@unittest.skipUnless(EXTRAS, "requires Qwen extras")
class IntegrationTests(unittest.TestCase):
    def test_answer_boundaries_ignore_prompts_and_stop_rows_independently(self):
        import torch
        from transformers import StoppingCriteriaList

        from residual_assembly.backends.qwen35.boundaries import AnswerComplete, complete
        self.assertFalse(complete("json", '{"q":"}"} trailing'))
        self.assertFalse(complete("json", '{"q":"}'))
        self.assertFalse(complete("json", '[1,2]'))
        self.assertTrue(complete("json", '{"q":{"value":"}"}}\n'))
        work = "[STEP 1] a\n[STEP 2] b\n[CHECK] c\n[RESULT] "
        for answer in ("-4", "241.92", "area=24, perimeter=22"):
            self.assertFalse(complete("math", work + answer))
            self.assertTrue(complete("math", work + answer + "\n"))
        self.assertFalse(complete("math", work + "\n"))
        self.assertFalse(complete("math", "[RESULT] 42\n"))

        class Tokens:
            def batch_decode(self, ids, **kwargs):
                pieces = ["", "{}", "{", '"x":', "1}", "junk"]
                return ["".join(pieces[t] for t in row) for row in ids.tolist()]

        # Both prompts already contain a complete object. The first answer
        # finishes in one token and must receive padding while the second runs.
        streams = [[1, 5, 5, 5], [2, 3, 4, 5]]

        def force(batch, ids):
            return [streams[batch][len(ids) - 1]]

        rule = AnswerComplete(Tokens(), "json", 1)
        output = self.text_model().generate(
            input_ids=torch.tensor([[1], [1]]), max_new_tokens=4, do_sample=False,
            pad_token_id=0, eos_token_id=31, prefix_allowed_tokens_fn=force,
            stopping_criteria=StoppingCriteriaList([rule]),
        )
        self.assertEqual(output.tolist(), [[1, 1, 0, 0], [1, 2, 3, 4]])

    @staticmethod
    def text_model():
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        cfg = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=32, head_dim=8,
                                num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                                num_attention_heads=4, num_key_value_heads=2, linear_num_key_heads=1,
                                linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
                                attn_implementation="eager", pad_token_id=0, eos_token_id=None)
        return Qwen3_5ForCausalLM(cfg).eval()

    def test_forward_preserves_gradients_and_full_hf_output_and_exits_sites(self):
        import torch

        model = self.text_model()
        ids = torch.tensor([[3, 7, 4]])
        embeds = model.get_input_embeddings()(ids).detach().requires_grad_()
        inputs = {"inputs_embeds": embeds, "attention_mask": torch.tensor([[0, 1, 1]])}
        kwargs = dict(labels=ids, use_cache=True, output_hidden_states=True, output_attentions=True)
        direct = model(**inputs, **kwargs)
        expected_grad, = torch.autograd.grad(direct.loss, embeds)
        seen = []
        def observe(module, args, output):
            seen.append((output, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        cfg = parse("""target qwen.compose
native forward probe from input.native:
    with sites observe()
    emit cache as cache
    emit output as response
""")
        registry = {"observe": lambda: {"token_boundary": observe}}
        run = native_program.execute(cfg, model, inputs, forward_kwargs={"probe": kwargs}, site_scopes=registry)
        raw = run.artifacts["response"]
        self.assertEqual(len(seen), 1)
        self.assertIs(raw, seen[0][0])
        self.assertEqual(seen[0][1:], (True, False))
        self.assertIs(run.artifacts["cache"], raw.past_key_values)
        self.assertEqual(raw.keys(), direct.keys())
        self.assertTrue(torch.equal(raw.logits, direct.logits))
        self.assertTrue(torch.equal(raw.hidden_states[-1], direct.hidden_states[-1]))
        self.assertTrue(torch.equal(raw.attentions[-1], direct.attentions[-1]))
        self.assertTrue(torch.equal(torch.autograd.grad(raw.loss, embeds)[0], expected_grad))
        with torch.no_grad():
            native_program.execute(cfg, model, inputs, forward_kwargs={"probe": kwargs}, site_scopes=registry)
            model(**inputs)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1][1:], (False, False))

    def test_resume_matches_uninterrupted_hybrid_decode_and_extends_actual_mask(self):
        import torch

        model = self.text_model()
        for mask in (None, torch.tensor([[False, True, True]]), torch.tensor([[1, 1, 1]])):
            inputs = {"input_ids": torch.tensor([[0, 5, 9]], dtype=torch.int32 if mask is None else torch.long)}
            if mask is not None:
                inputs["attention_mask"] = mask
            full = model.generate(**inputs, max_new_tokens=5)
            prefill = []
            def record(module, args, kwargs):
                prefill.append((kwargs["input_ids"].tolist(), kwargs["past_key_values"]))
            src = RESUME.replace("    emit output as answer", "    option return_dict_in_generate = true\n"
                                 "    emit output as answer") + """resume last_input from next_input after answer
native generate last from last_input for 1:
    emit tokens as final
"""
            with model.register_forward_pre_hook(record, with_kwargs=True):
                result = native_program.execute(parse(src), model, inputs)
            values = result.artifacts
            resumed = values["next_input"]
            self.assertIs(resumed["input_ids"], values["raw"].sequences)
            self.assertIs(resumed["past_key_values"], values["raw"].past_key_values)
            self.assertIs(values["answer"].past_key_values, resumed["past_key_values"])
            expected_mask = torch.tensor([[0, 1, 1]]) if mask is None else mask
            self.assertEqual(resumed["attention_mask"].dtype, expected_mask.dtype)
            self.assertEqual(resumed["attention_mask"].tolist(), [expected_mask[0].tolist() + [1, 1]])
            self.assertEqual(values["answer"].sequences[0].tolist() + values["final"], full[0].tolist())
            self.assertEqual([ids for ids, _ in prefill], [inputs["input_ids"].tolist()] +
                             [[[i]] for i in full[0, 3:-1].tolist()])
            self.assertTrue(all(cache is resumed["past_key_values"] for _, cache in prefill))

    def test_resume_rejects_nontext_inputs_or_incompatible_effective_settings(self):
        import torch
        from transformers import GenerationConfig

        model = self.text_model()
        ids = torch.tensor([[5, 7]])
        cfg = parse(RESUME)
        with patch.object(model, "generate", wraps=model.generate) as generate:
            for inputs in ({"inputs_embeds": object()}, {"input_ids": ids.repeat(2, 1)}, {"input_ids": ids.float()},
                           {"input_ids": ids, "attention_mask": torch.ones(1, 1)},
                           {"input_ids": ids, "attention_mask": torch.tensor([[1, 0]])},
                           {"input_ids": ids, "attention_mask": torch.tensor([[-1, 1]])},
                           *({"input_ids": ids, key: object()} for key in (
                               "token_type_ids", "position_ids", "cache_position", "past_key_values", "pixel_values"))):
                with self.subTest(inputs=inputs.keys()), self.assertRaisesRegex(ValueError, "resume"):
                    native_program.execute(cfg, model, inputs)
            for settings in ({"use_cache": False}, {"num_beams": 2}, {"do_sample": True, "num_return_sequences": 2},
                             {"token_healing": True}, {"cache_implementation": "static"}, {"position_ids": ids},
                             {"assistant_model": model}, {"guidance_scale": 2}):
                with self.subTest(keys=settings.keys()), self.assertRaisesRegex(ValueError, "resume"):
                    native_program.execute(cfg, model, {"input_ids": ids}, generation_kwargs={"draft": settings})
            generate.assert_not_called()
            with self.assertRaisesRegex(ValueError, "return_dict_in_generate"):
                native_program.execute(parse(RESUME.replace(" = true", " = false")), model, {"input_ids": ids})
            generate.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                native_program.execute(cfg, model, {"input_ids": ids},
                                       generation_configs={"finish": GenerationConfig(num_beams=2)})
            self.assertEqual(generate.call_count, 1)
        model.generation_config.use_cache = False
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            native_program.execute(cfg, model, {"input_ids": ids})

    def test_resume_after_early_native_stop_preserves_single_unconsumed_id(self):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class StopNow(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        model = self.text_model()
        inputs = {"input_ids": torch.tensor([[2, 5]])}
        settings = {"draft": {"stopping_criteria": StoppingCriteriaList([StopNow()])}}
        run = native_program.execute(parse(RESUME), model, inputs, generation_kwargs=settings)
        self.assertEqual(run.steps[1]["cache_length"], 2)
        self.assertEqual(run.artifacts["next_input"]["attention_mask"].tolist(), [[1, 1, 1]])
        self.assertTrue(torch.equal(run.artifacts["answer"], model.generate(**inputs, max_new_tokens=3)))

    def test_resume_rejects_wrong_return_and_stale_prefix_or_cache(self):
        import torch

        model = self.text_model()
        ids = torch.tensor([[5, 7]])
        raw = model.generate(input_ids=ids, return_dict_in_generate=True, max_new_tokens=2)
        for sequences, cache in ((torch.tensor([[7, 5, 1, 2]]), raw.past_key_values),
                                 (ids, raw.past_key_values), (raw.sequences[:, :-1], raw.past_key_values),
                                 (raw.sequences, None), (raw.sequences.repeat(2, 1), raw.past_key_values)):
            with patch.object(model, "generate", return_value=dict(sequences=sequences, past_key_values=cache)):
                with self.assertRaises(ValueError):
                    native_program.execute(parse(RESUME), model, {"input_ids": ids})

        for where, artifact, change in (
                ("resume next_input", "input.native", lambda x: x["attention_mask"].zero_()),
                ("resume next_input", "raw", lambda x: x.sequences[:, -1].add_(1)),
                ("native generate finish", "next_input", lambda x: x["input_ids"][:, 0].add_(1)),
                ("native generate finish", "next_input", lambda x: x["attention_mask"].zero_()),
                ("native generate finish", "next_input", lambda x: x.update(position_ids=ids)),
                ("native generate finish", "next_input", lambda x: x.update(past_key_values=object()))):
            cfg = parse(RESUME.replace(where, f"project changed = mutate({artifact}) as artifact\n" + where))
            with self.subTest(where=where, artifact=artifact), self.assertRaisesRegex(ValueError, "Stale"):
                native_program.execute(cfg, model, {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                                       projections={"mutate": change})
        again = "native generate branch from next_input for 1:\n    emit tokens as invalid"
        with self.assertRaisesRegex(ValueError, "Stale cache length"):
            native_program.execute(parse(RESUME + again), model, {"input_ids": ids})

    def test_interleaved_compiled_cli_with_data_only_masks(self):
        import torch
        from test_composition_batch import native_engine
        from residual_assembly.compiler.main import main as compile_cli

        engine = native_engine()
        engine.model.generation_config.pad_token_id = 0
        checkpoint_source = EXAMPLES / "forward-resume.ra"
        packet = EXAMPLES / "forward-resume.json"
        data = json.loads(packet.read_bytes())
        ids = torch.tensor([data["input_ids"]])
        mask = torch.tensor([data["attention_mask"]])
        direct = engine.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=3, do_sample=False)
        raw = engine.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        donor_id = engine.head(raw.hidden_states[-1][:, data["select"]]).argmax(-1).item()
        with TemporaryDirectory() as tmp:
            checkpoint, plan = Path(tmp) / "checkpoint", Path(tmp) / "plan.tqc"
            engine.model.save_pretrained(checkpoint)
            engine.tok.save_pretrained(checkpoint)
            with patch.object(sys, "argv", ["ra-compile", str(checkpoint_source), "-o", str(plan)]):
                compile_cli()
            argv = ["ra-run", str(plan), "--model", str(checkpoint), "--prompt-file", str(packet),
                    "--deployment", "forward_resume:deployment"]
            with patch.object(sys, "path", [str(EXAMPLES), *sys.path]), patch.object(sys, "argv", argv):
                with redirect_stdout(io.StringIO()) as trace:
                    qexec.main()
        rows = json.loads(trace.getvalue())["steps"]
        schedule = build_plan(compile_program(checkpoint_source))["schedule"]
        self.assertEqual([r["owner"] for r in rows], [s["owner"] for s in schedule])
        self.assertEqual(rows[7]["steps"][0]["input_ids"], [donor_id])
        self.assertEqual(rows[8]["prompt_ids"] + rows[8]["tokens"], direct[0].tolist())
        self.assertEqual(rows[9]["exports"], {"cache": "final_cache", "output": "result"})

    def test_stock_generate_matches_transformers(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel, GenerationConfig

        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=16, n_layer=1, n_head=1, n_embd=8)).eval()
        inputs = {"input_ids": torch.tensor([[2, 3]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
        generation = GenerationConfig(do_sample=False, max_new_tokens=3, eos_token_id=1, pad_token_id=0,
                                      return_dict_in_generate=True, output_scores=True)
        direct = model.generate(**inputs, generation_config=generation)
        run = native_program.execute(compile_program(EXAMPLES / "stock.ra"), model, inputs,
                                     generation_configs={"answer": generation})
        raw = run.artifacts["response"]
        self.assertTrue(torch.equal(raw.sequences, direct.sequences))
        self.assertEqual(run.artifacts["completion"], direct.sequences[0, 2:].tolist())
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(raw.scores, direct.scores)))

    def test_compiled_cli_loads_local_hf_checkpoint(self):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, Qwen3_5Tokenizer

        config = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=32, head_dim=8,
                                   num_hidden_layers=1, layer_types=["full_attention"],
                                   num_attention_heads=4, num_key_value_heads=2, attn_implementation="eager")
        model = Qwen3_5ForCausalLM(config).bfloat16().eval()
        model.generation_config.eos_token_id = None
        model.generation_config.pad_token_id = 0
        vocab = {char: i for i, char in enumerate("0123456789abcdefghijklmnopqrstuv")}
        tokenizer = Qwen3_5Tokenizer(vocab=vocab, merges=[], eos_token=None)
        inputs = tokenizer("357", return_tensors="pt", add_special_tokens=False)
        direct = model.generate(**inputs, max_new_tokens=2, do_sample=False)
        cfg = parse("""target qwen.compose
native generate g from input.native for 2:
    option do_sample = false
    emit tokens as ids
""")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, plan, prompt = root / "checkpoint", root / "plan.tqc", root / "prompt.txt"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            plan.write_text(json.dumps(build_plan(cfg)))
            prompt.write_text("357")
            with patch.object(sys, "argv", ["ra-run", str(plan), "--model", str(checkpoint),
                                            "--prompt-file", str(prompt)]), redirect_stdout(io.StringIO()) as trace:
                qexec.main()
        step, = json.loads(trace.getvalue())["steps"]
        self.assertEqual(step["prompt_ids"], inputs.input_ids[0].tolist())
        self.assertTrue(torch.equal(torch.tensor(step["prompt_ids"] + step["tokens"]), direct[0]))

    def test_native_ra_residual_native_on_the_same_engine(self):
        import torch
        from test_composition_batch import native_engine

        engine = native_engine()
        native = engine.model.generation_config
        native.eos_token_id, native.pad_token_id, native.do_sample = None, 0, False
        inputs = {"input_ids": torch.tensor([[5, 9]])}
        src = (EXAMPLES / "interleaved.ra").read_text().replace(
            "    emit tokens as read_ids", "    capture attention block[3].head[1] at decision 0 as focus\n"
            "    emit tokens as read_ids").replace("input.tokens + written", "input.tokens + written + prompt_argmax(focus)")
        run = native_program.execute(parse(src), engine.model, inputs, engine=engine)
        self.assertEqual([s["owner"] for s in run.steps], ["model.generate", "ra", "ra", "model.generate"])
        draft, reader, writer, final = run.steps
        self.assertEqual(reader["steps"][0]["input_ids"], [5, 9] + draft["tokens"])
        self.assertEqual(writer["steps"][0]["input_ids"], [5, 9])
        donor = run.artifacts["donor"].origin
        self.assertEqual(donor["sha256"], writer["replacements"][0]["applied_sha256"])
        token, address = run.artifacts["focus"].read(engine)
        self.assertEqual(final["addresses"][0]["source_position"], address["source_position"])
        prompt = [5, 9] + writer["tokens"] + [token]
        self.assertEqual(final["prompt_ids"], prompt)
        direct = engine.model.generate(input_ids=torch.tensor([prompt]), max_new_tokens=2)
        self.assertEqual(run.artifacts["completion"], direct[0, len(prompt):].tolist())

        from residual_assembly.runtime.evidence import load_deployment

        with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
            port = load_deployment("borrow_logits:deployment")
        run = native_program.execute(compile_program(EXAMPLES / "borrow-logits.ra"), engine.model, inputs,
                                     engine=engine, projections=port.projections)
        self.assertEqual(run.artifacts["scoped_ids"], run.artifacts["read_ids"])
        released_prompt = [5, 9] + run.artifacts["scoped_ids"]
        released = engine.model.generate(input_ids=torch.tensor([released_prompt]), max_new_tokens=2)
        self.assertEqual(run.steps[-1]["prompt_ids"], released_prompt)
        self.assertEqual(run.artifacts["completion"], released[0, len(released_prompt):].tolist())
