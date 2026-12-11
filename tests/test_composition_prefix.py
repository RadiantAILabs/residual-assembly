"""Symbolic forks, effective ID validation, and native hybrid-cache continuation."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.composition_plan import INPUT, parse, proper_prefixes

from test_composition_batch import EXAMPLES, EXTRAS, native_engine


PROGRAM = EXAMPLES / "proper-prefix.ra"


class PrefixPlanTests(unittest.TestCase):
    def test_only_ready_proper_prefixes_with_different_next_terms(self):
        schedule = build_plan(compile_program(PROGRAM))["schedule"]
        self.assertEqual(schedule["dispatch_groups"], [[0], [1], [2, 3]])
        self.assertEqual(schedule["same_prompt_forks"], [])
        self.assertEqual(schedule["proper_prefix_forks"], [dict(
            dispatch_group=2, calls=[2, 3], prefix_terms=[INPUT],
            suffix_terms=[["answer", "following"], ["following", "answer"]])])
        # End-of-prompt isn't a suffix. Report nested forks, including repeated terms.
        paths = [["x"], ["x", "a", "a"], ["x", "a", "b"], ["x", "b"], ["z", "b"]]
        self.assertEqual(list(proper_prefixes(paths)), [(1, [1, 2, 3]), (2, [1, 2])])
        self.assertEqual(list(proper_prefixes([["x", "y"], ["x", "y"]])), [])

    def test_r2_examples_and_v2_schedule_authentication(self):
        for name in ("handoff.ra", "attention-read.ra", "shared-branch.ra"):
            schedule = build_plan(compile_program(EXAMPLES / name))["schedule"]
            self.assertNotIn("proper_prefix_forks", schedule)
            self.assertEqual(len(schedule["same_prompt_forks"]), int(name == "shared-branch.ra"))
        config = compile_program(PROGRAM)
        plan = build_plan(config)
        with tempfile.TemporaryDirectory() as directory:
            compiled = Path(directory) / "program.tqc"
            r2 = deepcopy(plan)
            del r2["schedule"]["proper_prefix_forks"]
            compiled.write_text(json.dumps(r2))
            self.assertEqual(load_plan(compiled), config)
            for invalid, key in ((r2, "dispatch_groups"), (plan, "proper_prefix_forks")):
                broken = deepcopy(invalid)
                broken["schedule"][key] = []
                compiled.write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError, "compiled generation composition"):
                    load_plan(compiled)


@unittest.skipUnless(EXTRAS, "requires Qwen extras")
class PrefixExecutionTests(unittest.TestCase):
    def test_bidirectional_predicate_declines_before_prefix_dispatch(self):
        from transformers import masking_utils
        from residual_assembly.backends.qwen35.composition import execute

        config = compile_program(PROGRAM)
        engine = native_engine()
        with patch.object(masking_utils, "causal_mask_function", masking_utils.bidirectional_mask_function):
            serial = execute(config, engine, "357")
            candidate = execute(config, engine, "357", execution="shared-batched", batch_policy="candidate")
            self.assertEqual(candidate["generations"], serial["generations"])
            self.assertEqual(candidate["execution"]["actual"], "sequential")
            self.assertIn("mask implementation", candidate["execution"]["fallbacks"][0])
            self.assertEqual(candidate["execution"]["counters"]["cache_forks"], 0)
        restored = execute(config, engine, "357", execution="shared-batched", batch_policy="candidate")
        self.assertEqual(restored["execution"]["counters"]["proper_prefix_prefills"], 1)

    def test_symbolic_and_effective_ids_are_both_required(self):
        import torch
        from residual_assembly.backends.qwen35.composition_lanes import Lane
        from residual_assembly.backends.qwen35.composition_prefix import validated_cut

        config = compile_program(PROGRAM)
        engine = native_engine()
        streams = {INPUT: (None, torch.tensor([3, 5, 7])), "answer": ("lookup", torch.tensor([30])),
                   "following": ("continuation", torch.tensor([5]))}
        left, right = [Lane.resolve(engine, call, streams) for call in config["generations"][2:]]
        self.assertEqual(validated_cut([left, right], [INPUT]), (3, None))
        right.prompt[0] = 5
        self.assertIn("prefix IDs differ", validated_cut([left, right], [INPUT])[1])
        right.prompt = left.prompt.clone()
        self.assertIn("suffix IDs coincide", validated_cut([left, right], [INPUT])[1])
        right.call["prompt"][0] = "answer"
        self.assertIn("leading terms", validated_cut([left, right], [INPUT])[1])
        right.call["prompt"] = [INPUT]
        self.assertIn("suffix", validated_cut([left, right], [INPUT])[1])

    def test_real_fork_positions_decode_and_policy_gates(self):
        import torch
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.composition_batch import Work

        engine = native_engine()
        config = compile_program(PROGRAM)
        serial = execute(config, engine, "357")
        for mode, policy in (("shared-batched", "exact"), ("batched", "candidate")):
            with self.subTest(mode=mode):
                result = execute(config, engine, "357", execution=mode, batch_policy=policy)
                self.assertEqual(result["execution"]["counters"]["proper_prefix_prefills"], 0)
                if policy == "exact":
                    self.assertEqual(result["generations"], serial["generations"])
        original = Work.body
        seen = []

        def inspect(work, ids, cache=None, *, position_ids=None):
            if position_ids is not None:
                self.assertEqual(cache.get_seq_length(), 3)
                self.assertEqual(position_ids.tolist(), [[3, 4], [3, 4]])
                self.assertNotEqual(ids[0].tolist(), ids[1].tolist())
                for layer in cache.layers:
                    tensors = ((layer.keys, layer.values) if hasattr(layer, "keys")
                               else (layer.conv_states[0], layer.recurrent_states[0]))
                    for state in tensors:
                        self.assertEqual(state.shape[0], 2)
                        self.assertNotEqual(state[0].data_ptr(), state[1].data_ptr())
                        self.assertTrue(torch.equal(state[0], state[1]))
                        self.assertTrue(state[0].count_nonzero())
                seen.append(ids.tolist())
            return original(work, ids, cache, position_ids=position_ids)

        with patch.object(Work, "body", inspect):
            result = execute(config, engine, "357", execution="shared-batched", batch_policy="candidate")
        runs = result["generations"]
        suffixes = [run["steps"][0]["input_ids"][3:] for run in runs[2:]]
        self.assertEqual(seen, [suffixes])
        self.assertEqual(suffixes[0], runs[0]["tokens"] + runs[1]["tokens"])
        self.assertEqual(suffixes[1], suffixes[0][::-1])
        self.assertEqual([len(run["tokens"]) for run in runs], [1, 1, 2, 2])
        self.assertEqual(runs[3]["tokens"][0], runs[0]["tokens"][0])
        stats = result["execution"]["counters"]
        self.assertEqual([stats[k] for k in ("proper_prefix_prefills", "proper_prefix_positions",
                          "suffix_token_positions", "cache_forks", "body_forwards", "body_token_positions",
                          "head_forwards", "head_rows")], [1, 3, 4, 2, 5, 16, 4, 6])
        self.assertEqual(result["execution"]["groups"][-1]["body_batch_widths"], [1, 2, 2])

    def test_observation_singletons_and_eos_error(self):
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        def candidate(config):
            return execute(config, engine, "357", execution="shared-batched", batch_policy="candidate")
        for name in ("attention-read.ra", "handoff.ra"):
            config = compile_program(EXAMPLES / name)
            result = candidate(config)
            self.assertEqual(result["generations"], execute(config, engine, "357")["generations"])
            self.assertEqual(result["execution"]["counters"].get("proper_prefix_prefills", 0), 0)
            self.assertEqual(result["execution"]["counters"]["batched_body_forwards"], 0)
        config = compile_program(PROGRAM)
        engine.body.config.is_causal = False
        self.assertIn("causal", candidate(config)["execution"]["fallbacks"][0])
        engine.body.config.is_causal = True
        engine.tok.eos_token_id = candidate(config)["generations"][3]["tokens"][0]
        missing = parse(PROGRAM.read_text().replace("decision 0 as right_state", "decision 1 as right_state"))
        with self.assertRaisesRegex(ValueError, "right reached EOS before a declared binding"):
            candidate(missing)

    def test_rejected_splits_keep_full_prompts_and_observable_callbacks(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from residual_assembly.backends.qwen35.composition import execute

        engine = native_engine()
        for program, expected in (
            (PROGRAM.read_text().replace("following + answer for 2", "following for 2"), "geometry"),
            (PROGRAM.read_text().replace("    emit tokens as following",
                 "    replace final_norm at decision 0 from donor\n    emit tokens as following"), "coincide"),
        ):
            config = parse(program)
            result = execute(config, engine, "357", execution="shared-batched", batch_policy="candidate")
            report = result["execution"]
            self.assertEqual(report["counters"]["proper_prefix_prefills"], 0)
            if expected == "geometry":
                self.assertEqual(report["proper_prefix_geometry_fallbacks"][0]["prompt_lengths"], [5, 4])
            else:
                self.assertIn(expected, report["groups"][-1]["proper_prefix_ineligible"])

        config = compile_program(PROGRAM)
        original = qwen.create_causal_mask
        for mode in ("sequential", "shared-batched"):
            widths = []
            def observed_mask(**kwargs):
                widths.append(list(kwargs["inputs_embeds"].shape[:2]))
                return original(**kwargs)
            with patch.object(qwen, "create_causal_mask", observed_mask):
                result = execute(config, engine, "357", execution=mode, batch_policy="candidate")
            self.assertEqual(result["execution"]["actual"], "sequential")
            self.assertEqual(widths, [[1, 3], [1, 4], [1, 5], [1, 1], [1, 5], [1, 1]])


if __name__ == "__main__":
    unittest.main()
