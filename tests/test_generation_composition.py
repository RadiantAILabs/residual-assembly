"""Compile named handoffs and observe their tensors at the actual decode-loop boundaries."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.composition_plan import parse


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/composition/handoff.ra"
BRANCH = """\
target qwen.compose
generate alpha from input.tokens for 2:
    capture final_norm at decision 0 as early
    capture final_norm at decision 1 as late
    emit tokens as left
generate beta from left for 1:
    emit tokens as right
generate reader from left + input.tokens + left for 2:
    replace final_norm at decision 1 from early
    emit tokens as result
"""


class PlanTests(unittest.TestCase):
    def test_round_trip(self):
        config = compile_program(EXAMPLE)
        plan = build_plan(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.tqc"
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path), config)
            for key, value in (("final_norm", "block[0]"), ("format", "v2")):
                path.write_text(json.dumps({**plan, key: value}))
                with self.assertRaises(ValueError):
                    load_plan(path)
            bindings = plan["operands"]["generations"][1]["bindings"]
            bindings[0]["name"] = "answer"
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "forward reference"):
                load_plan(path)

    def test_binding_errors(self):
        replacements = (
            ("from left for", "from late for", "expected tokens"),
            ("from early", "from left", "expected final_norm"),
            ("from early", "from alpha", "expected final_norm"),
            ("from left for", "from result for", "forward reference"),
            ("from early", "from missing", "forward reference"),
            ("from early", "from result", "forward reference"),
            ("as late", "as early", "Duplicate name"),
            ("as left", "as alpha", "Duplicate name"),
            ("generate reader", "generate left", "Duplicate name"),
            ("decision 1 as late", "decision 0 as late", "Duplicate capture"),
            ("final_norm at decision 0", "attention at decision 0", "Expected final_norm"),
            ("decision 1 from early", "decision 2 from early", "within the generation budget"),
            ("for 2:", "for 0:", "positive generation budget"),
            ("    emit tokens as left", "", "must emit tokens"),
        )
        for old, new, message in replacements:
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                parse(BRANCH.replace(old, new))
        single = BRANCH.partition("generate beta")[0]
        with self.assertRaisesRegex(ValueError, "at least two"):
            parse(single)
        independent = parse(single + "generate beta from input.tokens for 1:\n    emit tokens as right")
        self.assertEqual(build_plan(independent)["schedule"]["waves"], [[0, 1]])


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers")), "requires Qwen extras")
class ExecutionTests(unittest.TestCase):
    def engine(self):
        import torch

        class Body:
            config = SimpleNamespace(model_type="qwen3_5_text", num_hidden_layers=32, hidden_size=2560,
                                     max_position_embeddings=64, vocab_size=64)

            def __init__(self):
                self.inputs = []

            def __call__(self, *, input_ids, past_key_values, use_cache):
                ids = input_ids[0].tolist()
                self.inputs.append((ids, past_key_values))
                # Distinct states for different input IDs and absolute positions.
                total = (past_key_values or 0) + len(ids)
                hidden = (input_ids + total).to(torch.bfloat16).unsqueeze(-1).expand(1, -1, 2560)
                return SimpleNamespace(last_hidden_state=hidden, past_key_values=total)

        class Head:
            weight = torch.zeros(1, dtype=torch.bfloat16).expand(64, 2560)

            def __init__(self):
                self.inputs = []

            def __call__(self, row):
                self.inputs.append(row.clone())
                scores = torch.zeros(1, 64)
                scores[0, int(row[0, 0]) % 64] = 1
                return scores

        return SimpleNamespace(body=Body(), head=Head(), model=object(),
                               encode=Mock(return_value=[7, 3]), tok=SimpleNamespace(eos_token_id=63))

    def test_rebinding_changes_real_body_and_head_inputs(self):
        import torch
        from residual_assembly.backends.qwen35.composition import execute
        from residual_assembly.backends.qwen35.operators.operator_hooks import digest

        observed = []
        for source, prompt_name, donor_name, donor_step in (
            (BRANCH, "left", "early", 0),
            (BRANCH.replace("from left +", "from right +"), "right", "early", 0),
            (BRANCH.replace("from early", "from late"), "left", "late", 1),
        ):
            engine = self.engine()
            result = execute(parse(source), engine, "literal")
            engine.encode.assert_called_once_with("literal")
            self.assertEqual(result["generation_count"], 3)
            alpha, beta, reader = result["generations"]
            left = alpha["tokens"]
            prompt = (left if prompt_name == "left" else beta["tokens"]) + [7, 3] + left
            self.assertEqual(engine.body.inputs, [
                ([7, 3], None), ([left[0]], 2), (left, None), (prompt, None),
                ([reader["tokens"][0]], len(prompt))])
            self.assertEqual(reader["steps"][0]["input_ids"], prompt)
            self.assertEqual([s["artifact"] for s in reader["prompt_sources"]], [prompt_name, "input.tokens", "left"])
            transfer, = reader["replacements"]
            donor = alpha["captures"][donor_step]
            self.assertEqual((donor["decision"], donor["prediction_position"], donor["emitted_id"]),
                             (donor_step, 1 + donor_step, left[donor_step]))
            self.assertEqual((transfer["artifact"], transfer["origin"]), (donor_name, donor))
            self.assertEqual(transfer["prediction_position"], len(prompt))
            self.assertEqual(donor["sha256"], digest(engine.head.inputs[donor_step][0]))
            self.assertEqual(transfer["applied_sha256"], digest(engine.head.inputs[-1][0]))
            self.assertTrue(torch.equal(engine.head.inputs[donor_step], engine.head.inputs[-1]))
            self.assertGreater(transfer["delta_l2"], 0)
            json.dumps(result, allow_nan=False)
            observed.append((prompt, transfer["applied_sha256"]))
        original, changed_prompt, changed_donor = observed
        self.assertNotEqual(original[0], changed_prompt[0])
        self.assertEqual(original[1], changed_prompt[1])
        self.assertEqual(original[0], changed_donor[0])
        self.assertNotEqual(original[1], changed_donor[1])

    def test_recapture_and_early_eos(self):
        from residual_assembly.backends.qwen35.composition import execute

        source = BRANCH + "    capture final_norm at decision 1 as applied\n"
        reader = execute(parse(source), self.engine(), "literal")["generations"][-1]
        self.assertEqual(reader["captures"][0]["sha256"], reader["replacements"][0]["applied_sha256"])
        engine = self.engine()
        engine.tok.eos_token_id = 5
        with self.assertRaisesRegex(ValueError, "EOS before"):
            execute(parse(source), engine, "literal")
        self.assertEqual(len(engine.body.inputs), 1)
        source = EXAMPLE.read_text().replace("decision 1 as donor", "decision 0 as donor")
        first, second = execute(parse(source), engine, "literal")["generations"]
        self.assertEqual((first["stop"], first["tokens"]), ("EOS", [5]))
        self.assertEqual(second["steps"][0]["input_ids"], [7, 3, 5])

    def test_incompatible_artifacts_and_checkpoint(self):
        import torch
        from residual_assembly.backends.qwen35.composition import Residual, execute

        engine = self.engine()
        row = torch.ones(2560, dtype=torch.bfloat16)
        for model, site, data in (
            (object(), "final_norm", row), (engine.model, "other", row),
            (engine.model, "final_norm", row.float()), (engine.model, "final_norm", row[:5]),
        ):
            with self.subTest(site=site, dtype=data.dtype, shape=data.shape), self.assertRaises(ValueError):
                Residual(model, data, {"site": site}).for_head(engine, row)
        engine.body.config.model_type = "other"
        with self.assertRaisesRegex(ValueError, "backbone"):
            execute(parse(BRANCH), engine, "literal")
        self.assertFalse(engine.body.inputs)

    def test_opt_in_modes_fall_back_for_a_stateful_engine(self):
        import torch
        from residual_assembly.backends.qwen35.composition import execute

        config = parse(BRANCH)
        ref_engine = self.engine()
        ref = execute(config, ref_engine, "first")
        for mode in ("batched", "shared-batched"):
            for policy in ("exact", "candidate"):
                with self.subTest(mode=mode, policy=policy):
                    engine = self.engine()
                    before = torch.get_rng_state()
                    run = execute(config, engine, "first", execution=mode, batch_policy=policy)
                    self.assertEqual(run["generations"], ref["generations"])
                    self.assertEqual(engine.body.inputs, ref_engine.body.inputs)
                    self.assertTrue(torch.equal(torch.get_rng_state(), before))
                    self.assertEqual(run["execution"]["actual"], "sequential")
                    self.assertTrue(run["execution"]["fallbacks"])

    def test_explicit_fp16_rejects_cpu_before_running(self):
        from residual_assembly.backends.qwen35.composition import execute

        engine = self.engine()
        with self.assertRaisesRegex(ValueError, "FP16 composition binding requires CUDA"):
            execute(parse(BRANCH), engine, "input", precision="fp16")
        engine.encode.assert_not_called()
