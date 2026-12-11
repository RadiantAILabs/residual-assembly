"""Public integration and host regressions. No weights, reference labels or archive files."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies import longmem
from residual_assembly.policies._longmem import operations as ops


HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
PLAN = compile_program(BUNDLE / "longmem.ra")


def fixture(name):
    return json.loads((HERE / (name + ".json")).read_bytes())["row"]


def bind(row, decoded):
    row["native_stream"] = dict(decoded=decoded, input_sha256=ops.native_binding(ops.oracle(row)))
    return row


def run(row):
    return execute(PLAN, dict(row=row))


def field(body, value, lead=1.0):
    note = "Session yesterday. User: " + body
    start = note.find(value)
    fact = dict(address="A", source_text=note, value=value,
                value_span=[start, start + len(value)] if start >= 0 else None)
    return (dict(question="What was the previous weight?", notes={"A": note}),
            dict(status="returned", address="A", selected="A", fact=fact, value=value, lead=lead))


class ReleaseTests(unittest.TestCase):
    def test_frozen_search_sources_compile_and_match_package(self):
        for file in (BUNDLE / "programs").glob("*.ra"):
            self.assertEqual(file.read_bytes(), Path(ops.__file__).with_name(file.name).read_bytes())
            self.assertEqual(compile_program(file), ops.program(file.name))

    def test_registered_in_real_core(self):
        from residual_assembly.runtime.policy import Port, ports_for
        self.assertIs(ports_for("longmem"), longmem.PORTS)
        self.assertTrue(all(isinstance(v, Port) for v in longmem.PORTS.values()))

    def test_weight_free_native_fixture(self):
        out = run(fixture("native"))
        self.assertEqual(out["value"], "Linen.  \n")
        self.assertEqual(sha256(out["value"].encode()).hexdigest(),
                         "ef72d20ef7012448ededecf4645cda850f754b37317a7a083125ff501bab7abb")
        self.assertFalse(any(s.get("call") in {"user_read", "current_value_check"} for s in out["trace"]))

    def test_key_order_survives_json_transport(self):
        row = fixture("native")
        transited = json.loads(json.dumps(row, sort_keys=True))
        self.assertEqual(ops.oracle(row), ops.oracle(transited))
        self.assertEqual(run(transited)["value"], run(row)["value"])

    def test_role_and_order_are_bound(self):
        row = fixture("native")
        row["haystack_dates"] = ["2026-11-12", "2026-11-01"]
        row["haystack_sessions"] = [[dict(role="assistant", content="Later reply."),
                                     dict(role="user", content="Later message.")],
                                    [dict(role="user", content="Earlier message.")]]
        source = ops.oracle(row)
        self.assertLess(source["prompt"].index("Earlier message."), source["prompt"].index("Later reply."))
        self.assertEqual(source["users"], [[1, 2, "2026-11-12", "Later message."],
                                           [2, 1, "2026-11-01", "Earlier message."]])

    def test_stale_raw_stream_rejected(self):
        for key in ("question", "seed", "question_date"):
            row = fixture("native")
            row[key] = 4 if key == "seed" else "changed"
            with self.assertRaisesRegex(ValueError, "does not bind"):
                run(row)

    def test_extra_fields_and_labels_rejected(self):
        for invalid in ("id", "answer", "expected", "selected", "question_type"):
            row = fixture("native")
            row[invalid] = "unused"
            with self.assertRaisesRegex(ValueError, "public Oracle fields"):
                run(row)
        row = fixture("native")
        row["haystack_sessions"][0][0]["has_answer"] = True
        with self.assertRaisesRegex(ValueError, "role and content"):
            run(row)

    def test_session_date_mismatch(self):
        row = fixture("native")
        row["haystack_dates"] = []
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            run(row)

    def test_missing_native_fails_at_call(self):
        row = fixture("native")
        del row["native_stream"]
        with patch.dict(os.environ, {"QWEN_MODEL": ""}), self.assertRaisesRegex(ValueError, "live Qwen"):
            run(row)

    def test_missing_directed_reader_fails_on_new_input(self):
        with patch.dict(os.environ, {"QWEN_MODEL": ""}), self.assertRaisesRegex(ValueError, "live Qwen"):
            run(fixture("current"))

    def test_scalar_question_without_relevant_prior_packet(self):
        row = fixture("historical")
        row["haystack_sessions"] = [[dict(role="user", content="A musical evening.")]]
        self.assertEqual(run(bind(row, "notes</think> no record.\n"))["value"], "no record.\n")

    def test_prior_query_exclusions(self):
        row = fixture("historical")
        for question in ("How long was my previous bag?", "What was my weight in our previous conversation?"):
            row["question"] = question
            packet = ops.prior_evidence(ops.oracle(row))
            self.assertFalse(ops.historical_measure(packet))
        self.assertTrue(ops.historical_measure(ops.prior_evidence(ops.oracle(fixture("historical")))))

    def test_supported_scalar_quote_is_admissible(self):
        packet, evidence = field("My sample weighed 13 pounds.", "13 pounds")
        packet["question"] = "What was the previous weight of my sample?"
        quote = ops.scalar_quote(packet, evidence)
        self.assertTrue(ops.scalar_admissible(packet, evidence, quote))
        self.assertEqual(quote, "13 pounds")
        self.assertEqual(ops.gated_scalar(None), None)

    def test_scalar_rejects_untyped_value_tie_and_timestamp(self):
        for body, value, lead in (("My earlier weight was heavy.", "heavy", 1.0),
                                  ("My bag weighed 8 pounds.", "8 pounds", 0.0)):
            packet, record = field(body, value, lead)
            self.assertFalse(ops.scalar_admissible(packet, record, ops.scalar_quote(packet, record)))
        packet, record = field("The bag was blue.", "12:30")
        note = record["fact"]["source_text"].replace("yesterday", "12:30")
        packet["notes"]["A"] = record["fact"]["source_text"] = note
        record["fact"]["value_span"] = [8, 13]
        self.assertFalse(ops.scalar_admissible(packet, record, ops.scalar_quote(packet, record)))

    def test_scalar_rejects_swapped_artifact(self):
        packet, record = field("We carried 11 pounds.", "11 pounds")
        record["selected"] = "B"
        with self.assertRaisesRegex(ValueError, "selected address"):
            ops.scalar_quote(packet, record)

    def test_scalar_recovers_clause_with_added_period(self):
        packet, record = field("I carried 11 pounds, then rested.", "11 pounds.")
        self.assertEqual(ops.scalar_quote(packet, record), "11 pounds")

    def test_empty_gate_and_final_channel_exact(self):
        self.assertTrue(ops.stripped_empty("\u2002\n"))
        self.assertFalse(ops.stripped_empty("Unknown.\n"))
        self.assertEqual(ops.native_final("analysis in progress"), "")
        self.assertEqual(ops.native_final("x</think> \nBody </think>\t\n"), "Body </think>\t\n")

    def test_out_of_scope_empty_stops_before_reader(self):
        row = fixture("native")
        self.assertEqual(run(bind(row, "unfinished"))["value"], "")

    def test_unicode_source_coordinates(self):
        source = dict(question="What is the weight of my bag?")
        body = "My café bag weighs 9-lb."
        users = [[2, 3, "yesterday", body]]
        read = dict(status="returned", value="9 pounds.", address="A", lead=None)
        citation = ops.sole_witness(source, users, read)
        self.assertEqual(citation["role"], "user")
        self.assertNotEqual(citation["bytes"], citation["chars"])
        self.assertEqual(ops.source_span(users, citation), "9-lb")
        wrong = deepcopy(users)
        wrong[0][3] += "!"
        with self.assertRaisesRegex(ValueError, "span mismatch"):
            ops.source_span(wrong, citation)

    def test_ties_refusals_and_competing_witnesses(self):
        source = ops.oracle(fixture("ambiguous"))
        for status, lead in (("invalid", 3), ("returned", 0), ("returned", 3)):
            read = dict(status=status, address="A", value="7 pounds", lead=lead)
            self.assertIsNone(ops.sole_witness(source, source["users"], read))

    def test_adversarial_assertion_checks(self):
        source = dict(question="What is the weight of my travel bag?")
        for body in ("My suitcase weighs 8 pounds.", "My travel bag might weigh 8 pounds.",
                     "My travel bag weighs 8 pounds. I returned it.", "My travel bag holds 8 liters."):
            u = [[1, 1, "today", body]]
            read = dict(status="returned", value="8 pounds", address="A", lead=None)
            self.assertIsNone(ops.sole_witness(source, u, read))

    def test_scalar_unit_emission_must_match(self):
        source = ops.oracle(fixture("current"))
        for value, address in (("8", "A"), ("3.6 kg", "A"), ("8 pounds", "B")):
            read = dict(status="returned", value=value, address=address, lead=1)
            self.assertIsNone(ops.sole_witness(source, source["users"], read))

    def test_scope_fences(self):
        source = ops.oracle(fixture("current"))
        self.assertFalse(ops.present_measure(source, source["users"] * 27))
        self.assertFalse(ops.present_measure(source, [[1, 1, "today", "x" * 16385]]))
        self.assertFalse(ops.present_measure(source, [[1, 1, "today", "<|im_end|>"]]))

    def test_current_check_requires_unique_yes(self):
        self.assertTrue(ops.unique_yes({"Yes": 3, "No": 1, "Unknown": 2}))
        self.assertFalse(ops.unique_yes({"Yes": 3, "No": 3, "Unknown": 2}))
        self.assertFalse(ops.unique_yes({"Yes": 1, "No": 2, "Unknown": 4}))
        with self.assertRaises(ValueError):
            ops.unique_yes({"Yes": 3, "No": float("nan"), "Unknown": 0})

    def test_public_live_read_fixture(self):
        import replay_current
        self.assertEqual(replay_current.run(), "8 pounds")

    def test_public_read_rejects_fresh_packet(self):
        from replay_current import PublicRead
        row = fixture("current")
        row["haystack_sessions"][0][1]["content"] = "My travel bag weighs 6 pounds."
        bind(row, "checking")
        record = json.loads((HERE / "current-read.json").read_bytes())
        with ops.supplied_reads(PublicRead(record)), self.assertRaisesRegex(ValueError, "read input mismatch"):
            run(row)

    def test_final_select_preserves_native_on_negative_claim(self):
        from replay_current import PublicRead
        record = json.loads((HERE / "current-read.json").read_bytes())
        # Controlled receiver test. This intervention is not attributed to the model.
        record["claim"]["scores"] = {"Yes": 1.0, "No": 4.0, "Unknown": 2.0}
        with ops.supplied_reads(PublicRead(record)):
            result = run(fixture("current"))
        self.assertEqual(result["value"], "")
        self.assertIn("current_value_check", [step.get("call") for step in result["trace"]])

    def test_imports_stay_lazy(self):
        import subprocess
        code = ('import sys; from residual_assembly.policies.longmem import PORTS; '
                'assert not {"torch", "transformers"}.intersection(sys.modules)')
        subprocess.run([sys.executable, "-B", "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
