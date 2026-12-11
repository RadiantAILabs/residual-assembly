import hashlib
import json
import math
import os
import unittest
from pathlib import Path

from residual_assembly.operators.evidence_status import project_evidence


CUTOFF = -1.8125


def raw(first_a, first_b, reverse_a, reverse_b):
    return {"raw": [{"logits": {"A": first_a, "B": first_b}},
                    {"logits": {"A": reverse_a, "B": reverse_b}}]}


def native(status, weekday):
    return {role: raw(score, 0, 0, score) for role, score in (("status", status), ("weekday", weekday))}


def packet(*notes, roles=("status", "weekday")):
    """Build native-port fixtures. Each note lists (original sentence, native reads or None)."""
    document = "\n".join(" ".join(text for text, _ in note) for note in notes)
    candidates, sites = [], []
    start = 0
    for i, note in enumerate(notes):
        sentences = []
        a = start
        for text, reads in note:
            end = a + len(text)
            if reads is not None:
                sentences.append(dict(chars=[a, end], text=text, token_indices=list(range(a, end)), native=reads))
            a = end + 1
        bounds = [start, end]
        candidates.append(bounds)
        # The synthetic encoding has one token per original character.
        site = dict(candidate=i, original=dict(chars=bounds, text=document[start:end], token_indices=list(range(*bounds))),
                    sentences=sentences)
        if sentences:
            site["values"] = dict(status=dict(best_code="absent", best_present_code="pending"),
                                  weekday=dict(best_code="Monday", best_present_code="Monday"))
        sites.append(site)
        start = end + 1
    request = dict(doc_id="fixture", document=document, question="Read the requested fields.", candidates=candidates)
    operand = dict(public=request, downstream=dict(subject="unit", ordered_roles=list(roles)))
    observation = dict(public=request, subject="unit", sites=sites, method="fixture")
    return request, operand, observation, "calibrated", {"status": CUTOFF, "weekday": 0.0}


class EvidenceStatusTests(unittest.TestCase):
    def test_invalid_candidate_and_detached_request_coordinates(self):
        valid = [("Unit signed.", native(CUTOFF, -4))]
        for bounds in ([-1, 12], [0, 0], [8, 4], [0, 13], [False, 12], [0, 12.0],
                       [], {"start": 0}, {"start": True, "end": 12}, {"start": 0, "end": 13}):
            with self.subTest(bounds=bounds):
                args = packet(valid)
                args[0]["candidates"] = [bounds]
                with self.assertRaises(ValueError):
                    project_evidence(*args)
        for public_owner in (1, 2):
            args = packet(valid)
            args[public_owner]["public"] = dict(args[0], candidates=[[False, 12.0]])
            with self.subTest(public_owner=public_owner), self.assertRaises(ValueError):
                project_evidence(*args)
        for index in (False, 0.0, -1, 1):
            args = packet(valid)
            args[2]["sites"][0]["candidate"] = index
            with self.subTest(index=index), self.assertRaises(ValueError):
                project_evidence(*args)

    def test_invalid_citations_even_on_empty_support(self):
        # Neither role selects this assertion. Its coordinates must still be valid.
        for record in ("original", "sentence"):
            for key, values in (
                ("chars", ([-1, 12], [12, 12], [12, 0], [0, 13], [False, 12], [0, 12.0], [])),
                ("token_indices", ([], [-1], [False], [0.0], [1, 0], [1, 1], [12], [999])),
            ):
                for value in values:
                    with self.subTest(record=record, key=key, value=value):
                        args = packet([("Unit signed.", native(-3, -4))])
                        site = args[2]["sites"][0]
                        citation = site["original"] if record == "original" else site["sentences"][0]
                        citation[key] = value
                        with self.assertRaises(ValueError):
                            project_evidence(*args)
        args = packet([("Unit signed.", native(CUTOFF, -4))], [("No match.", None)])
        args[2]["sites"][0]["sentences"][0]["token_indices"] = [13]
        with self.assertRaisesRegex(ValueError, "outside original candidate"):
            project_evidence(*args)
        args = packet([("No match.", None)])
        args[2]["sites"][0]["original"]["token_indices"] = []
        with self.assertRaises(ValueError):
            project_evidence(*args)

    def test_pair_and_object_candidates_preserve_provenance(self):
        args = packet([("Unit signed.", native(CUTOFF, -4)), ("Cal waited.", None)])
        request, operand, observation = args[:3]
        before = project_evidence(*args)
        # The paired source observations are reusable with object-form request bounds.
        observation["public"] = dict(request)
        start, end = request["candidates"][0]
        request["candidates"] = [{"start": start, "end": end}]
        after = project_evidence(*args)
        self.assertEqual(after["public"], request)
        self.assertEqual(after["entity"], operand["downstream"]["subject"])
        self.assertEqual(after["evidence"], before["evidence"])
        self.assertEqual(after["decisions"], before["decisions"])
        digest = hashlib.sha256(request["document"].encode()).hexdigest()
        for record in [after, *after["decisions"]]:
            self.assertEqual((record["doc_id"], record["document_sha256"]), (request["doc_id"], digest))
        for decision in after["decisions"]:
            self.assertEqual(decision["candidate_chars"], [0, end])
            self.assertEqual(decision["chars"], [0, 12])

    def test_unicode_token_indices_use_token_coordinates(self):
        args = packet([("😀😀😀 Unit.", native(CUTOFF, -4))])
        site = args[2]["sites"][0]
        # Four byte pieces per emoji are possible in the original no-special-tokens encoding.
        indices = list(range(len(args[0]["document"].encode())))
        site["original"]["token_indices"] = indices
        site["sentences"][0]["token_indices"] = indices
        self.assertEqual(project_evidence(*args)["decisions"][0]["token_indices"], indices)

    def test_exact_signed_bf16_boundary(self):
        # Recorded logits in both code orders. The status margin is negative at admission.
        reads = dict(status=raw(21.875, 23.625, 23.375, 21.5), weekday=raw(20.5, 25.125, 25.0, 20.625))
        row = project_evidence(*packet([("Final consent for Unit awaits a decision.", reads)]))
        status, weekday = row["decisions"]
        self.assertEqual((status["margin"], status["other_margin"], status["cutoff"]), (CUTOFF, -4.5, CUTOFF))
        self.assertTrue(status["selected"])
        self.assertEqual(status["reason"], "status_cutoff_tie")
        self.assertFalse(weekday["selected"])
        field = row["evidence"][0]
        self.assertEqual((field["state"], field["value_codes"], field["best_codes"]),
                         ("supported", ["pending"], ["absent"]))

    def test_no_tolerance_and_preserved_role_comparison(self):
        for score, rival, selected, reason in (
            (math.nextafter(CUTOFF, -math.inf), -4, False, "below_cutoff"),
            (math.nextafter(CUTOFF, math.inf), -4, True, "above_cutoff"),
            (CUTOFF, CUTOFF, True, "status_cutoff_tie"),
            (CUTOFF, math.nextafter(CUTOFF, math.inf), False, "competing_role"),
            (1.0, 1.0, True, "above_cutoff"),
            (1.0, 2.0, False, "competing_role"),
        ):
            with self.subTest(score=score, rival=rival):
                args = packet([("Unit has an entry.", native(score, rival))])
                decision = project_evidence(*args)["decisions"][0]
                self.assertEqual((decision["selected"], decision["reason"], decision["margin"]),
                                 (selected, reason, score))

    def test_weekday_keeps_strict_zero_cutoff(self):
        for margin, selected in ((-0.0625, False), (0.0, False), (0.0625, True)):
            with self.subTest(margin=margin):
                args = packet([("Unit has a review.", native(-3, margin))], roles=("weekday", "status"))
                day = project_evidence(*args)["decisions"][0]
                self.assertEqual((day["role"], day["selected"]), ("weekday", selected))
                if margin == 0:
                    self.assertEqual(day["reason"], "strict_cutoff_tie")

    def test_absence_with_shipping_neutral_and_competing_role(self):
        args = packet([("Freight delivery for Unit takes three days.", native(-3.4375, -4.25)),
                       ("Unit has a copy on file.", native(-2.875, -4.875))],
                      [("Unit comes up for review on Monday.", native(CUTOFF, 3))],
                      [("The other unitary asset has final approval.", None)])
        row = project_evidence(*args)
        status = row["evidence"][0]
        self.assertEqual(status, dict(role="status", spans=[], state="missing", value_codes=[], best_codes=[]))
        self.assertEqual([d["reason"] for d in row["decisions"] if d["role"] == "status"],
                         ["below_cutoff", "below_cutoff", "competing_role"])
        self.assertEqual([(d["role"], d["candidate"]) for d in row["decisions"] if d["selected"]],
                         [("weekday", 1)])

    def test_resolved_empty_input(self):
        for args in (packet(), packet([("Another file awaits a decision.", None)])):
            with self.subTest(document=args[0]["document"]):
                row = project_evidence(*args)
                self.assertEqual(row["decisions"], [])
                self.assertEqual((row["public"], row["entity"]), (args[0], "unit"))
                self.assertEqual(row["document_sha256"], hashlib.sha256(args[0]["document"].encode()).hexdigest())
                for field in row["evidence"]:
                    self.assertEqual((field["state"], field["spans"], field["value_codes"], field["best_codes"]),
                                     ("missing", [], [], []))

    def test_every_occurrence_in_source_order_and_one_code_per_note(self):
        assertion = ("Unit awaits consent.", native(CUTOFF, -4.5))
        args = packet([assertion, assertion], [assertion], roles=("weekday", "status"))
        row = project_evidence(*args)
        weekday, status = row["evidence"]
        self.assertEqual((weekday["role"], weekday["spans"]), ("weekday", []))
        self.assertEqual((status["state"], status["value_codes"]), ("supported", ["pending", "pending"]))
        sites = args[2]["sites"]
        expected = [[s["chars"] for s in site["sentences"]] for site in sites]
        self.assertEqual([s["used_sentence_chars"] for s in status["spans"]], expected)
        self.assertEqual([d["chars"] for d in row["decisions"] if d["selected"]], expected[0] + expected[1])

    def test_conflicting_note_codes(self):
        assertion = ("Unit has a decision.", native(1, -1))
        for best, present in (("conflict", "pending"), ("approved", "approved")):
            with self.subTest(best=best):
                args = packet([assertion], [assertion])
                args[2]["sites"][1]["values"]["status"] = dict(best_code=best, best_present_code=present)
                status = project_evidence(*args)["evidence"][0]
                self.assertEqual((status["state"], len(status["spans"])), ("conflict", 2))

    def test_unusable_read_is_distinct_from_empty_support(self):
        assertion = ("Unit has an entry.", native(0, -1))
        for invalid in (math.nan, math.inf, -math.inf):
            for role in ("status", "weekday"):
                with self.subTest(invalid=invalid, role=role):
                    args = packet([assertion])
                    args[4][role] = invalid
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        project_evidence(*args)
                    reads = native(0, -1)
                    reads[role]["raw"][1]["logits"]["A"] = invalid
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        project_evidence(*packet([(assertion[0], reads)]))
        with self.assertRaises(ValueError):
            project_evidence(*packet([("Unit has an entry.", None)]))

    def test_wrong_subject_site_or_unresolved_request_cannot_admit_a_tie(self):
        reads = native(CUTOFF, -4.5)
        with self.assertRaises(ValueError):
            project_evidence(*packet([("A unitary item has a decision.", reads)]))
        for owner in ("other", ""):
            with self.subTest(owner=owner):
                args = packet([("Unit awaits final consent.", reads)])
                args[1]["downstream"]["subject"] = owner
                with self.assertRaises(ValueError):
                    project_evidence(*args)
        for roles in ([], ["status", "status"], ["status", "other"]):
            with self.subTest(roles=roles), self.assertRaises(ValueError):
                project_evidence(*packet([("Unit awaits final consent.", reads)], roles=roles))

    def test_observation_must_match_document_candidates_and_request_operand(self):
        for key, value in (("doc_id", "other"), ("document", "Unit differs."), ("candidates", [])):
            with self.subTest(key=key):
                args = packet([("Unit has consent.", native(CUTOFF, -2))])
                args[2]["public"] = {**args[0], key: value}
                with self.assertRaisesRegex(ValueError, "misaligned"):
                    project_evidence(*args)
        args = packet([("Unit has consent.", native(CUTOFF, -2))])
        args[1]["public"] = {**args[0], "question": "Another request"}
        with self.assertRaisesRegex(ValueError, "misaligned"):
            project_evidence(*args)


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class ArchivedStatusTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("RA_STATUS_CLAIM_STUDY"), "set RA_STATUS_CLAIM_STUDY for source replay")
    def test_claim_boundary_sentences_and_absences(self):
        root = Path(os.environ["RA_STATUS_CLAIM_STUDY"])
        runtime = root / "runtime/output"
        seal = json.loads((runtime / "sealed.json").read_bytes())
        source = runtime / seal["canonical_raw_records"]
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), seal["sha256"])
        projected = {}
        for row in records(source):
            binding = row["source"]["binding"]
            diag = binding["diagnostics"]
            rec = dict(public=row["public"], subject=binding["entity"], sites=diag["sites"], method=binding["method"])
            projected[row["row"]] = project_evidence(row["public"], row["operand"], rec, "calibrated", diag["cutoffs"])

        # Published adjudications enter only after projection, including cases that never had a native read.
        grades = root / "verification/output"
        decisions = {(i, d["role"], tuple(d["chars"])): d for i, result in projected.items()
                     for d in result["decisions"]}
        for site in records(grades / "decision_sites.jsonl"):
            d = decisions.pop((site["row"], site["role"], tuple(site["chars"])))
            self.assertEqual((d["margin"], d["other_margin"], d["cutoff"]),
                             (site["margin"], site["competing"], site["cutoff"]))
            self.assertEqual(d["selected"], site["gold"])
            if d["selected"] != site["selected"]:
                self.assertEqual(d["reason"], "status_cutoff_tie")
        self.assertFalse(decisions)
        for grade in records(grades / "grades.jsonl"):
            for field in projected[grade["row"]]["evidence"]:
                if grade["gold"][field["role"]] is None:
                    self.assertEqual((field["spans"], field["state"]), ([], "missing"))

    @unittest.skipUnless(os.getenv("RA_STATUS_TRANSFER_DIR"), "set RA_STATUS_TRANSFER_DIR for source replay")
    def test_earlier_transfer_citations_values_and_states(self):
        root = Path(os.environ["RA_STATUS_TRANSFER_DIR"])
        manifest = json.loads((root / "public-manifest.json").read_bytes())
        observations = {}
        for path in (root / "run/subjects").glob("*.json"):
            obs = json.loads(path.read_bytes())
            self.assertEqual(obs["method"], manifest["source_freeze"])
            observations[obs["public"]["doc_id"], obs["subject"]] = obs
        inputs = json.loads((root / "run/operands.json").read_bytes())
        for op, original in zip(inputs["ops"], records(root / "result/calibrated.jsonl"), strict=True):
            request = op["public"]
            obs = observations[request["doc_id"], op["downstream"]["subject"]]
            projected = project_evidence(request, op, obs, "calibrated", manifest["cutoffs"])
            # Compare all emitted ranges and codes, including previously misclassified shipping notes.
            self.assertEqual({k: projected[k] for k in original}, original)
