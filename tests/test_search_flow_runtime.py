"""Exercise search control against scripted native decisions and a compiled evidence flow."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35 import search

if __package__:
    from . import test_search_runtime as fixture
else:
    import test_search_runtime as fixture


def check(source="cue", claim="The proposed location is {cue}."):
    return dict(op="check", name="verdict", source=source, claim=claim)


def retry(limit):
    return dict(op="retry", read="cue", check="verdict", state="insufficient", limit=limit)


def branch(ref, state, label):
    return dict(op="if", ref=ref, state=state, label=label)


def label(name):
    return dict(op="label", label=name)


def result(name):
    return dict(op="return", name=name)


def fields(*rows):
    return [fixture.emission(first, rest) for first, rest in rows]


def events(out, op):
    return [event for event in out["trace"] if event["op"] == op]


def evidence_ops(*verdicts):
    def collect(native, packet, parts):
        sources = []
        for artifact, span_only in parts:
            address = artifact["address"]
            text = packet["notes"][address]
            if span_only:
                start, end = artifact["value_span"]
                text = text[start:end]
            sources.append(dict(address=address, text=text))
        return dict(kind="evidence_set", sources=sources, handoff={})

    ops = Mock()
    ops.collect_evidence.side_effect = collect
    ops.check_claim.side_effect = [dict(value=state) for state in verdicts]
    return ops


class FlowTests(unittest.TestCase):
    def test_retry_replays_only_pair_and_later_unread_sees_all_attempts(self):
        native = Mock()
        native.read.side_effect = fields((" D", ": harbor{cue}\n"), (" Z", ": morning\n"),
                                         (" A", ": evening\n"), (" B", ": Friday\n"))
        ops = evidence_ops("insufficient", "supported")
        steps = [fixture.read("held"), fixture.read("cue", "relation", ["held"], key="time for {held}"),
                 check(claim="{held} opens in the {cue}."), retry(2), fixture.read("last", "unread"),
                 result("verdict")]
        packet = fixture.request({"Z": "First report", "A": "Second report", "B": "Schedule", "D": "Location"})
        out = search._execute(steps, packet, native, evidence_ops=ops)
        self.assertEqual((out["status"], out["value"], out["address"]), ("returned", "supported", None))
        first, second = events(out, "check")
        self.assertEqual([e["attempt"] for e in (first, second)], [1, 2])
        self.assertEqual([e["evidence"]["sources"] for e in (first, second)],
                         [[dict(address="Z", text="First report")], [dict(address="A", text="Second report")]])
        self.assertEqual(second["rendered_claim"], "harbor{cue} opens in the evening.")
        self.assertEqual(out["artifacts"]["held"]["address"], "D")
        self.assertEqual(out["artifacts"]["cue"]["address"], "A")
        _, initial, again, last = events(out, "read")
        self.assertEqual(initial["prompt"], again["prompt"])
        self.assertEqual(again["eligible"], ["A", "B", "D"])
        _, suffixes = native.read.call_args_list[2].args[4]
        self.assertEqual([s.splitlines()[0] for s in suffixes],
                         ["Candidate: " + packet["notes"][a] for a in again["eligible"]])
        self.assertEqual((last["prior_read_addresses"], last["eligible"]), (["D", "Z", "A"], ["B"]))
        self.assertEqual([e["retried"] for e in events(out, "retry")], [True, False])

    def test_read_status_selects_branch_and_early_return(self):
        steps = [fixture.read("cue"), branch("cue", "ok", "done"), branch("cue", "invalid", "recover"),
                 dict(op="ground", name="fallback", question="What was requested?"), result("fallback"),
                 label("recover"), fixture.read("other", "unread"), result("other"), label("done"), result("cue")]
        for notes, script, visited, expected in [
            ({}, [], ["empty", "empty"], "question"),
            ({"B": "bad field", "A": "other"}, fields((" B", ": no terminator"), (" A", ": recovered\n")),
             ["invalid", "invalid"], "recovered"),
            ({"A": "answer"}, fields((" A", ": answer\n")), ["ok"], "answer"),
        ]:
            with self.subTest(expected=expected):
                native = Mock()
                native.read.side_effect = script
                native.ground.return_value = fixture.emission("ques", "tion\n")
                out = search._execute(steps, fixture.request(notes), native)
                self.assertEqual((out["status"], out["value"]), ("returned", expected))
                self.assertEqual([e["observed"] for e in events(out, "if")], visited)
                self.assertEqual(native.read.call_count, len(script))
                if expected == "recovered":
                    bad, other = events(out, "read")
                    self.assertEqual((bad["selected_address"], bad["source_text"]), ("B", "bad field"))
                    self.assertEqual((other["prior_read_addresses"], other["eligible"]), (["B"], ["A"]))
                if expected != "question":
                    native.ground.assert_not_called()

    def test_unread_retry_excludes_both_prior_stages_and_this_pair(self):
        native = Mock()
        native.read.side_effect = fields((" A", ": held\n"), (" B", ": morning\n"), (" Z", ": evening\n"))
        steps = [fixture.read("held"), fixture.read("cue", "unread"), check(),
                 dict(retry(1), state="contradicted"), result("cue")]
        out = search._execute(steps, fixture.request({"Z": "later", "A": "context", "B": "earlier"}),
                              native, evidence_ops=evidence_ops("contradicted", "supported"))
        self.assertEqual((out["status"], out["address"], out["value"]), ("returned", "Z", "evening"))
        self.assertEqual([e["eligible"] for e in events(out, "read")], [["Z", "A", "B"], ["Z", "B"], ["Z"]])
        self.assertEqual(events(out, "retry")[-1]["attempted_addresses"], ["B", "Z"])

    def test_malformed_retry_clears_stale_value_and_verdict(self):
        native = Mock()
        native.read.side_effect = fields((" A", ": first\n"), (" B", ": unfinished"))
        ops = evidence_ops("insufficient")
        steps = [fixture.read("cue"), check(), retry(1), branch("cue", "invalid", "failed"),
                 result("cue"), label("failed"), result("verdict")]
        out = search._execute(steps, fixture.request({"B": "second", "A": "first", "Z": "third"}),
                              native, evidence_ops=ops)
        self.assertNotIn("cue", out["artifacts"])
        self.assertEqual(out["value"], "insufficient")
        last = events(out, "check")[-1]
        self.assertEqual((last["read_status"], last["selected_address"], last["reason"], last["evidence"]),
                         ("invalid", "B", "unterminated_at_budget", None))
        self.assertEqual(events(out, "retry")[-1]["reason"], "limit_reached")
        ops.check_claim.assert_called_once()
        ops.collect_evidence.assert_called_once()

    def test_failed_attempts_stop_on_exhaustion_or_no_address(self):
        steps = [fixture.read("cue"), check(), retry(10**15), result("verdict")]
        for notes, script, selected, reason in [
            ({}, [], [], "empty_candidate_pool"),
            ({"A": "one"}, fields(("!", ": broken\n")), [], "invalid_generated_note_label"),
            ({"A": "one", "Z": "two"}, fields((" Z", ": cut off"), (" A", ": cut off")),
             ["Z", "A"], "empty_candidate_pool"),
            ({"A": "one", "Z": "two"}, fields((" Z", ": cut off"), (" Z", ": tried again\n")),
             ["Z"], "ineligible_generated_note_label"),
        ]:
            with self.subTest(reason=reason, selected=selected):
                native = Mock()
                native.read.side_effect = script
                ops = evidence_ops()
                out = search._execute(steps, fixture.request(notes), native, evidence_ops=ops)
                self.assertEqual((out["status"], out["value"]), ("returned", "insufficient"))
                end = events(out, "retry")[-1]
                self.assertEqual((end["retried"], end["reason"], end["attempted_addresses"]),
                                 (False, reason, selected))
                self.assertEqual(native.read.call_count, len(script))
                ops.check_claim.assert_not_called()
                ops.collect_evidence.assert_not_called()

    def test_skipped_handler_and_attempted_use_preserve_original_failure(self):
        source = fixture.read("cue", "unread")
        ready = [fixture.read("held"), source]
        # The jump bypasses the only handler for cue.
        skip = ready + [branch("held", "ok", "done"), branch("cue", "empty", "done"),
                        result("held"), label("done"), dict(op="ground", name="extra", question="Extra?"),
                        result("held")]
        for tail in [
            [result("cue")], [fixture.read("more", using=["cue"]), result("held")],
            [dict(op="collect", name="refs", sources=["cue"]), result("refs")],
            [check(source="held"), result("verdict")],
        ]:
            steps = ready + [branch("cue", "ok", "ok"), *tail, label("ok"), result("held")]
            self.assert_empty_read(steps)
        self.assert_empty_read(skip)

    def assert_empty_read(self, steps):
        native = Mock()
        native.read.side_effect = fields((" A", ": one\n"))
        out = search._execute(steps, fixture.request({"A": "one"}), native, evidence_ops=evidence_ops())
        self.assertEqual((out["status"], out["failed_stage"], out["reason"]), ("empty", "cue", "empty_candidate_pool"))
        self.assertEqual(list(out["artifacts"]), ["held"])
        native.read.assert_called_once()
        native.ground.assert_not_called()

    def test_verdict_and_generated_text_can_feed_later_scalar_operands(self):
        native = Mock()
        native.read.side_effect = fields((" A", ": clue\n"), (" B", ": ready\n"))
        ops = evidence_ops("contradicted")
        ops.write_evidence.return_value = dict(value="{verdict}")
        steps = [fixture.read("cue"), dict(op="collect", name="refs", sources=["cue"]), check(source="refs"),
                 dict(op="write", name="answer", instruction="Copy {verdict}.", source="refs"),
                 fixture.read("next", "relation", ["verdict", "answer"], key="{verdict}: {answer}"), result("next")]
        packet = fixture.request({"A": "clue", "B": "ready"})
        out = search._execute(steps, packet, native, evidence_ops=ops)
        evidence = out["artifacts"]["refs"]
        ops.check_claim.assert_called_once_with(native, "The proposed location is clue.", evidence)
        ops.write_evidence.assert_called_once_with(native, packet["question"], "Copy {verdict}.", evidence)
        self.assertEqual(events(out, "read")[-1]["relation_key"], "contradicted: {verdict}")

    def test_operator_and_backend_errors_remain_errors(self):
        steps = [fixture.read("cue"), check(), retry(2), result("verdict")]
        for error in ("unknown verdict", "missing handoff", "backend error", "missing emission", "wrong label"):
            with self.subTest(error=error):
                native = Mock()
                native.read.side_effect = fields((" A", ": first\n"))
                ops = evidence_ops("other")
                if error == "missing handoff":
                    ops.collect_evidence.side_effect = None
                    ops.collect_evidence.return_value = {"kind": "evidence_set", "sources": []}
                elif error == "backend error":
                    ops.check_claim.side_effect = ValueError("nonfinite score")
                elif error == "missing emission":
                    native.read.side_effect = [dict(first_raw=" A")]
                elif error == "wrong label":
                    native.read.side_effect = [dict(fixture.emission(" A", ": first\n"), selection={"address": "B"})]
                with self.assertRaises(ValueError):
                    search._execute(steps, fixture.request({"A": "first", "B": "second"}), native,
                                    evidence_ops=ops)
                native.read.assert_called_once()


class OffsetTokenizer(fixture.FixtureTokenizer):
    pieces = fixture.FixtureTokenizer.pieces + ("Unknown", ": harbor", "harbor", "<|im_end|>", "<|im_start|>")
    is_fast = True

    def convert_tokens_to_ids(self, tokens):
        return [self.pieces.index(token) for token in tokens]

    def __call__(self, text, *, add_special_tokens, truncation, return_offsets_mapping):
        if add_special_tokens or truncation or not return_offsets_mapping:
            raise AssertionError("The handoff must use the complete original encoding")
        ids = self.encode(text)
        offsets = []
        start = 0
        for token in ids:
            piece = self.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            offsets.append([start, start + len(piece)])
            start += len(piece)
        return dict(input_ids=ids, offset_mapping=offsets)


@unittest.skipUnless(fixture.QWEN, "requires Qwen extras, no checkpoint")
class NativeFlowTests(unittest.TestCase):
    def test_direct_subset_masks_positive_excluded_and_nonlabel_logits(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = fixture.NativeTests().engine([{2: 20, 77: 100, 3: -8, 1: -8}, {4: 1}, {0: 1}])
        notes = {"A": "excluded", "B": "first eligible", "Z": "second eligible"}
        out = NativeSearch(engine).read("Note", notes, "direct", ["B", "Z"], None)
        choice = out["selection"]
        self.assertEqual((choice["unrestricted"]["token"], choice["address"], choice["lead_over_runner_up"]),
                         (77, "B", 0))
        self.assertEqual((out["first_raw"], engine.body.calls[1][1]), (" B", [engine.encode("Note") + [3]]))

    def test_relation_subset_scores_matching_suffixes_and_hands_off_winner(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        for suffixes, winner, token in [
            (["xyz", "ba"], "Z", 1), (["bba", "a"], "B", 3), (["!", "xyz", "ba"], "Z", 1)
        ]:
            with self.subTest(suffixes=suffixes):
                engine = fixture.NativeTests().engine([{4: 1}, {0: 1}])
                native = NativeSearch(engine)
                notes = {"A": "excluded", "B": "first eligible", "Z": "second eligible"}
                out = native.read("Note", notes, "relation", ["B", "Z"], ("prefix", suffixes))
                selection = out["selection"]
                self.assertEqual([c["label"] for c in selection["candidates"]], ["B", "Z"])
                self.assertEqual(selection["suffixes"], suffixes[-2:])
                self.assertLess(selection["winner_margin"], 0)
                self.assertEqual((selection["address"], out["first_raw"]), (winner, " " + winner))
                self.assertEqual(engine.body.calls[-2][1], [engine.encode("Note") + [token]])

    def test_invalid_eligible_pool_rejected_before_forward(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = fixture.NativeTests().engine([])
        native = NativeSearch(engine)
        for eligible in ([], ["Z"], ["A", "A"], ["B", "A"], {"A"}):
            with self.subTest(eligible=eligible), self.assertRaisesRegex(ValueError, "eligible subset"):
                native.read("Note", {"A": "one", "B": "two"}, "direct", eligible, None)
        for scorer in (None, ("prefix", "x"), ("prefix", [])):
            with self.subTest(scorer=scorer), self.assertRaises(ValueError):
                native.read("Note", {"A": "one", "B": "two"}, "relation", ["B"], scorer)
        self.assertFalse(engine.body.calls)

    def run_program(self, checks, projections):
        import torch

        from residual_assembly.compiler import build_plan, compile_program
        from residual_assembly.runtime import qexec

        root = Path(__file__).parent / "fixtures" / "search"
        packet = root / "reports.json"
        plan = build_plan(compile_program(root / "verify-proposal.ra"))
        self.assertEqual(plan["target"], "qwen.search")
        engine = fixture.NativeTests().engine(projections)
        engine.tok = OffsetTokenizer()
        engine.encode = engine.tok.encode
        scores = []
        for surface in checks:
            row = torch.full((1, 256), -9.0)
            row[0, engine.encode(surface)[0]] = -1
            scores.append(row)
        engine.read = Mock(side_effect=scores)
        with TemporaryDirectory() as scratch:
            binary = Path(scratch) / "program.tqc"
            binary.write_text(json.dumps(plan), encoding="utf-8")
            argv = ["ra-run", str(binary), "--prompt-file", str(packet), "--model", "fixture"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as stdout, patch(
                "residual_assembly.backends.qwen35.engine.Engine", return_value=engine
            ) as factory:
                qexec.main()
            factory.assert_called_once()
        self.assertEqual(engine.read.call_count, len(checks))
        return json.loads(stdout.getvalue())

    def test_compiled_fixture_retries_then_writes_from_selected_slices(self):
        # The second address projection favors excluded A. B wins the negative tie with Z in packet order.
        out = self.run_program(["Unknown", "Yes"], [
            {2: 10}, {8: 1}, {0: 1}, {2: 20, 3: -8, 1: -8}, {8: 1}, {0: 1}, {9: 1}, {0: 1}
        ])
        self.assertEqual((out["status"], out["value"], out["id"]), ("returned", "harbor", "meeting"))
        self.assertEqual([e["selected_address"] for e in events(out, "read")], ["A", "B"])
        self.assertEqual([e["value"] for e in events(out, "check")], ["insufficient", "supported"])
        evidence = out["artifacts"]["citations"]
        note = "Café group meets at the harbor."
        self.assertEqual([s["text"] for s in evidence["sources"]], ["harbor", note, "harbor"])
        self.assertEqual([s["address"] for s in evidence["sources"]], ["B"] * 3)
        witness = evidence["handoff"]["witnesses"][0]
        self.assertEqual(witness["utf8_bytes"], [len("Café group meets at the ".encode()), len(note.encode()) - 1])
        writer, = events(out, "write")
        self.assertEqual(writer["sources"], evidence["sources"])
        self.assertEqual(writer["token_ids"], [9, 0])
        self.assertIn(note, writer["prompt"])
        self.assertNotIn("the harbor clerk", writer["prompt"])
        self.assertNotIn("The train", writer["prompt"])

    def test_compiled_fixture_returns_typed_evidence_and_stops_before_writer(self):
        out = self.run_program(["No"], [{2: 10}, {8: 1}, {0: 1}])
        evidence = out["value"]
        self.assertEqual((out["status"], out["address"], evidence["kind"]), ("returned", None, "evidence_set"))
        self.assertEqual(evidence, out["artifacts"]["citations"])
        self.assertEqual([s["text"] for s in evidence["sources"]], ["harbor", "Ask the harbor clerk.", "harbor"])
        self.assertEqual(events(out, "write"), [])
        self.assertEqual(len(events(out, "read")), 1)
