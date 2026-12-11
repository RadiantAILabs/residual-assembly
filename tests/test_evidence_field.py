"""The fixtures stand in for complete native streams at the frozen writer port."""

from copy import deepcopy
from hashlib import sha256
import unittest

from residual_assembly.operators.evidence_field import reconcile_field, verify_field_donor


def stream(role, body, *, first=None, payload=b"\x00\x40", eos=False):
    # Give each synthetic token piece a stable ID, including its leading space.
    words = body.split()
    if first is None:
        first = " " + (words[0].strip(",.:") if words else "")
    end = "<|endoftext|>" if eos else "\n"
    line = " " + body
    assert line.startswith(first)
    pieces = [first, line[len(first):], end]
    ids = [int.from_bytes(sha256(piece.encode()).digest()[:2], "big") for piece in pieces if piece]
    text = line + end
    return dict(role=role, text=text, stop="eos" if eos else "newline",
                token_ids=ids, greedy_trace=[{"winner": token} for token in ids],
                first_decision={"winner_id": ids[0], "winner": first},
                state_sha256=sha256(payload).hexdigest())


class ReconciliationTests(unittest.TestCase):
    def assertAbstain(self, result, reason=None):
        self.assertEqual(result["state"], "abstain")
        self.assertIsNone(result["value"])
        self.assertIsNone(result["donor"])
        self.assertTrue(result["reason"])
        if reason is not None:
            self.assertEqual(result["reason"], reason)

    def test_native_reducer_is_preferred_for_every_value(self):
        values = {"status": ("pending", "approved"),
                  "weekday": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")}
        for role, codes in values.items():
            for code in codes:
                with self.subTest(role=role, code=code):
                    quote = stream(role, code)
                    field = stream(role, code, payload=b"\x01\x02", eos=True)
                    result = reconcile_field(role, [quote, quote], field)
                    self.assertEqual((result["state"], result["value"]), ("value", code))
                    self.assertEqual(result["donor"], dict(kind="field", index=None,
                                     state_sha256=field["state_sha256"], first_token_id=field["token_ids"][0]))
                    verify_field_donor(result, field, b"\x01\x02")

    def test_mixed_weekday_quote_recovers_its_own_first_state(self):
        quote = stream("weekday", "Monday, Final status: pending", payload=b"\x80\x3f")
        field = stream("weekday", "pending", payload=b"\x00\x40")
        originals = deepcopy((quote, field))
        result = reconcile_field("weekday", [quote], field)
        self.assertEqual(result, dict(role="weekday", state="value", value="Monday",
                         reason="recovered_from_typed_quote", donor=dict(kind="quote", index=0,
                         state_sha256=quote["state_sha256"], first_token_id=quote["token_ids"][0])))
        verify_field_donor(result, quote, b"\x80\x3f")
        with self.assertRaises(ValueError):
            verify_field_donor(result, field, b"\x00\x40")
        with self.assertRaises(ValueError):
            verify_field_donor(result, quote, b"\x00\x40")
        self.assertEqual((quote, field), originals)

    def test_roles_are_independent_of_requested_order(self):
        inputs = {
            "status": ([stream("status", "approved, Review weekday: Sunday")], stream("status", "Sunday")),
            "weekday": ([stream("weekday", "Sunday, Final status: approved")], stream("weekday", "Sunday")),
        }
        for order in [("status", "weekday"), ("weekday", "status")]:
            with self.subTest(order=order):
                decisions = {r: reconcile_field(r, *inputs[r]) for r in order}
                self.assertEqual(decisions["status"]["value"], "approved")
                self.assertEqual(decisions["status"]["donor"]["kind"], "quote")
                self.assertEqual(decisions["weekday"]["value"], "Sunday")
                self.assertEqual(decisions["weekday"]["donor"]["kind"], "field")

    def test_mixed_quote_in_reversed_order_needs_a_real_aligned_donor(self):
        for text in ["Final status: pending, Review weekday: Thursday", "pending, Thursday",
                     "Final permission: pending | Next review weekday: Thursday"]:
            quote = stream("weekday", text)
            with self.subTest(text=text):
                result = reconcile_field("weekday", [quote], stream("weekday", "Thursday"))
                self.assertEqual(result["donor"]["kind"], "field")
                wrong = stream("weekday", "pending")
                self.assertAbstain(reconcile_field("weekday", [quote], wrong), "no_matching_first_state")
                # A later agreeing quote has its own native first-decision state.
                other = stream("weekday", "Thursday", payload=b"\x01\x40")
                result = reconcile_field("weekday", [quote, other], wrong)
                self.assertEqual(result["donor"]["index"], 1)
                verify_field_donor(result, other, b"\x01\x40")

    def test_unknown_is_a_native_value_and_an_unknown_reading_adds_no_known_value(self):
        unknown = stream("status", "unknown")
        for quotes in [[], [unknown], [unknown, unknown], [stream("status", "Final status: unknown, Tuesday")]]:
            with self.subTest(quotes=quotes):
                result = reconcile_field("status", quotes, unknown)
                self.assertEqual((result["state"], result["value"]), ("unknown", "unknown"))
                verify_field_donor(result, unknown, b"\x00\x40")
        for quotes in [[], [unknown]]:
            self.assertAbstain(reconcile_field("status", quotes, stream("status", "approved")))
        supported = stream("status", "pending")
        for quotes in [[unknown, supported], [supported, unknown]]:
            result = reconcile_field("status", quotes, supported)
            self.assertEqual((result["state"], result["value"]), ("value", "pending"))
            self.assertAbstain(reconcile_field("status", quotes, unknown))

    def test_missing_wrong_slot_and_invalid_quotes_cannot_turn_into_unknown(self):
        field = stream("weekday", "unknown")
        for quotes in [None, "", {}, memoryview(b""), [None], [stream("status", "unknown")],
                       [stream("weekday", "pending")], [stream("weekday", "Final status: unknown")],
                       [stream("weekday", "")], [stream("weekday", "not Monday")]]:
            with self.subTest(quotes=quotes):
                self.assertAbstain(reconcile_field("weekday", quotes, field))
        for reduction in [None, stream("status", "unknown"), stream("weekday", "pending")]:
            self.assertAbstain(reconcile_field("weekday", [], reduction))
        with self.assertRaises(ValueError):
            reconcile_field("other", [], field)

    def test_conflict_and_unsupported_adjudication_abstain(self):
        for bodies, reduced in [
            (["Monday", "Tuesday"], "Monday"), (["Tuesday", "Monday"], "pending"),
            (["Monday, Monday, Tuesday"], "Tuesday"), (["conflict"], "conflict"),
            (["Wednesday"], "conflict"), (["Thursday"], "Friday"),
            (["Monday", "not Friday"], "pending"), (["Monday"], "invalid"),
            (["Weekday: unknown, Weekday: Monday"], "Monday"),
            (["Monday, Final status: Friday"], "pending"),
            (["Final status: Monday"], "Monday"), (["Tomorrow may be Monday"], "Monday"),
            (["unknown, pending"], "unknown"), (["Monday"], "Monday, Final status: pending"),
        ]:
            with self.subTest(bodies=bodies, reduced=reduced):
                quotes = [stream("weekday", body) for body in bodies]
                self.assertAbstain(reconcile_field("weekday", quotes, stream("weekday", reduced)))

    def test_prompt_and_ranked_alternatives_cannot_supply_a_value(self):
        quote = stream("weekday", "pending")
        field = stream("weekday", "pending")
        for native in [quote, field]:
            native["prompt"] = "Weekday evidence: Friday"
            native["first_decision"]["options"] = {"Friday": {"rank": 2}, "Saturday": {"rank": 3}}
        self.assertAbstain(reconcile_field("weekday", [quote], field), "wrong_role_quote")
        quote = stream("weekday", "Wednesday, Final status: pending")
        decision = reconcile_field("weekday", [quote], field)
        self.assertEqual(decision["value"], "Wednesday")
        self.assertEqual(decision["donor"]["first_token_id"], quote["token_ids"][0])
        self.assertNotEqual(decision["donor"]["first_token_id"], field["token_ids"][0])

    def test_read_job_and_winner_receipts(self):
        quote = stream("weekday", "Saturday")
        winner, stop = quote["token_ids"]
        for changes in [
            {"stop": "limit"}, {"text": " Saturday"}, {"text": " Saturday\nMonday"},
            {"stop": "eos"}, {"role": "status"}, {"token_ids": []}, {"greedy_trace": []},
            {"first_decision": None}, {"first_decision": {"winner": " Monday", "winner_id": winner}},
            {"first_decision": {"winner": " Saturday", "winner_id": winner + 1}},
            {"greedy_trace": [{"winner": winner + 1}, {"winner": stop}]},
        ]:
            with self.subTest(changes=changes):
                invalid = dict(quote, **changes)
                self.assertAbstain(reconcile_field("weekday", [invalid], quote))
                self.assertAbstain(reconcile_field("weekday", [quote], invalid))
        partial_token = stream("weekday", "Saturday", first=" Sat")
        self.assertAbstain(reconcile_field("weekday", [quote], partial_token), "no_matching_first_state")
        self.assertAbstain(reconcile_field("weekday", [partial_token], stream("weekday", "approved")),
                           "no_matching_first_state")

    def test_only_the_selected_native_state_is_transferable(self):
        field = stream("status", "approved")
        result = reconcile_field("status", [field], field)
        for alternate in [stream("weekday", "approved"), stream("status", "pending"),
                          stream("status", "approved", payload=b"\x02\x40")]:
            with self.subTest(alternate=alternate), self.assertRaises(ValueError):
                verify_field_donor(result, alternate, b"\x00\x40")
        for bad in [None, b"", b"\x00", b"\x01\x40"]:
            with self.subTest(payload=bad), self.assertRaises(ValueError):
                verify_field_donor(result, field, bad)
        for digest in [None, "", "0" * 63, "X" * 64]:
            self.assertAbstain(reconcile_field("status", [field], dict(field, state_sha256=digest)))
        abstained = reconcile_field("status", [field], stream("status", "unknown"))
        with self.assertRaises(ValueError):
            verify_field_donor(abstained, field, b"\x00\x40")
