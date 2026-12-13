"""Reached interpreter boundaries, independent of model weights and trace replay."""

from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from residual_assembly.backends.qwen35 import search
from residual_assembly.compiler import build_plan, compile_program, evidence_plan, policy_plan, search_plan
from residual_assembly.runtime import evidence, policy
from residual_assembly.runtime.handoffs import Projection, handoffs


ROOT = Path(__file__).resolve().parents[1]
PACKET = {"question": "Which color?", "notes": {"A": "old blue", "D": "new green"}}


def emission(label, tail):
    return dict(raw_text=label + tail, first_raw=label)


def search_program(body):
    return search_plan.parse("target qwen.search\n" + body)


def policy_program(body):
    return policy_plan.parse(["target qwen.policy", "policy longmem", *body.splitlines()])


class InterpreterHandoffs(unittest.TestCase):
    def test_read_to_read_rebinds_only_text_and_preserves_source_selection(self):
        program = search_program('read a = "First?"\nread b = "Next?" using a from unread\nreturn b')
        reader = Mock()
        reader.read.side_effect = [emission(" A", ": blue\n"), emission(" D", ": green\n")]
        originals = []

        def rewrite(edge):
            if (edge.frame.pc, edge.frame.op, edge.phase) == (0, "read", "after"):
                self.assertIs(edge.frame.request, PACKET)
                originals.append(edge.frame.artifacts["a"])
                return Projection("old")

        with handoffs(rewrite, name="rewrite") as receipts:
            result = search.execute(program, PACKET, reader)
        self.assertEqual(reader.read.call_count, 2)
        next_prompt, _, _, eligible, _ = reader.read.call_args.args
        self.assertIn("a: old\nSource text: old blue", next_prompt)
        self.assertEqual(eligible, ["D"])
        self.assertEqual(originals[0]["value"], "blue")
        self.assertEqual(result["artifacts"]["a"], dict(originals[0], value="old", value_span=[0, 3]))
        self.assertEqual(result["trace"][0]["value"], "blue")
        self.assertEqual([(r["op"], r["phase"], r["handler"], r["owner"]) for r in receipts],
                         [("read", "after", "rewrite", "host")])

    def test_native_text_can_repair_a_field_only_at_its_original_source(self):
        program = search_program('read r = "Which?"\nif r is ok goto found\nreturn r\nfound:\nreturn r')
        reader = Mock()
        reader.read.return_value = emission(" D", ": unfinished")
        changes = []

        def repair(edge):
            if (edge.frame.op, edge.phase) in (("read", "after"), ("ground", "after")) and edge.value is None:
                changes.append((edge.projectable, edge.details["status"]))
                return Projection("green")

        with handoffs(repair, name="repair"):
            result = search.execute(program, PACKET, reader)
        reader.read.assert_called_once()
        self.assertEqual((result["value"], result["address"]), ("green", "D"))
        self.assertEqual(result["artifacts"]["r"]["value_span"], [4, 9])
        self.assertEqual(result["trace"][0]["status"], "invalid")
        self.assertEqual(result["trace"][0]["effective"]["owner"], "host")
        self.assertTrue(result["trace"][1]["taken"])
        for bad in [emission(" Z", ": unknown\n"), dict(emission("!", ": text\n"), selected_address="D")]:
            reader.read.return_value = bad
            with handoffs(repair, name="repair"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                search.execute(program, PACKET, reader)
        reader.ground.return_value = emission("?", "")
        with handoffs(repair, name="repair"):
            result = search.execute(search_program('ground x = "Which?"\nreturn x'), PACKET, reader)
        self.assertEqual(result["value"], "green")
        self.assertIsNone(result["address"])
        self.assertEqual(result["artifacts"]["x"]["source_text"], PACKET["question"])
        self.assertEqual(changes, [(True, "invalid"), (False, "invalid"),
                                   (False, "invalid"), (True, "invalid")])

    def test_invalid_read_retry_exposes_only_reached_calls_and_nested_collection(self):
        program = search_program('read r = "Which?"\ncheck v = input.question against r\n'
                                 'retry r if v is insufficient up to 1\nif v is supported goto yes\n'
                                 'ground other = "Missing?"\nreturn other\nyes:\nreturn r')
        reader, ops = Mock(), Mock()
        reader.read.side_effect = [emission(" A", ": unfinished"), emission(" D", ": green\n")]
        cited = dict(kind="evidence_set", sources=[], handoff={})
        ops.collect_evidence.return_value = cited
        ops.check_claim.return_value = dict(value="supported")
        events = []
        with handoffs(events.append, name="observe"):
            result = search.execute(program, PACKET, reader, evidence_ops=ops)
        self.assertEqual(result["value"], "green")
        self.assertEqual(reader.read.call_count, 2)
        reader.ground.assert_not_called()
        ops.collect_evidence.assert_called_once()
        ops.check_claim.assert_called_once_with(reader, PACKET["question"], cited)
        top = [e for e in events if e.frame.parent is None and e.phase == "after"]
        self.assertEqual([e.frame.op for e in top],
                         ["read", "check", "retry", "read", "check", "retry", "if", "label", "return"])
        self.assertEqual([(e.frame.pc, e.details["status"], e.details["attempt"], e.details["selected_address"])
                          for e in top if e.frame.op == "read"], [(0, "invalid", 1, "A"), (0, "ok", 2, "D")])
        self.assertEqual([e.value for e in top if e.frame.op == "retry"], [True, False])
        self.assertEqual([e.frame.op for e in events if e.phase == "before" and e.frame.parent],
                         ["read_field", "read_field", "collect_evidence", "check_claim"])
        checked, = [e for e in events if e.phase == "before" and e.frame.op == "check_claim"]
        self.assertEqual(checked.frame.parent.id, top[4].frame.id)
        self.assertIs(checked.details, cited)
        self.assertEqual(len({e.frame.id for e in events if e.phase == "before"}), len(events) // 2)

    def test_memory_write_return_and_unavailable_boundaries(self):
        program = search_program('ground seed = "Which?"\nread r = "Which?" using seed\ncollect c = r\n'
                                 'store c at D\nrecall kept from D\nwrite answer = "Copy." from kept\nreturn answer')
        reader, ops, bank = Mock(), Mock(), Mock()
        reader.ground.return_value = emission(" blue", "\n")
        reader.read.return_value = emission(" D", ": green\n")
        stored = dict(kind="evidence_set", sources=[], handoff={})
        recalled = dict(stored)
        bank.recall.return_value = recalled
        ops.collect_evidence.return_value = stored
        ops.write_evidence.return_value = dict(value="green")
        events = []

        def writer(edge):
            events.append(edge)
            if (edge.frame.op, edge.phase) == ("write", "before"):
                self.assertIs(edge.frame.artifacts["kept"], recalled)
                return Projection("Use the retained citation.")
            if (edge.frame.op, edge.phase) == ("write", "after"):
                return Projection("")

        with patch("residual_assembly.backends.qwen35.search_evidence_memory.EvidenceMemory", return_value=bank):
            with handoffs(writer, name="writer"):
                result = search.execute(program, PACKET, reader, evidence_ops=ops)
            bank.store.assert_called_once_with(stored, "D")
            bank.recall.assert_called_once_with("D")
            ops.write_evidence.assert_called_once_with(reader, PACKET["question"], "Use the retained citation.", recalled)
            self.assertEqual(result["value"], "")
            self.assertEqual(result["trace"][-2]["value"], "green")
            self.assertEqual([e.frame.op for e in events if e.phase == "after" and e.frame.parent is None],
                             [s["op"] for s in program["search_steps"]])
            self.assertEqual([e.frame.op for e in events if e.phase == "after" and e.frame.parent],
                             ["ground_field", "read_field"])
            events.clear()
            bank.recall.return_value = None
            with handoffs(events.append, name="absent"):
                result = search.execute(search_program("recall r from D\nreturn r"), PACKET, reader)
            self.assertEqual(result["status"], "empty")
            self.assertEqual([(e.frame.op, e.phase) for e in events], [("recall", "before"), ("recall", "after")])
            self.assertEqual(events[-1].details["reason"], "empty_memory_slot")

    def test_installed_policy_recurses_and_supplied_boolean_controls_guarded_return(self):
        from residual_assembly.policies._longmem import operations

        # This published port calls a second compiled policy, which usually returns
        # early for this question. A typed projection lets it reach its scalar read.
        program = policy_program("input row: json\nlet out = gated_scalar(row)\nreturn out")
        reader = Mock()
        reader.read.return_value = emission(" D", ": green\n")
        nested = search_program('read fact = "Which?"\nreturn fact')
        provider = Mock()
        provider.search.side_effect = lambda path, packet: search.execute(nested, packet, reader)["value"]
        events = []
        packet = dict(row=PACKET)

        def enable(edge):
            events.append(edge)
            if (edge.frame.op, edge.phase) == ("historical_measure", "after"):
                return Projection(True)

        with operations.supplied_reads(provider), handoffs(enable, name="enable") as receipts:
            result = policy.execute(program, packet)
        self.assertEqual(result["value"], "green")
        provider.search.assert_called_once()
        reader.read.assert_called_once()
        fact = next(e for e in events if (e.frame.op, e.phase) == ("read", "after"))
        self.assertEqual(fact.frame.parent.op, "scalar_read")
        self.assertEqual(fact.frame.parent.parent.op, "gated_scalar")
        self.assertIs(fact.frame.parent.parent.request, packet)
        self.assertEqual(fact.frame.request, PACKET)  # Ordinary port isolation deep-copies input arguments.
        self.assertEqual([r["owner"] for r in receipts], ["host"])
        guard, = [e for e in events if e.frame.op == "return" and "unless" in e.frame.instruction and e.phase == "after"]
        self.assertEqual(guard.details, {"taken": False})
        with operations.supplied_reads(provider):
            self.assertIsNone(policy.execute(program, packet)["value"])
        provider.search.assert_called_once()

    def test_policy_arguments_full_values_select_and_scope_unwinding(self):
        program = policy_program("input flag: bool\ninput a: text\ninput b: text\n"
                                 "let x = select(flag,a,b)\nreturn x if flag\nreturn b")
        packet = dict(flag=True, a="a" * 6000, b="small")
        seen = []

        def select(edge):
            if edge.frame.op == "select" and edge.phase == "before":
                self.assertIs(edge.value[1], packet["a"])
                return Projection((False, *edge.value[1:]))

        with handoffs(select, name="select_port"):
            self.assertEqual(policy.execute(program, packet)["value"], "small")
            with handoffs(seen.append, name="observe"):
                result = policy.execute(program, packet)
            self.assertEqual(policy.execute(program, packet)["value"], "small")
        self.assertIn("value_summary", result["trace"][0])
        self.assertEqual(seen[-1].value, packet["a"])
        self.assertEqual(policy.execute(program, packet)["value"], packet["a"])
        for phase, invalid in [("before", ["bool", "ok", "ok"]), ("after", False)]:
            with handoffs(lambda e: Projection(invalid) if (e.frame.op, e.phase) == ("select", phase) else None,
                          name="invalid"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                policy.execute(program, packet)

    def test_branch_projection_cannot_name_a_label_and_errors_do_not_resume(self):
        program = search_program('read x = "Which?"\nif x is ok goto done\nreturn x\ndone:\nreturn x')
        reader = Mock()
        reader.read.return_value = emission(" D", ": green\n")
        events = []

        def illegal(edge):
            events.append(edge)
            if edge.frame.op == "if" and edge.phase == "before":
                return Projection("done")

        with handoffs(illegal, name="invalid"), self.assertRaisesRegex(ValueError, "Invalid projection"):
            search.execute(program, PACKET, reader)
        self.assertEqual((events[-1].frame.op, events[-1].phase), ("if", "error"))
        reader.read.side_effect = RuntimeError("failed backend")
        events.clear()
        with handoffs(events.append, name="observe"), self.assertRaisesRegex(RuntimeError, "failed backend"):
            search.execute(program, PACKET, reader)
        self.assertEqual([(e.frame.op, e.phase) for e in events[-2:]], [("read_field", "error"), ("read", "error")])

    def test_evidence_abstention_and_standalone_call(self):
        writer = compile_program(ROOT / "examples/evidence/semantic-writer.ra")
        req = dict(doc_id="d", question="When?", document="Friday.", candidates=[[0, 7]])
        deployment = Mock()
        deployment.bind.return_value = dict(public=req)
        deployment.select.return_value = {"reason": "unresolved"}
        events = []
        with handoffs(events.append, name="observe"):
            result = evidence.execute(writer, req, deployment=deployment)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual([e.frame.op for e in events if e.phase == "after"], ["bind", "select"])
        self.assertIs(events[-1].value, deployment.select.return_value)
        deployment.write.assert_not_called()
        events.clear()
        with handoffs(events.append, name="observe"):
            field = evidence.execute(evidence_plan.parse("target qwen.evidence\nreconcile fields"),
                                     dict(role="weekday", quotes=[], field=None))
        self.assertEqual([e.phase for e in events], ["before", "after"])
        self.assertIs(events[-1].value, field)
        self.assertEqual(field["state"], "abstain")


    def test_semantic_writer_has_one_fused_write_and_preserves_validated_spans(self):
        req = dict(doc_id="d", question="When?", document="Friday.", candidates=[[0, 7]])
        roles = ["weekday", "status"]
        operand = dict(public=req, downstream=dict(subject="Lamp", ordered_roles=roles))
        digest = sha256(req["document"].encode()).hexdigest()
        source = dict(public=req, entity="Lamp", doc_id="d", document_sha256=digest, ordered_roles=roles,
                      selections=[], encoding=dict(input_ids=[7], offset_mapping=[[0, 7]]))
        deployment = Mock()
        deployment.bind.return_value = operand
        deployment.select.return_value = source
        deployment.write.return_value = dict(status="abstained", reason="no donor", result=None)
        plan = compile_program(ROOT / "examples/evidence/semantic-writer.ra")
        self.assertEqual(plan["evidence_program"][-2:], ["evidence.field", "evidence.receive"])
        events = []
        with handoffs(events.append, name="observe"):
            result = evidence.execute(plan, req, deployment=deployment)
        before = [e for e in events if e.phase == "before"]
        self.assertEqual([e.frame.op for e in before], ["bind", "select", "evidence.handoff", "write"])
        writer = before[-1]
        self.assertEqual(writer.frame.instruction["fused"], ["evidence.field", "evidence.receive"])
        self.assertIs(writer.frame.request, req)
        self.assertIs(writer.frame.artifacts["source"], source)
        self.assertIs(writer.frame.artifacts["operand"], operand)
        self.assertIs(writer.frame.artifacts["handoff"], result["input"])
        self.assertIs(deployment.write.call_args.args[1], writer.value)
        self.assertIs(writer.value, result["input"]["ordered_spans"])
        self.assertEqual(events[-1].value["status"], "abstained")

    def test_lowering_has_no_runtime_macro_or_fused_lookup_opcode_edges(self):
        readable = compile_program(ROOT / "examples/bindings/lookup-functions.ra")
        macros = compile_program(ROOT / "tests/fixtures/dialects/lookup-functions.tq")
        self.assertEqual(build_plan(readable), build_plan(macros))
        self.assertEqual(readable, dict(occurrence="predecessor", finish="return_lf"))
        self.assertEqual(build_plan(readable)["kernel"], "source_word_lookup")
        lowered = compile_program(ROOT / "examples/challenges/complete-pairs.ra")
        self.assertEqual([s[0] for s in lowered["counter_ops"]], ["decjz", "decjz", "inc", "halt"])
