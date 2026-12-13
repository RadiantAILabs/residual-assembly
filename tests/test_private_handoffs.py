"""Reach the private producer/consumer pairs and inspect the operands of the next call."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import test_search_runtime as fixture
    from .test_search_flow_runtime import OffsetTokenizer
else:
    import test_search_runtime as fixture
    from test_search_flow_runtime import OffsetTokenizer
from residual_assembly.backends.qwen35 import search
from residual_assembly.runtime.handoffs import Projection, handoffs


ROOT = Path(__file__).resolve().parents[1]
HAS_NATIVE = importlib.util.find_spec("residual_assembly.runtime.native_program") is not None
MODEL = os.getenv("RA_INTERPRETER_HANDOFF_CHECKPOINT")
ARCHIVE = os.getenv("RA_PRIVATE_WRITER_ARCHIVE")


def example():
    path = ROOT / "examples/handoffs/private_reads.py"
    spec = importlib.util.spec_from_file_location("private_reads", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(fixture.QWEN, "requires Qwen extras")
class PrivateSearch(unittest.TestCase):
    def test_native_address_goes_to_next_body_prefill(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        packet = fixture.request({"Z": "old", "A": "freely written"})
        for mode in ("direct", "unread", "relation"):
            with self.subTest(mode=mode):
                # Identical scorer suffix end tokens tie, selecting the first packet label.
                logits = [{4: 8}, {0: 2}]
                if mode != "relation":
                    logits.insert(0, {1: 10})
                engine = fixture.NativeTests().engine(logits)
                step = fixture.read("finding", mode, **({"key": "target"} if mode == "relation" else {}))
                calls = []
                prefix = []

                def reroute(edge):
                    if (edge.frame.op, edge.phase) == ("relation_prefix", "after"):
                        self.assertIs(edge.frame.request, packet)
                        self.assertIs(edge.frame.artifacts["engine"], engine)
                        self.assertEqual(edge.value.labels, tuple(packet["notes"]))
                        # A native suffix call may advance or reorder this owned cache.
                        with self.assertRaisesRegex(ValueError, "different engine"):
                            edge.value.fork(object())
                        copy = edge.value.fork(engine)
                        import torch
                        copy.reorder_cache(torch.tensor([0, 0]))
                        engine.body(torch.tensor([[5], [6]]), past_key_values=copy, use_cache=True)
                        prefix.append(edge.value)
                    if edge.frame.op == "read_address" and edge.phase == "before":
                        self.assertIs(edge.frame.request, packet)
                        self.assertEqual((edge.frame.parent.op, edge.value), ("read_field", "Z"))
                        self.assertEqual(edge.details["eligible"], ("Z", "A"))
                        self.assertEqual(edge.details["address_tokens"], (1,))
                        self.assertIs(edge.details["engine"], engine)
                        self.assertEqual(edge.details["consumer"]["name"], "read_phrase")
                        calls.append(len(engine.body.calls))
                        return Projection("A")

                with handoffs(reroute, name="address_change") as receipts:
                    result = search._execute([step, dict(op="return", name="finding")], packet, NativeSearch(engine))
                self.assertEqual(len(calls), 1)
                self.assertEqual([r["op"] for r in receipts], ["read_address"])
                read = result["trace"][0]
                self.assertEqual(read["selection"]["original"]["address"], "Z")
                self.assertEqual((result["address"], read["selection"]["address"]), ("A", "A"))
                self.assertEqual((read["source_text"], read["value_span"]), ("freely written", [0, 14]))
                self.assertEqual(engine.body.calls[calls[0]][:2], ("eager", [engine.encode(read["prompt"]) + [2]]))
                self.assertEqual(len(engine.body.calls), calls[0] + 2)
                if mode == "relation":
                    self.assertEqual(len(prefix), 1)
                    self.assertEqual(prefix[0].fork(engine).batch, 1)
                else:
                    self.assertEqual(read["generations"][0]["tokens"], [1])
                    self.assertEqual(calls, [1])

    def test_absent_or_excluded_label_rejected_before_value_read(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        for bad in ("A", "X", " Z", 1, ("Z",)):
            with self.subTest(bad=bad):
                engine = fixture.NativeTests().engine([{2: 10}, {4: 3}, {0: 1}, {1: 2}])
                packet = fixture.request({"A": "visited", "Z": "still eligible"})
                steps = [fixture.read("first"), fixture.read("next", "unread"), dict(op="return", name="next")]
                def reject(edge):
                    if (edge.frame.op, edge.phase, edge.frame.pc) == ("read_address", "before", 1):
                        self.assertEqual(edge.details["eligible"], ("Z",))
                        return Projection(bad)
                with handoffs(reject, name="ineligible") as receipts, self.assertRaisesRegex(ValueError, "Invalid projection"):
                    search._execute(steps, packet, NativeSearch(engine))
                self.assertFalse(receipts)
                self.assertEqual(len(engine.body.calls), 4)

    def test_empty_pool_has_no_inner_call_and_cache_is_observe_only(self):
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        engine = fixture.NativeTests().engine([{1: 10}, {4: 3}, {0: 1}])
        packet = fixture.request({"Z": "only note"})
        seen = []
        with handoffs(lambda e: seen.append((e.frame.op, e.phase, e.frame.pc)), name="observe"):
            out = search._execute([fixture.read("first"), fixture.read("next", "unread"), dict(op="return", name="next")],
                                  packet, NativeSearch(engine))
        self.assertEqual(out["status"], "empty")
        self.assertEqual([pc for op, phase, pc in seen if (op, phase) == ("read_address", "before")], [0])
        with handoffs(lambda e: Projection(e.value) if e.frame.op == "relation_prefix" and e.phase == "after" else None,
                      name="cache_replace"), self.assertRaisesRegex(ValueError, "Invalid projection"):
            NativeSearch(engine).read("Note", packet["notes"], "relation", ["Z"], ("prefix", ["suffix"]))
        self.assertEqual(len(engine.body.calls), 4)
        self.assertEqual(engine.body.config._attn_implementation, "eager")

    def test_ground_stream_type_width_and_consumer(self):
        from residual_assembly.backends.qwen35 import composition
        from residual_assembly.backends.qwen35.search_native import NativeSearch

        integrated = hasattr(composition, "GenerationStages")
        for ids in ((78,), [78], [], (), (True,), (256,), [True], [256]):
            with self.subTest(ids=ids):
                engine = fixture.NativeTests().engine([{77: 5}, {0: 2}])
                def supply(e):
                    if (e.frame.op, e.phase) == ("ground_tokens", "before"):
                        self.assertEqual(e.value, (77,))
                        return Projection(ids)
                    if (e.frame.op, e.phase, e.frame.instruction.get("name")) == ("emit_tokens", "after", "begin_operand"):
                        self.assertEqual(e.value, [77])
                        return Projection(ids)
                with handoffs(supply, name="opening"):
                    if ids == ([78] if integrated else (78,)):
                        out = NativeSearch(engine).ground("query")
                        self.assertEqual(out["token_ids"], [78, 0])
                        self.assertEqual(out["generations"][0]["tokens"], [77])
                        self.assertEqual(engine.body.calls[1][1], [engine.encode("query") + [78]])
                    else:
                        with self.assertRaisesRegex(ValueError, "Invalid projection"):
                            NativeSearch(engine).ground("query")
                        self.assertEqual(len(engine.body.calls), 1)

    def test_integrated_search_writer_prefills_the_exported_opening(self):
        from residual_assembly.backends.qwen35 import composition
        from residual_assembly.backends.qwen35.search_native import NativeSearch
        if not hasattr(composition, "GenerationStages"):
            self.skipTest("requires integrated compose generation-stage ports")
        packet = fixture.request({"Z": "The harbor is open."})
        engine = fixture.NativeTests().engine([{1: 7}, {8: 3}, {0: 1}, {9: 4}, {0: 1}])
        engine.tok = OffsetTokenizer()
        engine.encode = engine.tok.encode
        steps = [fixture.read("a"), dict(op="collect", name="cited", sources=["a"]),
                 dict(op="write", name="answer", source="cited", instruction="Summarize."), dict(op="return", name="answer")]
        def supply(e):
            if (e.frame.op, e.phase, e.frame.instruction.get("name")) == ("emit_tokens", "after", "begin_answer"):
                self.assertIs(e.frame.parent.parent.parent.request, packet)
                self.assertIs(e.frame.artifacts["engine"], engine)
                self.assertEqual(e.value, [9])
                return Projection([3])
        with handoffs(supply, name="writer_opening") as receipts:
            out = search._execute(steps, packet, NativeSearch(engine))
        self.assertEqual([r["op"] for r in receipts], ["emit_tokens"])
        writer = out["trace"][2]
        opening, finish = writer["generations"]
        self.assertEqual((opening["tokens"], opening["exported_tokens"]), ([9], [3]))
        self.assertEqual(finish["steps"][0]["input_ids"], engine.encode(writer["prompt"]) + [3])

    @unittest.skipUnless(HAS_NATIVE, "requires the compiled native frontend")
    def test_compiled_forward_decision_on_the_waiting_engine(self):
        import torch
        from residual_assembly.backends.qwen35.search_native import NativeSearch
        from residual_assembly.compiler import compile_program
        from residual_assembly.runtime.native_program import execute

        program = compile_program(ROOT / "examples/handoffs/read-address.ra")
        engine = fixture.NativeTests().engine([{1: 7}, {4: 4}, {0: 3}])
        packet = fixture.request({"Z": "original", "A": "freely written"})
        native_inputs = []

        def forward(input_ids, **options):
            native_inputs.append(input_ids)
            return SimpleNamespace(logits=torch.tensor([[[0, 1, 7]]]))

        engine.model = forward
        def handler(edge):
            if (edge.frame.op, edge.phase) == ("read_address", "before"):
                owner = edge.frame.artifacts["engine"]
                self.assertIs(edge.frame.request, packet)
                result = execute(program, owner.model, {}, request=edge, projections={
                    "retrieval_inputs": lambda e: {"input_ids": [list(e.details["prompt_ids"])]},
                    "eligible_label": lambda e, out: owner.tok.decode(
                        [out.logits.argmax().item()], skip_special_tokens=False, clean_up_tokenization_spaces=False).strip(),
                })
                return Projection(result.artifacts["address"])

        with handoffs(handler, name="native_forward"):
            out = search._execute([fixture.read("a"), dict(op="return", name="a")], packet, NativeSearch(engine))
        self.assertEqual(native_inputs, [engine.body.calls[0][1]])
        self.assertEqual(engine.body.calls[1][1][0], native_inputs[0][0] + [2])
        self.assertEqual((out["trace"][0]["selection"]["original"]["address"], out["address"]), ("Z", "A"))

    @unittest.skipUnless(MODEL and HAS_NATIVE, "set RA_INTERPRETER_HANDOFF_CHECKPOINT in the native build")
    def test_stock_compiled_query_changes_the_address_and_value(self):
        from residual_assembly.backends.qwen35.engine import Engine
        from residual_assembly.backends.qwen35.search_native import NativeSearch
        from residual_assembly.compiler import search_plan

        packet = json.loads((ROOT / "examples/handoffs/lamp.json").read_bytes())
        plan = search_plan.parse('target qwen.search\nread finding = "What color does the selected note give?" '
                                 'from unread\nreturn finding')
        engine = Engine(MODEL)
        body_inputs = []
        fn = example().address_handler("What color is the door handle?")
        def before(module, args, kwargs):
            ids = args[0] if args else kwargs["input_ids"]
            body_inputs.append(ids.tolist()[0])
        with engine.body.register_forward_pre_hook(before, with_kwargs=True), handoffs(fn, name="retrieve") as receipts:
            result = search.execute(plan, packet, NativeSearch(engine))
        read = result["trace"][0]
        old, actual = read["selection"]["original"], read["selection"]
        self.assertEqual((old["address"], actual["address"], result["value"]), ("D", "A", "red."))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(body_inputs[:3:2], [engine.encode(read["prompt"]), engine.encode(read["prompt"]) + [actual["token"]]])
        self.assertEqual(body_inputs.count(body_inputs[0]), 1)
        self.assertEqual(read["generations"][0]["tokens"], [old["token"]])


@unittest.skipUnless(fixture.QWEN, "requires torch")
class DonorTypes(unittest.TestCase):
    def test_rebuild_requires_scope_order_width_dtype_and_exact_authenticated_bytes(self):
        import torch
        from residual_assembly.backends.qwen35.evidence_deployment.joint import DonorOrigin, FieldDonor, valid_donors

        rows = []
        for k, role in enumerate(("status", "weekday")):
            state = torch.full((2560,), float(k + 1), dtype=torch.bfloat16)
            digest = sha256(state.view(torch.uint8).numpy().tobytes()).hexdigest()
            origin = DonorOrigin(role, "unknown", "field", None, "request", "job", "receipt", digest, k)
            rows.append(FieldDonor(origin, state))
        issued = tuple(rows)
        first, second = issued
        self.assertTrue(valid_donors(tuple(replace(r, state=r.state.clone()) for r in issued), issued))
        for value in (rows, (first,), (second, first), (replace(first, origin=replace(first.origin)), second),
                      (replace(first, state=first.state.float()), second), (replace(first, state=first.state[None]), second),
                      (replace(first, state=second.state), second),
                      (replace(first, state=first.state.repeat_interleave(2)[::2]), second)):
            with self.subTest(value_type=type(value)):
                self.assertFalse(valid_donors(value, issued))


@unittest.skipUnless(ARCHIVE and os.getenv("RA_EVIDENCE_RUNTIME"), "set RA_PRIVATE_WRITER_ARCHIVE and RA_EVIDENCE_RUNTIME")
class ReleasedWriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from residual_assembly.compiler import compile_program
        data = (Path(ARCHIVE) / "predictions.jsonl").read_bytes()
        if sha256(data).hexdigest() != "aeb509db488b42657576a7046997441e2eacc4e4e6aa1430b841ca3f246c1b70":
            raise ValueError("The test needs the original sealed 32-row evidence records")
        cls.rows = list(map(json.loads, data.splitlines()))
        cls.plan = compile_program(ROOT / "examples/evidence/semantic-writer.ra")

    def run_row(self, row, handler, *, replay):
        import fcntl
        from residual_assembly.backends.qwen35.evidence_deployment import Deployment
        from residual_assembly.backends.qwen35.evidence_deployment.environment import LOCK
        from residual_assembly.runtime import evidence

        index = {"{kind}/{identity}.json".format(**job): dict(study="sealed writer job", path=job["path"],
                                                              sha256=job["sha256"])
                 for job in row["cost"]["stages"]["writer"]["calls"]}
        with TemporaryDirectory() as cache, LOCK.open("rb") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            deployment = Deployment(guard.fileno(), dict(replay=replay, historical=index, cache=cache))
            call = deployment.call
            def stages(stage, fn, data):
                if stage in ("operand", "source"):
                    return row[stage]
                return call(stage, fn, data)
            with patch.object(deployment, "call", stages), handoffs(handler, name="writer_test") as receipts:
                out = evidence.execute(self.plan, row["public"], deployment=deployment)
            self.assertFalse(list(Path(cache).rglob("*")), "the sealed scalar jobs must stay read-only")
        return out, receipts, deployment.stages["writer"]["calls"]

    def test_writer_rebuild_and_immutable_replay_of_all_sealed_rows(self):
        from residual_assembly.backends.qwen35.evidence_deployment.environment import NativeCalls

        for row in self.rows:
            observed = []
            def observe(e):
                if e.frame.op == "joint_replay" and e.phase == "before":
                    self.assertIs(e.frame.request, row["public"])
                    self.assertEqual(e.frame.parent.op, "write")
                    self.assertFalse(e.projectable)
                    self.assertIsNone(e.details["engine"])
                    self.assertEqual([v.origin.role for v in e.value], row["writer"]["result"]["roles"])
                    observed.append(e.value)
            with self.subTest(row=row["row"]), patch.object(NativeCalls, "body", new=property(
                    lambda _: self.fail("cache replay loaded a model"))):
                result, receipts, calls = self.run_row(row, observe, replay=True)
                self.assertEqual(len(observed), 1)
                self.assertEqual(result, row["writer"])
                self.assertEqual(len(receipts), 0)
                expected = row["cost"]["stages"]["writer"]["calls"]
                self.assertEqual([(c["identity"], c["sha256"]) for c in calls],
                                 [(c["identity"], c["sha256"]) for c in expected])
                self.assertTrue(all(c["cost"]["body_forwards"] == 0 for c in calls))

    def test_bad_scalar_abstains_before_receiver_and_replay_refuses_edits(self):
        from residual_assembly.backends.qwen35.evidence_deployment.environment import NativeCalls
        original = NativeCalls.run
        def corrupt(calls, kind, *args):
            data, receipt = original(calls, kind, *args)
            if kind == "field":
                data = [data[0], "00"]
            return data, receipt
        events = []
        with patch.object(NativeCalls, "run", corrupt):
            out, _, _ = self.run_row(self.rows[8], lambda e: events.append(e.frame.op), replay=True)
        self.assertEqual(out["status"], "abstained")
        self.assertIn("producer bytes", out["reason"])
        self.assertFalse({"joint_receiver", "joint_replay"} & set(events))
        with self.assertRaisesRegex(ValueError, "Invalid projection"):
            self.run_row(self.rows[8], lambda e: Projection(e.value)
                         if (e.frame.op, e.phase) == ("joint_replay", "before") else None, replay=True)

    def test_cold_native_scalar_uses_its_own_cache_namespace(self):
        from residual_assembly.backends.qwen35.evidence_deployment.environment import NativeCalls, ZERO_COST
        with TemporaryDirectory() as cache:
            config = dict(cache=cache)
            calls = NativeCalls(config, native_writer=True)
            job = ("prompt", [], "weekday")
            _, first = calls.run("field", job, lambda: ["scalar"], ZERO_COST.copy)
            self.assertEqual(Path(first["path"]).relative_to(cache).parts[:2], ("native-writer", "field"))
            _, second = calls.run("field", job, lambda: self.fail("scalar ran twice"), ZERO_COST.copy)
            self.assertEqual(first["sha256"], second["sha256"])
            with self.assertRaisesRegex(ValueError, "missing exact native job"):
                NativeCalls(dict(config, replay=True)).run("field", job, lambda: [], ZERO_COST.copy)

    def test_stale_forged_and_mutated_live_donors_never_enter_the_receiver(self):
        import torch
        from residual_assembly.backends.qwen35.evidence_deployment import writer
        from residual_assembly.backends.qwen35.evidence_deployment.environment import NativeCalls

        retained = []
        def remember(e):
            if (e.frame.op, e.phase) == ("joint_replay", "before"):
                retained.extend(e.value)
        self.run_row(self.rows[8], remember, replay=True)
        def mutate(rows):
            rows[0].state.zero_()
        for supply in (lambda rows: Projection(tuple(retained)), lambda rows: Projection(rows[::-1]),
                       lambda rows: Projection((replace(rows[0], origin=replace(rows[0].origin, first_token_id=0)),
                                                 rows[1])), mutate):
            def handler(e):
                if (e.frame.op, e.phase) == ("joint_receiver", "before"):
                    return supply(e.value)
            def forbidden(*args):
                self.fail("c.receive consumed an invalid donor")
            model = SimpleNamespace(model=torch.nn.Identity(), get_output_embeddings=lambda: None)
            with patch.object(NativeCalls, "body", new=property(lambda _: (model, None))), \
                 patch.object(writer.c, "receive", forbidden), self.assertRaisesRegex(ValueError, "projection|authenticated"):
                self.run_row(self.rows[8], handler, replay=False)

    @unittest.skipUnless(MODEL and HAS_NATIVE, "set RA_INTERPRETER_HANDOFF_CHECKPOINT in the native build")
    def test_compiled_forward_and_projected_tensors_reach_the_frozen_receiver(self):
        from residual_assembly.backends.qwen35.evidence_deployment import writer

        row = self.rows[8]  # one recovered quote and one independently reconciled field
        chosen = []
        calls_to_receiver = []
        native = example().donor_handler()
        def check(e):
            if (e.frame.op, e.phase) == ("joint_receiver", "before"):
                self.assertIs(e.frame.request, row["public"])
                self.assertEqual(e.frame.parent.op, "write")
                self.assertEqual(e.frame.pc, 4)
                roles = row["writer"]["result"]["roles"]
                self.assertEqual(e.frame.artifacts["roles"], tuple(roles))
                projected = native(e)
                for issued, routed in zip(e.value, projected.value, strict=True):
                    self.assertIs(issued.origin, routed.origin)
                    self.assertIsNot(issued.state, routed.state)
                self.assertEqual({v.origin.kind for v in e.value}, {"quote", "field"})
                chosen.extend(projected.value)
                return projected
        receive = writer.c.receive
        def consume(model, tok, job, result, vectors, identity):
            self.assertEqual(identity, row["public"]["doc_id"])
            self.assertIsInstance(job, tuple)
            for donor in chosen:
                self.assertIs(vectors["reconciled", donor.origin.role], donor.state)
            calls_to_receiver.append(identity)
            return receive(model, tok, job, result, vectors, identity)

        with patch.object(writer.c, "receive", consume):
            out, receipts, calls = self.run_row(row, check, replay=False)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(len(calls_to_receiver), 1)
        self.assertEqual([r["op"] for r in receipts], ["joint_receiver"])
        self.assertEqual(out["status"], "complete")
        primary = out["result"]["joint"]["primary"]
        self.assertEqual(primary["token_ids"], row["writer"]["result"]["joint"]["primary"]["token_ids"])
        self.assertEqual([t["applied_sha256"] for t in primary["transfers"]], [v.origin.state_sha256 for v in chosen])
        handoff, joint, after = calls[-3:]
        self.assertEqual(out["joint_execution"]["calls"], [handoff, joint, after])
        self.assertEqual(handoff["cost"], dict(body_forwards=1, processed_token_positions=2))
        self.assertEqual((joint["kind"], joint["origin"], joint["cache"]), ("joint", "live", "bypassed"))
        self.assertGreater(joint["cost"]["body_forwards"], 0)
        self.assertEqual(after["cost"]["body_forwards"], 0)
