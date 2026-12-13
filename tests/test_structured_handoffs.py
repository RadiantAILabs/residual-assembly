"""Exercise the public structured executors and a compiled in-process Qwen handoff."""
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from residual_assembly.compiler import build_plan, compile_program, grid_tick_plan
from residual_assembly.runtime import native_program
from residual_assembly.runtime.handoffs import Projection, handoffs

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = all(importlib.util.find_spec(p) for p in ("torch", "transformers"))
BASE = os.environ.get("RA_STRUCTURED_CHECKPOINT")

if EXTRAS:
    import torch
    from residual_assembly.backends.qwen35 import arcade, board_runtime, counter_machine, memory_runtime
    from residual_assembly.backends.qwen35.latent_memory import LatentMemory
    from residual_assembly.backends.qwen35.record_runtime import RecordMachine


def config(name):
    return compile_program(ROOT / "examples" / name)


def native_scalar(edge, model, prepare, scalar):
    plan = config("handoffs/structured-forward.ra")
    result = native_program.execute(plan, model, {}, request=edge,
                                    projections=dict(prepare=prepare, scalar=scalar))
    return Projection(result.artifacts["value"])


def ascii_engine():
    """An identity vocabulary readout with a real norm hook and an opaque test cache."""
    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding.from_pretrained(torch.eye(128))
            self.norm = torch.nn.Identity()
            self.calls = []

        def forward(self, input_ids, past_key_values, use_cache):
            cache = object()
            self.calls.append((input_ids.tolist(), past_key_values, cache))
            return SimpleNamespace(last_hidden_state=self.norm(self.embed_tokens(input_ids)),
                                   past_key_values=cache)

    body = Body()
    tok = SimpleNamespace(get_vocab=lambda: {chr(i): i for i in range(128)}, eos_token_id=0,
                          decode=lambda ids: "".join(map(chr, ids)))
    return SimpleNamespace(encode=lambda s: list(map(ord, s)), model=body, body=body,
                           head=torch.nn.Identity(), tok=tok)


class DecimalCell:
    def __init__(self):
        self.calls = []

    def step(self, digit, direction, carry):
        self.calls.append((digit, direction, carry))
        n = int(digit) + (1 if direction == "+" else -1) * int(carry)
        return str(n % 10), str(int(n < 0 or n > 9))


@unittest.skipUnless(EXTRAS, "requires Qwen extras")
class StructuredHandoffs(unittest.TestCase):
    def test_record_pipeline_snapshot_ownership_write_feedback_and_stop(self):
        engine = ascii_engine()
        machine = RecordMachine(engine)
        program = config("reverse-records.ra")
        request = "one 2 red"
        default = machine.run(program, request)
        self.assertEqual(default["text"], "red one\n")
        with handoffs(lambda e: None, name="observe") as receipts:
            self.assertEqual(machine.run(program, request), default)
        self.assertEqual(receipts, [])
        engine.body.calls.clear()
        events = []
        snapshots = []
        def rewrite(e):
            events.append((e.frame.op, e.phase))
            self.assertIs(e.frame.artifacts["model"], engine.model)
            self.assertIs(e.frame.artifacts["engine"], engine)
            self.assertEqual(e.frame.request, request)
            if (e.frame.op, e.phase) == ("WORDS", "after"):
                snapshots.append(e.value[1])
                e.value[1].fill_(ord("x"))
                return Projection(e.value)
            if (e.frame.op, e.phase) == ("REVERSE", "before"):
                self.assertEqual(e.value[1].tolist(), [120] * 3)
                e.value.clear()
                e.frame.artifacts["chars"].zero_()
            if (e.frame.op, e.phase) == ("EMIT", "after") and e.frame.pc in (0, 1):
                return Projection(ord("y") if e.frame.pc == 0 else 10)

        with handoffs(rewrite, name="rewrite") as receipts:
            out = machine.run(program, request)
        snapshots[0].zero_()
        self.assertEqual(out["write_ids"], list(map(ord, "xxx one\n")))
        self.assertEqual(out["text"], "y\n")
        self.assertEqual(len(engine.body.calls), 2)
        self.assertEqual(engine.body.calls[1][0], [[ord("y")]])
        self.assertIs(engine.body.calls[0][2], engine.body.calls[1][1])
        self.assertEqual([op for op, phase in events if phase == "before"],
                         ["INPUT ASCII_RECORDS", "WORDS", "REVERSE", "JOIN SPACE",
                          "WRITE CHARACTERS", "EMIT", "EMIT", "RETURN LF"])
        self.assertEqual([r["owner"] for r in receipts], ["host"] * 3)
        self.assertEqual(machine.run(program, request), default)

    def test_deployment_owned_writer_receives_ids_through_original_signature(self):
        engine = ascii_engine()
        del engine.model, engine.body

        class Writer(RecordMachine):
            def emit(self, text, writes):
                return (text, writes.tolist())

        machine = Writer(engine)
        program = config("sum-records.ra")
        original = ("3 red", [ord("3"), 10])
        self.assertEqual(machine.run(program, "3 red"), original)
        seen = []
        def handler(e):
            seen.append(e.frame.op)
            self.assertIsNone(e.frame.artifacts["model"])
            if (e.frame.op, e.phase) == ("writer", "before"):
                return Projection(torch.tensor([ord("8"), 10]))
        with handoffs(handler, name="custom"):
            self.assertEqual(machine.run(program, "3 red"), ("3 red", [ord("8"), 10]))
        self.assertNotIn("EMIT", seen)
        self.assertEqual(machine.run(program, "3 red"), original)

    def test_records_types_invalid_and_error(self):
        machine = RecordMachine(ascii_engine())
        program = {"record_ops": ["WORDS", "LAST", "FIRST CHARACTER", "WRITE CHARACTERS"]}
        with handoffs(lambda e: None, name="observe"):
            self.assertEqual(machine.run(program, "32 red")["text"], "r\n")
            self.assertEqual(machine.run(config("sum-records.ra"), "32 -4 red")["text"], "28\n")
        for op, value in [("WORDS", [torch.tensor([ord("1")])]), ("LAST", torch.tensor([])),
                          ("FIRST CHARACTER", torch.tensor([65])), ("WRITE CHARACTERS", torch.tensor([-1, 10])),
                          ("EMIT", True)]:
            with self.subTest(op=op):
                def replace(e):
                    if (e.frame.op, e.phase) == (op, "after"):
                        return Projection(value)
                with handoffs(replace, name="bad"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                    machine.run(program, "red")
        events = []
        with handoffs(events.append, name="observer"), self.assertRaisesRegex(ValueError, "LAST"):
            machine.run(program, "5")
        self.assertEqual((events[-1].frame.op, events[-1].phase), ("LAST", "error"))

    def test_grid_coordinates_store_to_neighbor_and_host_only_native(self):
        program = config("challenges/min-path-sum.ra")
        grid = torch.tensor([[1, 4], [2, 3]])
        original = board_runtime.scan(program, grid)
        coords = []
        calls = []
        def external(input_ids, use_cache):
            calls.append(input_ids.clone())
            return input_ids.sum() + 10

        def callback(e):
            if e.frame.op == "STORE" and e.phase == "before":
                state = e.frame.artifacts
                coords.append((state["rows"].tolist(), state["cols"].tolist()))
                self.assertIsNone(state["model"])
                self.assertTrue(torch.equal(e.frame.request, grid))
                e.frame.request.zero_()
                state["grid"].fill_(44)
                if state["diagonal"] == 2:
                    return native_scalar(e, external, lambda edge: {"input_ids": edge.value.reshape(1, -1)},
                                         lambda output: output.reshape(1))
            if (e.frame.op, e.phase) == ("RIGHT", "after") and e.frame.artifacts["diagonal"] == 1:
                self.assertEqual(e.value[-1].item(), 13)
        with handoffs(callback, name="external") as receipts:
            state = board_runtime.scan(program, grid)
        self.assertEqual(state.tolist(), [[16, 17], [15, 13]])
        self.assertEqual(coords, [([1], [1]), ([0, 1], [1, 0]), ([0], [0])])
        self.assertEqual([r["op"] for r in receipts], ["STORE"])
        self.assertEqual([x.tolist() for x in calls], [[[3]]])
        self.assertTrue(torch.equal(original, board_runtime.scan(program, grid)))

        engine = ascii_engine()
        machine = board_runtime.GridMachine(engine)
        def observe(e):
            self.assertIs(e.frame.artifacts["model"], engine.model)
            if e.frame.op == "READ TOP_LEFT" and e.phase == "after":
                return Projection(torch.tensor(-2**63))
        with handoffs(observe, name="min_int"):
            out = machine.run(program, "1 4\n2 3")
        self.assertEqual(out["text"], "-9223372036854775808\n")
        self.assertEqual(out["state"], original.tolist())
        for bad in (torch.tensor(7), torch.tensor([7.0]), torch.tensor([1, 2])):
            def invalid(e):
                if e.frame.op == "STORE" and e.phase == "before":
                    return Projection(bad)
            with handoffs(invalid, name="bad"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                board_runtime.scan(program, grid)

    def test_memory_exact_snapshots_routes_bindings_and_repeated_clear(self):
        class Bank(LatentMemory):
            registers = ("D", "I")

            def __init__(self):
                self.depth, self.width, self.capacity = 1, 2, 2
                self.empty = torch.tensor([-1., -1., 0.])
                self.model = None
                self.calls = []

            def routes(self, opcode, key):
                self.calls.append((opcode, key))
                slot = torch.tensor([float(k == key) for k in self.registers])
                code = torch.tensor([float(c == opcode) for c in "ABC"])
                return slot, code, torch.zeros(5)

        memory = Bank()
        initial = memory.empty_bank()
        initial[0] = torch.tensor([0.125, -0.75, 1.])
        initial[1, -1] = 1  # Occupied marker has exactly the empty slot's payload.
        keys = ["I", "D"]
        program = build_plan(config("challenges/rotate-ring.ra"))["instructions"]
        bank, entries = memory_runtime.execute(memory, initial, keys, program)
        default_calls = list(memory.calls)
        memory.calls.clear()
        kept = []
        def observe(e):
            if e.frame.op == "route" and e.phase == "after":
                e.value[0].zero_()
                e.frame.artifacts["bank"].zero_()
                e.frame.request["keys"].clear()
            if e.frame.op == "bind" and e.phase == "after":
                kept.append(e.value)
                e.value.fill_(4.25)
                return Projection(e.value)
            if e.frame.op == "write" and e.phase == "before" and kept:
                kept[-1].zero_()
                self.assertEqual(e.value[1].tolist(), [4.25, 4.25])
            if e.frame.op == "apply" and e.phase == "after":
                e.value[0].zero_()
                self.assertEqual(e.frame.parent.op, {"A":"read", "B":"write"}[e.frame.artifacts["opcode"]])
        with handoffs(observe, name="replace"):
            changed, emitted = memory_runtime.execute(memory, initial, keys, program)
        self.assertEqual(memory.calls, default_calls)
        self.assertTrue(torch.equal(changed[0], torch.tensor([4.25, 4.25, 1.])))
        self.assertTrue(torch.equal(changed[1], bank[1]))
        self.assertEqual([(e.key, e.present) for e in emitted], [("I", True), ("D", True)])
        self.assertEqual(entries[1].value.tolist(), [-1., -1.])
        self.assertEqual(emitted[1].value.tolist(), [4.25, 4.25])
        self.assertEqual(initial.tolist(), [[0.125, -0.75, 1.], [-1., -1., 1.]])
        program = build_plan(config("challenges/collect-once.ra"))["instructions"]
        collected = []
        with handoffs(collected.append, name="read"):
            cleared, emitted = memory_runtime.execute(memory, initial, ["I", "I"], program)
        self.assertEqual([e.present for e in emitted], [True, False])
        self.assertTrue(torch.equal(emitted[0].value, emitted[1].value))
        self.assertEqual(cleared[1, -1].item(), 0)
        for bad in (lambda e: e._replace(present=not e.present), lambda e: e._replace(key="D"),
                    lambda e: e._replace(value=torch.tensor([float("nan"), 0.])),
                    lambda e: e._replace(value=torch.zeros(1))):
            def invalid(e):
                if e.frame.op == "read" and e.phase == "after":
                    return Projection(bad(e.value))
            with handoffs(invalid, name="bad"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                memory_runtime.execute(memory, initial, ["I"], program)

    def test_counter_successor_and_cell_carry_reach_next_clock(self):
        program = [["inc", 0, 1], ["decjz", 0, 3, 2], ["inc", 1, 3], ["halt"]]
        cell = DecimalCell()
        cell.model = object()
        original = list(counter_machine.execute(cell, program, "0", "0"))
        baseline_calls = list(cell.calls)
        cell.calls.clear()
        seen = []
        def inert(e):
            self.assertIs(e.frame.artifacts["model"], cell.model)
            if e.frame.op == "cell" and e.phase == "after":
                seen.append(e.frame.parent.op)
                e.frame.artifacts["state"].clear()
                e.frame.request["counters"].clear()
            if e.frame.op == "observe" and e.phase == "before":
                e.value["state"].reverse()
        with handoffs(inert, name="observe"):
            self.assertEqual(list(counter_machine.execute(cell, program, "0", "0")), original)
        self.assertEqual(cell.calls, baseline_calls)
        self.assertEqual(len(seen), len(cell.calls))
        edges = []
        def redirect(e):
            edges.append((e.frame.op, e.phase))
            if (e.frame.op, e.phase) == ("inc", "after") and e.frame.pc == 0:
                words, bits = e.value
                words[0] = "00"
                return Projection((words, bits))
            if (e.frame.op, e.phase) == ("decjz", "before"):
                self.assertEqual(e.value[0], "00")
        with handoffs(redirect, name="counter") as receipts:
            rows = list(counter_machine.execute(cell, program, "0", "0"))
        self.assertEqual(rows[-1], dict(clock=2, counters=["000", "000"],
                                        state=["0", "0", "0", "1"], halted=True))
        self.assertEqual(len(receipts), 1)
        self.assertIn(("halt", "after"), edges)
        for bad in ((["0", "00"], ["0","1","0","0"]), (["00","00"], ["1","1","0","0"]),
                    (["00","00"], ["0","0","0","1"])):
            def illegal(e):
                if e.frame.op == "inc" and e.phase == "after":
                    return Projection(bad)
            with handoffs(illegal, name="bad"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                list(counter_machine.execute(cell, program, "0", "0"))

        def carry(e):
            if e.frame.op == "cell" and e.frame.instruction["index"] == 0 and e.phase == "after":
                return Projection((e.value[0], "1"))
        cell.calls.clear()
        with handoffs(carry, name="wire"):
            rows = list(counter_machine.execute(cell, program, "1", "0", cap=1))
        self.assertEqual(cell.calls[1], ("0", "-", "1"))
        self.assertFalse(rows[-1]["halted"])

    def test_counter_generator_rechecks_registration_on_resume(self):
        cell = DecimalCell()
        program = [["inc", 0, 1], ["halt"]]
        rows = counter_machine.execute(cell, program, "0", "0")
        opened, resumed = [], []
        with handoffs(opened.append, name="initial"):
            initial = next(rows)
        self.assertEqual(initial["clock"], 0)
        with handoffs(resumed.append, name="resume"):
            final = next(rows)
            with self.assertRaises(StopIteration):
                next(rows)
        self.assertEqual([e.frame.op for e in opened], ["observe", "observe"])
        self.assertTrue(final["halted"])
        self.assertIsNone(resumed[0].frame.parent)
        self.assertEqual(resumed[0].frame.op, "inc")

    def test_arcade_projection_commits_once_and_reaches_next_tick(self):
        program = build_plan(config("snake/snake.ra"))["instructions"]
        logic = arcade.Logic()
        board = "15 17\nf9 g9 h9\nR\na1\n"
        request = board + "R\nR\n"
        def run(handler=None):
            with patch.object(arcade, "load_logic", return_value=logic):
                if handler is None:
                    return list(arcade.replay(program, request))
                with handoffs(handler, name="turn"):
                    return list(arcade.replay(program, request))
        original = run()
        seen = set()
        held = []
        def steer(e):
            self.assertIs(e.frame.artifacts["model"], logic.model)
            self.assertEqual(e.frame.request, request)
            seen.add(e.frame.op)
            if e.frame.op == "assign" and e.frame.instruction["destination"] == "next_heading":
                if e.phase == "after" and e.frame.artifacts["clock"] == 0:
                    held.append(torch.tensor([False, True, False, False]))
                    return Projection(held[-1])
            if e.frame.op == "shift" and e.phase == "before" and e.frame.artifacts["clock"] == 0:
                held[0].zero_()
                self.assertEqual(e.value[1].tolist(), [False, True, False, False])
                e.value[0].zero_()
                e.frame.artifacts["registers"]["ages"].zero_()
            if e.frame.op == "tick" and e.phase == "after":
                e.value["state"]["body"].clear()
                e.details["registers"]["next_ages"].zero_()
        changed = run(steer)
        self.assertEqual([t["state"]["body"][-1] for t in original], ["i9", "j9"])
        self.assertEqual([t["state"]["body"][-1] for t in changed], ["h10", "i10"])
        self.assertEqual(run(lambda e: None), original)
        self.assertTrue({"shift", "assign", "tick", "choose", "any_bit", "decrement_if", "spread"} <= seen)
        game = arcade.ArcadeGame(logic, board, program)
        for name, replacement in [("next_heading", torch.zeros(4, dtype=torch.bool)),
                                  ("next_head", torch.ones((15, 17), dtype=torch.bool)),
                                  ("next_ages", torch.zeros_like(game.age))]:
            def invalid(e):
                if (e.frame.op, e.phase) == ("assign", "after") and e.frame.instruction["destination"] == name:
                    return Projection(replacement)
            with handoffs(invalid, name="invalid"), self.assertRaises(ValueError):
                game.turn("R")
        self.assertEqual(game.turn("R"), original[0])

    def test_arcade_food_projection_survives_turn(self):
        instructions = build_plan(config("snake/snake.ra"))["instructions"]
        game = arcade.ArcadeGame(arcade.Logic(), "15 17\nf9 g9 h9\nR\ni9\n", instructions)
        def spawn(e):
            if e.frame.op == "spawn_food" and e.phase == "after":
                return Projection("a2")
        with handoffs(spawn, name="spawn") as receipts:
            self.assertEqual(game.turn("R")["state"]["event"], "GROW")
        self.assertEqual(game.turn("D")["state"]["food"], "a2")
        self.assertEqual(len(receipts), 1)


@unittest.skipUnless(EXTRAS and BASE, "set RA_STRUCTURED_CHECKPOINT for live Qwen")
class LiveStructuredHandoffs(unittest.TestCase):
    def test_base_compiled_forward_consumed_by_record_writer(self):
        from residual_assembly.backends.qwen35.engine import Engine

        engine = Engine(BASE)
        machine = RecordMachine(engine)
        program = config("sum-records.ra")
        request = "one 2 two 3"
        proposals = []
        def prepare(e):
            self.assertEqual(e.frame.request, request)
            self.assertEqual(e.value, 5)
            prompt = f"{e.value}+3="
            return {"input_ids": torch.tensor([engine.encode(prompt)])}
        def handler(e):
            self.assertIs(e.frame.artifacts["model"], engine.model)
            if (e.frame.op, e.phase) == ("SUM", "after"):
                proposal = native_scalar(e, e.frame.artifacts["model"], prepare,
                    lambda raw: int(engine.tok.decode([raw.logits[0, -1].argmax().item()])))
                proposals.append(proposal.value)
                return proposal
            if (e.frame.op, e.phase) == ("WRITE DECIMAL", "before"):
                self.assertEqual(e.value, proposals[0])
        original = machine.run(program, request)
        with handoffs(handler, name="native_sum") as receipts:
            result = machine.run(program, request)
        self.assertEqual(proposals, [8])
        self.assertEqual(original["text"], "5\n")
        self.assertEqual(result["text"], "8\n")
        self.assertEqual([r["owner"] for r in receipts], ["host"])

    def test_counter_cell_lends_base_before_real_increment(self):
        cell = counter_machine.Cell(BASE)
        program = [["inc", 0, 1], ["halt"]]
        def handler(e):
            if (e.frame.op, e.phase) == ("inc", "before"):
                self.assertIs(e.frame.artifacts["model"], cell.model)
                def prepare(edge):
                    a, b = edge.value
                    return cell.tok(f"{a}+{b}=", add_special_tokens=False, return_tensors="pt")
                def words(raw):
                    digit = cell.tok.decode([raw.logits[0, -1].argmax().item()])
                    return [digit, e.value[1]]
                return native_scalar(e, cell.model, prepare, words)
        with handoffs(handler, name="base_counter") as receipts:
            rows = list(counter_machine.execute(cell, program, "2", "3"))
        self.assertEqual(rows[-1], dict(clock=1, counters=["06", "03"], state=["0", "1"], halted=True))
        self.assertEqual(len(receipts), 1)

    def test_frozen_arcade_native_result_reaches_gate(self):
        from transformers import AutoTokenizer

        logic = arcade.FrozenLogic(BASE)
        tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        source = """target qwen.grid
on tick:
    next_heading = requested
    next_head = head
    next_ages = ages
    next_length = length
    grow = any_bit(requested & opposite(heading))
    dead = grow
    win = dead"""
        plan = grid_tick_plan.build(grid_tick_plan.parse(source))["instructions"]
        board = "15 17\nf9 g9 h9\nR\na1\n"
        def handler(e):
            if (e.frame.op, e.phase) == ("opposite", "after"):
                self.assertIs(e.frame.artifacts["model"], logic.model)
                def prepare(edge):
                    index = edge.value.nonzero().item()
                    return tokenizer(f"{index}+1=", add_special_tokens=False, return_tensors="pt")
                def direction(raw):
                    index = int(tokenizer.decode([raw.logits[0, -1].argmax().item()]))
                    return torch.arange(4) == index
                return native_scalar(e, logic.model, prepare, direction)
        self.assertEqual(arcade.ArcadeGame(logic, board, plan).turn("R")["state"]["event"], "MOVE")
        with handoffs(handler, name="base_arcade"):
            result = arcade.ArcadeGame(logic, board, plan).turn("R")
        self.assertEqual(result["state"]["event"], "DEAD")
        self.assertTrue(result["closed"])

    def test_host_scan_uses_deployment_owned_base(self):
        from residual_assembly.backends.qwen35.engine import Engine

        engine = Engine(BASE)
        grid = torch.tensor([[2, 3]])
        def handler(e):
            if (e.frame.op, e.phase) == ("STORE", "before") and e.frame.artifacts["diagonal"] == 1:
                self.assertIsNone(e.frame.artifacts["model"])
                def inputs(edge):
                    left = edge.frame.request[0, 0].item()
                    right = edge.value.item()
                    return {"input_ids": torch.tensor([engine.encode(f"{left}+{right}=")])}
                def lane(raw):
                    digit = engine.tok.decode([raw.logits[0, -1].argmax().item()])
                    return torch.tensor([int(digit)])
                return native_scalar(e, engine.model, inputs, lane)
        with handoffs(handler, name="external_base"):
            memory = board_runtime.scan(config("challenges/min-path-sum.ra"), grid)
        self.assertEqual(memory.tolist(), [[7, 5]])

    def test_memory_live_keeps_stock_layers_and_persists_real_bank(self):
        program = config("challenges/collect-once.ra")
        packet = dict(put=[["DD", "-"]], requests=["DD", "DD"], depth=2)
        full_depths = set()
        routes = []
        suffix_calls = []
        hook = None
        def observe(e):
            nonlocal hook
            self.assertEqual(e.frame.request, packet)
            model = e.frame.artifacts["model"]
            self.assertIs(model, e.frame.artifacts["engine"].model)
            full_depths.add(len(model.model.layers))
            self.assertEqual(len(model.model.layers), model.config.get_text_config().num_hidden_layers)
            if hook is None:
                hook = model.model.layers[-1].register_forward_hook(lambda *args: suffix_calls.append(True))
                with torch.inference_mode():
                    probe = native_scalar(e, model, lambda _: {"input_ids": torch.tensor([[15]])},
                                          lambda raw: tuple(raw.logits.shape[:2]))
                self.assertEqual(probe.value, (1, 1))
            if e.frame.op == "route" and e.phase == "after":
                routes.append(e.frame.parent.op)
                self.assertEqual([int(v.sum()) for v in e.value[:2]], [1, 1])
            if e.frame.op == "apply" and e.phase == "after":
                e.value[0].zero_()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(packet))
            with handoffs(observe, name="native_memory"):
                observed = memory_runtime.live(program, BASE, path, save_path=Path(tmp)/"observed.pt")
            hook.remove()
            self.assertEqual(suffix_calls, [True])
            stock = memory_runtime.live(program, BASE, path, save_path=Path(tmp)/"stock.pt")
            self.assertEqual(observed, stock)
            self.assertTrue(torch.equal(torch.load(Path(tmp)/"observed.pt", weights_only=True),
                                        torch.load(Path(tmp)/"stock.pt", weights_only=True)))
        self.assertEqual(routes, ["put", "read", "clear", "read", "clear"])
        self.assertEqual(len(full_depths), 1)
        self.assertEqual([e["present"] for e in stock], [True, False])


if __name__ == "__main__":
    unittest.main()
