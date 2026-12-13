"""Behavioral witnesses at six installed policy ports. Only lower-level readings are controlled."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from residual_assembly.compiler import compile_program, policy_plan
from residual_assembly.policies._longbench import support
from residual_assembly.runtime import policy

BENCH = Path(__file__).resolve().parents[1] / "src/residual_assembly/benchmarks"
LONG = BENCH / "longbench-v2/tests"


def fixture(path):
    return json.loads(path.read_text())["row"]


def run_port(scope, name, **operands):
    # The signature here belongs to the caller. The compiler checks the installed port.
    declarations = [f"input {arg}: {kind}" for arg, (kind, _) in operands.items()]
    cfg = policy_plan.parse([
        "target qwen.policy", f"policy {scope}", *declarations,
        f"let result = {name}({', '.join(operands)})", "return result",
    ])
    return policy.execute(cfg, {arg: value for arg, (_, value) in operands.items()})["value"]


class PolicyGapTests(unittest.TestCase):
    def test_prior_readings_requires_unmeasured_and_bound_native(self):
        suite = BENCH / "gpqa-diamond"
        prior = compile_program(suite / "prior.ra")
        measured = fixture(suite / "fixtures/cli-example.json")
        row = dict(measured, views=None)
        result = policy.execute(prior, {"row": row}, full_trace=True)
        self.assertEqual(result["trace"][0]["value"], row)
        self.assertEqual(result["value"], "Answer: A")
        for views in (measured["views"], []):
            with self.subTest(views=bool(views)), self.assertRaisesRegex(ValueError, "unmeasured views"):
                policy.execute(prior, {"row": dict(row, views=views)})
        detached = dict(row, native=dict(row["native"], text="Answer: C"))
        with self.assertRaisesRegex(ValueError, "disagrees with its receipt"):
            policy.execute(prior, {"row": detached})

    def test_read_measure_projects_the_collected_address_and_abstains(self):
        from test_search_evidence_ops import TestTokenizer

        row = fixture(LONG / "game.json")
        game = run_port("longbench", "game_scope", row=("json", row))
        reader = Mock(spec=["read"])
        with support.using_observations(reader), patch.object(support, "tokenizer", return_value=TestTokenizer()):
            for first, raw, expected in (("B", "B: Earned payout.\n", "B"),
                                         ("C", "C: Token contributions.\n", "C"),
                                         ("B", "B: Earned payout.", ""), ("Z", "Z: Outside.\n", "")):
                reader.read.return_value = {"first_raw": first, "raw_text": raw}
                with self.subTest(raw=raw):
                    self.assertEqual(run_port("longbench", "read_measure", game=("json", game)), expected)
                prompt, notes, mode, eligible, scorer = reader.read.call_args.args
                self.assertIn(row["question"], prompt)
                self.assertEqual((mode, eligible, reader.read.call_args.kwargs), ("relation", ["A", "B", "C"], {"value_limit": 40}))
                self.assertEqual([note.partition(".")[0] for note in notes.values()],
                                 ["Round wins", "Earned payout", "Token contributions"])
                self.assertEqual(len(scorer[1]), 3)
        self.assertEqual(reader.read.call_count, 4)

    def test_player_series_binds_player_identity_and_measure(self):
        game = run_port("longbench", "game_scope", row=("json", fixture(LONG / "game.json")))
        # Public shuffled responses, augmented with a second round and distinct utilities.
        doc = game["document"]
        moves = [3, 3, 1, -4, 0]
        for i, player in enumerate(doc["player_data"]):
            player["records"].append(moves[i])
            player["utility"] = [i - 2, 3 - i]
        doc["round_records"][0]["winner"] = 8
        doc["round_records"].append(dict(responses=[0, 3, -4, 3, 1], winner=3, total_tokens=3))
        def read(measure):
            return run_port("longbench", "player_series", game=("json", game), measure=("text", measure))
        for measure, values in (
            ("A", [[0, 1], [1, 1], [0, 0], [0, 0], [0, 0]]),
            ("B", [[-2, 3], [-1, 2], [0, 1], [1, 0], [2, -1]]),
            ("C", [[4, 3], [8, 3], [2, 1], [-3, -4], [15, 0]]),
        ):
            with self.subTest(measure=measure):
                self.assertEqual(read(measure), {f"player_{i}": v for i, v in enumerate(values)})
        self.assertEqual(read(""), {})
        self.assertEqual(read("D"), {})
        game["choices"][0] = "player_42"
        self.assertEqual(read("B"), {})
        game["choices"][0] = "player_0"
        doc["round_records"][1]["responses"][1] = 1  # Same length and members, different multiplicities.
        self.assertEqual(read("C"), {})

    @unittest.skipUnless(find_spec("torch"), "requires tensor record machine")
    def test_integer_sums_requires_exact_writes_and_decimal_line(self):
        from residual_assembly.backends.qwen35.record_runtime import RecordMachine

        class Ascii:
            def get_vocab(self):
                return {("Ġ" if i == 32 else "Ċ" if i == 10 else chr(i)): i for i in range(128)}

        machine = RecordMachine(SimpleNamespace(tok=Ascii(), encode=lambda s: list(s.encode("ascii"))))
        series = {"player_7": [-10, 3, -2], "player_2": [4, 8, 4], "player_0": [-3, 3]}
        for damage, expected in ((None, {"player_7": -9, "player_2": 16, "player_0": 0}),
                                 ("ids", {}), ("text", {})):
            writes = []
            def emit(source, ids, *, _stages=None, _state=None):
                tokens = ids.tolist()
                literal = bytes(tokens).decode("ascii")
                writes.append((source, literal))
                # Spoil only the second readout. An accepted earlier total must be discarded.
                damaged = len(writes) == 2
                return dict(write_ids=tokens, tokens=tokens[:-1] if damaged and damage == "ids" else tokens,
                            text=literal.rstrip() if damaged and damage == "text" else literal)
            with self.subTest(damage=damage), patch.object(machine, "emit", emit), support.using_observations(
                SimpleNamespace(machine=lambda: machine)
            ):
                actual = run_port("longbench", "integer_sums", series=("json", series))
                self.assertEqual(actual, expected)
                wanted = [("-10 3 -2", "-9\n"), ("4 8 4", "16\n"), ("-3 3", "0\n")]
                self.assertEqual(writes, wanted if damage is None else wanted[:2])

    @unittest.skipUnless(find_spec("torch"), "requires tensor grid scan")
    def test_signed_grid_scores_checks_both_views_confidence_and_parity(self):
        from residual_assembly.backends.qwen35 import board_runtime
        from residual_assembly.policies._longbench import ops

        row = fixture(LONG / "passage.json")
        data = run_port("longbench", "named_windows", row=("json", row))
        def score(binding):
            return run_port("longbench", "signed_grid_scores", binding=("json", binding))
        self.assertEqual(score(data), [[0, 0], [0, 0], [3, 3], [0, 0]])
        # In the second view only one word of the winning run remains contiguous.
        narrow = [[0, 12, ["cedar", "squares"]]]
        binding = dict(data, windows=[data["windows"][0], narrow])
        self.assertEqual(score(binding), [[0, 0], [0, 1], [3, 1], [0, 0]])
        tie = deepcopy(data)
        tie["options"][0] = tie["options"][2]
        self.assertEqual(score(tie), [])
        weak = deepcopy(data)
        weak["options"][2].pop()
        self.assertEqual(score(weak), [])
        scan = board_runtime.scan
        with patch.object(board_runtime, "scan", side_effect=lambda cfg, grid: scan(cfg, grid) + 1):
            self.assertEqual(score(data), [])
        with patch.object(ops, "host_score", return_value=1):
            self.assertEqual(score(data), [])

    def test_copy_verified_controls_splice_and_requires_bool(self):
        from residual_assembly.policies._ruler import adapters

        row = fixture(BENCH / "ruler/tests/fwe-live-copy.json")
        cfg = compile_program(BENCH / "ruler/ruler.ra")
        native = "\n1. **plum**\n2. **pear**\n3. **mimt**\n"
        for passed, expected in ((False, native), (True, native.replace("mimt", "mint"))):
            # Hold the copy stage text constant. Vary only its supplied verification bit.
            with patch.object(adapters, "copy_observation", return_value={"text": " mint\n", "passed": passed}) as observe:
                result = policy.execute(cfg, {"row": row})
            ticket, = observe.call_args.args
            self.assertEqual((observe.call_count, ticket["kind"], ticket["card"]["word"]), (1, "copy", "mint"))
            self.assertEqual(result["value"], expected)
            valid, = [s for s in result["trace"] if s.get("call") == "copy_verified"]
            self.assertIs(valid["value"], passed)
            self.assertEqual(any(s.get("call") == "splice_word" for s in result["trace"]), passed)
        for flag in (1, "false", None):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "outside its bool contract"):
                run_port("ruler", "copy_verified", observation=("json", {"text": " mint\n", "passed": flag}))
        with self.assertRaises(KeyError):
            run_port("ruler", "copy_verified", observation=("json", {"text": " mint\n"}))
