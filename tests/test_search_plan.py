"""Exercise search compilation, serialized validation, and the CLI/backend boundary."""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

from residual_assembly.compiler import build_plan, compile_program, load_plan, search_plan
from residual_assembly.runtime import qexec


SOURCE = r'''
# A new set of roles, with a note read before any grounding.
target qwen.search
read first = "Which note mentions \"café #2\"?"  # retain the hash in the question
ground Site_2 = "Which site?"
read next_note = "What follows?" using Site_2, first from unread
read clue = "What identifies it?" by "literal key"
read answer = "Where?" using next_note, Site_2 by "{Site_2} # {next_note} / {Site_2}"
return answer
'''
STEPS = [
    dict(op="read", name="first", question='Which note mentions "café #2"?', using=[], mode="direct"),
    dict(op="ground", name="Site_2", question="Which site?"),
    dict(op="read", name="next_note", question="What follows?", using=["Site_2", "first"], mode="unread"),
    dict(op="read", name="clue", question="What identifies it?", using=[], mode="relation", key="literal key"),
    dict(op="read", name="answer", question="Where?", using=["next_note", "Site_2"], mode="relation",
         key="{Site_2} # {next_note} / {Site_2}"),
    dict(op="return", name="answer"),
]


class SearchPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "search.ra"
        self.plan = Path(tmp.name) / "search.tqc"
        self.source.write_text(SOURCE, encoding="utf-8")

    def assert_load_rejected(self, **changes):
        plan = dict(build_plan({"search_steps": STEPS}), **changes)
        self.plan.write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            load_plan(self.plan)

    def test_compile_inspect_and_roundtrip_without_site_packages(self):
        config = compile_program(self.source)
        self.assertEqual(config, {"search_steps": STEPS})
        cmd = [sys.executable, "-S", "-m", "residual_assembly.compiler", str(self.source)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
        inspected = subprocess.check_output([*cmd, "--inspect"], env=env)
        subprocess.run([*cmd, "-o", self.plan], check=True, env=env)
        self.assertEqual(json.loads(inspected), json.loads(self.plan.read_text()))
        self.assertEqual(json.loads(inspected)["target"], "qwen.search")
        self.assertEqual(load_plan(self.plan), config)
        self.assertEqual(build_plan(load_plan(self.plan)), json.loads(inspected))

    def test_return_an_earlier_artifact_and_read_unread_without_using(self):
        config = search_plan.parse('target qwen.search\nground name = "Who?"\n'
                                   'read detail = "What?" from unread\nreturn name')
        self.assertEqual(config["search_steps"][1], dict(op="read", name="detail", question="What?",
                                                         using=[], mode="unread"))
        self.assertEqual(config["search_steps"][-1], {"op": "return", "name": "name"})

    def test_reject_malformed_source(self):
        for line in (
            'ground x = "Who?" using first', 'ground x = "Who?" from unread', 'ground x = ""',
            'ground x = true', r'ground x = "\q"', 'ground x = "unterminated',
            'read x = "Which?" using', 'read x = "Which?" using first,',
            'read x = "Which?" using (first)', 'read x = "Which?" using future',
            'read x = "Which?" from unread by "also"', 'read x = "Which?" by 1',
            'read x = "Which?" by "key" trailing', 'read 2nd = "Which?"', 'return x',
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                search_plan.parse(f'target qwen.search\nground first = "Who?"\n{line}\nreturn first')

    def test_loaded_operand_types_and_fields(self):
        for operands in (None, [], {}, {"search_steps": STEPS, "extra": []},
                         {"search_steps": {}}, {"search_steps": []}, {"search_steps": [None]}):
            with self.subTest(operands=operands):
                self.assert_load_rejected(operands=operands)
        for changes in ({"format": "ra.search/2"}, {"target": "unknown"}, {"extra": 1}):
            with self.subTest(changes=changes):
                self.assert_load_rejected(**changes)
        for index, changes in (
            (0, {"op": []}), (0, {"name": []}), (0, {"name": "one.two"}), (0, {"mode": {}}),
            (0, {"mode": "missing"}), (0, {"key": "extra"}), (0, {"using": None}),
            (1, {"question": False}), (1, {"question": "  "}), (1, {"using": []}),
            (2, {"using": [None]}), (2, {"using": [[]]}), (2, {"using": ["first", "first"]}),
            (2, {"key": "extra"}), (3, {"key": False}), (3, {"key": "  "}), (-1, {"using": []}),
        ):
            steps = STEPS.copy()
            steps[index] = dict(steps[index], **changes)
            with self.subTest(index=index, changes=changes):
                self.assert_load_rejected(operands={"search_steps": steps})
        for index, field in ((0, "name"), (0, "using"), (0, "mode"), (1, "question"), (3, "key"), (-1, "op")):
            steps = STEPS.copy()
            steps[index] = {k: v for k, v in steps[index].items() if k != field}
            with self.subTest(index=index, field=field):
                self.assert_load_rejected(operands={"search_steps": steps})

    def test_loaded_artifact_order_and_terminal_return(self):
        for steps in (
            STEPS[:-1], STEPS + [STEPS[0]], STEPS + [STEPS[-1]], [STEPS[-1]],
            [*STEPS[:1], *STEPS], [STEPS[2], *STEPS[:2], *STEPS[3:]],
            [dict(STEPS[0], using=["first"]), *STEPS[1:]],
            [*STEPS[:-1], dict(STEPS[-1], name="missing")],
        ):
            with self.subTest(steps=steps):
                self.assert_load_rejected(operands={"search_steps": steps})

    def test_reject_unsafe_or_out_of_scope_templates_in_source_and_plan(self):
        for key in ("{first.x}", "{first[0]}", "{first()}", "{first!r}", "{first:}", "{first:>{first}}",
                    "{}", "{0}", "{first", "first}", "{{first}}", "{second}"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    search_plan.parse(f'target qwen.search\nground first = "Who?"\nground second = "What?"\n'
                                      f'read result = "Which?" using first by {json.dumps(key)}\nreturn result')
                steps = [*STEPS[:4], dict(STEPS[4], using=["first"], key=key), STEPS[-1]]
                self.assert_load_rejected(operands={"search_steps": steps})


class SearchRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.config = {"search_steps": STEPS}
        self.plan = root / "search.tqc"
        self.plan.write_text(json.dumps(build_plan(self.config)))
        self.packet = {"id": "soirée", "question": "Where?", "notes": {"Z": "café", "B": "bis"}}
        self.prompt = root / "input.json"
        self.prompt.write_text(json.dumps(self.packet, ensure_ascii=False), encoding="utf-8")
        self.model = root / "checkpoint"
        self.argv = ["ra-run", str(self.plan), "--model", str(self.model), "--prompt-file", str(self.prompt)]
        backend = ModuleType("residual_assembly.backends.qwen35.search")
        self.run_search = backend.live_search = Mock()
        replace_backend = patch.dict(sys.modules, {backend.__name__: backend})
        replace_backend.start()
        self.addCleanup(replace_backend.stop)

    def test_cli_passes_ordered_packet_and_prints_backend_result(self):
        result = dict(status="returned", value="café", address="Z", artifacts={}, trace=[])
        self.run_search.return_value = result
        stdout = io.StringIO()
        with patch.object(sys, "argv", self.argv), redirect_stdout(stdout):
            qexec.main()
        self.run_search.assert_called_once_with(self.config, self.model, self.packet)
        self.assertEqual(list(self.run_search.call_args.args[2]["notes"]), ["Z", "B"])
        self.assertEqual(json.loads(stdout.getvalue()), result)

    def assert_cli_error(self, argv):
        stderr = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            qexec.main()
        self.assertEqual(error.exception.code, 2)
        return stderr.getvalue()

    def test_cli_requires_model_prompt_and_rejects_unrelated_options(self):
        self.assertIn("--prompt-file", self.assert_cli_error(self.argv[:-2]))
        self.assertIn("--model", self.assert_cli_error(self.argv[:2] + self.argv[4:]))
        for extra in (["--words", "foo"], ["--anchor", "foo"], ["--ordinal", "1"], ["--counters", "0", "0"],
                      ["--cap", "0"], ["--deployment", "mod:fn"], ["--cache-trace", "dir"],
                      ["--cache-tensors"], ["--load-bank", "file"], ["--save-bank", "file"]):
            with self.subTest(extra=extra):
                self.assert_cli_error(self.argv + extra)
        self.run_search.assert_not_called()

    def test_cli_rejects_malformed_inputs_before_dispatch(self):
        for data in (b'{', b'"\xff"', b'["question", "notes"]', b'null',
                     b'{"question":"Where?", "notes":{"A":"one", "A":"two"}}'):
            with self.subTest(data=data):
                self.prompt.write_bytes(data)
                self.assert_cli_error(self.argv)
        self.prompt.unlink()
        self.assert_cli_error(self.argv)
        self.plan.write_text('{"target":"qwen.search","operands":{"search_steps":[true]}}')
        self.assert_cli_error(self.argv)
        self.run_search.assert_not_called()

    def test_packet_validation_error_from_backend_is_a_cli_error(self):
        self.prompt.write_text(json.dumps(dict(self.packet, gold="private answer")))
        self.run_search.side_effect = ValueError("Expected only question, notes and optional id")
        self.assertIn("Expected only question, notes and optional id", self.assert_cli_error(self.argv))
