import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.policy_plan import parse
from residual_assembly.runtime.policy import execute, Port


HEADER = ["target qwen.policy", "policy ruler"]


class PolicyTests(TestCase):
    def test_select_external_operands(self):
        program = HEADER + ["input a: text", "input b: text", "input flag: bool",
                            "let out = select(flag, a, b)", "return out"]
        with TemporaryDirectory() as directory:
            source, compiled = Path(directory, "policy.ra"), Path(directory, "policy.tqc")
            source.write_text("\n".join(program))
            plan = build_plan(compile_program(source))
            compiled.write_text(json.dumps(plan))
            config = load_plan(compiled)
            for flag, expected in [(True, "first"), (False, "second")]:
                result = execute(config, {"a": "first", "b": "second", "flag": flag})
                self.assertEqual(result["value"], expected)
                self.assertEqual(result["trace"][0]["args"], ["flag", "a", "b"])
            plan["result"] = "json"
            compiled.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_plan(compiled)

    def test_return_skips_later_ports_and_keeps_inputs_intact(self):
        def change(items):
            items.append(7)
            return items

        program = HEADER + ["input row: json", "input ok: bool", "return row unless ok",
                            "let updated = change(row)", "return updated"]
        with mock.patch("residual_assembly.runtime.policy.ports_for",
                        return_value={"change": Port(("json",), "json", change)}):
            config = parse(program)
            row = [3]
            stopped = execute(config, {"row": row, "ok": False})
            self.assertEqual(stopped["trace"], [{"return": "row", "unless": "ok", "taken": True}])
            self.assertEqual(execute(config, {"row": row, "ok": True})["value"], [3, 7])
            self.assertEqual(row, [3])

    def test_invalid_programs_and_inputs(self):
        for body in [
            ["input a: bool", "return a if a"],
            ["input a: bool", "return z"],
            ["input a: bool", "let a = select(a,a,a)", "return a"],
            ["input b: int", "return b if b", "return b"],
            ["input b: bool", "input a: int", "return a if b", "return b"],
            ["input b: bool", "return b", "return b"],
            ["input b: bool", "let a = os.system(b)", "return a"],
            ["input b: bool", "let a = select(b, True, False)", "return a"],
        ]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse(HEADER + body)
        with self.assertRaises(ValueError):
            parse(["target qwen.policy", "policy importlib", "input a: int", "return a"])
        config = parse(HEADER + ["input a: number", "return a"])
        for packet in ({"a": True}, {"a": float("nan")}, {"a": 1, "label": "x"}, {}):
            with self.subTest(packet=packet), self.assertRaises(ValueError):
                execute(config, packet)

    def test_port_signature_and_output_type(self):
        body = HEADER + ["input n: int", "let answer = score(n)", "return answer"]
        with mock.patch("residual_assembly.runtime.policy.ports_for",
                        return_value={"score": Port(("number",), "text", str)}):
            with self.assertRaisesRegex(ValueError, "signature"):
                parse(body)
        with mock.patch("residual_assembly.runtime.policy.ports_for",
                        return_value={"score": Port(("int",), "int", lambda n: True)}):
            with self.assertRaisesRegex(ValueError, "contract"):
                execute(parse(body), {"n": 1})

    def test_large_intermediate_trace_preserves_return(self):
        config = parse(HEADER + ["input a: text", "input b: bool",
                                 "let out = select(b,a,a)", "return out"])
        text = "x" * 4096
        packet = {"a": text, "b": False}
        brief = execute(config, packet)
        self.assertEqual(brief["value"], text)
        self.assertEqual(brief["trace"][0]["value_summary"]["json_bytes"], 4098)
        self.assertEqual(execute(config, packet, full_trace=True)["trace"][0]["value"], text)
