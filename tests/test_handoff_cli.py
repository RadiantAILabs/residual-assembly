"""Exercise stage callbacks through the ordinary compiled-plan CLI entry point."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from residual_assembly.compiler import build_plan, compile_program
from residual_assembly.runtime.handoffs import Projection, handoffs_enabled
from residual_assembly.runtime.qexec import main


class HandoffCliTests(TestCase):
    def test_policy_returns_projected_value_and_reports_owner(self):
        called = []
        def route(event):
            called.append((event.frame.op, event.phase))
            if event.frame.op == "select" and event.phase == "after":
                self.assertEqual(event.frame.request["b"], "blue")
                return Projection("changed")
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "pick.ra"
            source.write_text("target qwen.policy\npolicy longmem\ninput x: bool\ninput a: text\ninput b: text\n"
                              "let v = select(x,a,b)\nreturn v\n")
            plan = folder / "pick.tqc"
            plan.write_text(json.dumps(build_plan(compile_program(source))))
            packet = folder / "data.json"
            packet.write_text(json.dumps(dict(x=True, a="red", b="blue")))
            stdout, stderr = io.StringIO(), io.StringIO()
            argv = ["ra-run", str(plan), "--prompt-file", str(packet), "--handoff", "example:route"]
            with (patch("sys.argv", argv), patch("residual_assembly.runtime.evidence.load_deployment", return_value=route),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                main()
            self.assertEqual(json.loads(stdout.getvalue())["value"], "changed")
            receipt = json.loads(stderr.getvalue())
            self.assertEqual(receipt["handoff"], "example:route")
            self.assertEqual(len(receipt["projections"]), 1)
            self.assertIn(("select", "before"), called)
            self.assertFalse(handoffs_enabled())

    def test_observed_native_stages_retain_original_and_returned_objects(self):
        from residual_assembly.compiler.composition_plan import parse
        from residual_assembly.runtime.handoffs import handoffs
        from residual_assembly.runtime.native_program import execute
        config = parse("target qwen.compose\nnative generate g from input.native for native:\n    emit output as raw")
        model_inputs, result = {"inputs_embeds": object()}, object()
        class Model:
            def generate(self, **kwargs):
                self.kwargs = kwargs
                return result
        model = Model()
        seen = []
        def watch(edge):
            self.assertIs(edge.frame.request, model_inputs)
            self.assertIs(edge.frame.engine, model)
            seen.append(edge.phase)
            if edge.phase == "after":
                self.assertIs(edge.frame.artifacts["raw"], result)
        with handoffs(watch, name="observe"):
            self.assertIs(execute(config, model, model_inputs).artifacts["raw"], result)
        self.assertEqual(seen, ["before", "after"])
        self.assertIs(model.kwargs["inputs_embeds"], model_inputs["inputs_embeds"])
