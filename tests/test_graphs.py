"""RA 0.2 graph compiler, tensor routing, scope and generation boundaries."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.compiler.composition_plan import parse
from residual_assembly.compiler.graph_plan import SIGNATURES
from residual_assembly.contracts import OPERATIONS
from residual_assembly.runtime.handoffs import handoffs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/graphs"


def graph(source):
    return parse("target qwen.compose\n" + source)


class CompilerTests(unittest.TestCase):
    def test_catalog_and_requests(self):
        catalog = (EXAMPLES.parents[1] / "docs/graphs.md").read_text()
        ids = [line.split("`")[1] for line in catalog.splitlines() if line.startswith("| `graph.")]
        self.assertCountEqual(ids, ["graph." + name for name in SIGNATURES])
        shared = {"matrix": "gate", "aligned": "contrast", "fallback": "sql"}
        for source in EXAMPLES.glob("*.ra"):
            fixture = shared.get(source.stem, source.stem)
            request = json.loads((EXAMPLES / (fixture + ".json")).read_text())
            self.assertEqual(request.keys(), build_plan(compile_program(source))["inputs"].keys())

    def test_examples_and_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.tqc"
            for example in EXAMPLES.glob("*.ra"):
                config = compile_program(example)
                plan = build_plan(config)
                self.assertEqual(plan["format"], "ra.composition/4")
                path.write_text(json.dumps(plan))
                self.assertEqual(load_plan(path), config)
                plan["schedule"][0]["inputs"].append("forged")
                path.write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    load_plan(path)
        plan = build_plan(compile_program(EXAMPLES/"depots.ra"))
        self.assertEqual(plan["schedule"][2]["bindings"], ["soft_bind", "soft_bind"])
        self.assertEqual(set(SIGNATURES), {k.split(".")[1] for k in OPERATIONS if k.startswith("graph.")})
        self.assertTrue(all(OPERATIONS["graph." + op].stability == "experimental" for op in SIGNATURES))

    def test_rejections(self):
        for expr in ("subtract(x, missing)", "greater(x, 8)", "add(x)", "f.bind(x)",
                     "bind(__import__('os'))", "generate(x, 0, x)", "stop_when('bad')",
                     "choose(x, [1,1])", "split(32, 0)", "bind(True)"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                graph(f"input digit x\nlet result = {expr}\nemit result")
        for bad in ("let z = swap(b, 1, 1)", "let z = cycle(b, [2,2])",
                    "let z = permute(b, [1,2])", "let z = combine(b,a)",
                    "let z = combine(a,d)", "let a = bind(x)", "let z = cycle(b, [1,9216])"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                graph("input text x\nlet a,b = split(31,1280)\nlet c,d = split(31,1280)\n"
                      + bad + "\nlet result = forward(x)\nemit result")


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires Qwen extras")
class GraphTests(unittest.TestCase):
    def setUp(self):
        import torch
        from residual_assembly.backends.qwen35.graph import execute
        from test_native_handoff_language import IntegrationTests
        self.torch = torch
        self.execute = execute
        self.model = IntegrationTests.text_model()
        self.e = SimpleNamespace(model=self.model, head=self.model.get_output_embeddings(),
                                 body=self.model.model, encode=lambda s: [int(c) if c.isdigit() else 10 for c in s],
                                 tok=SimpleNamespace(decode=lambda ids: str(ids[0])))
        self.e.head.weight = self.e.body.embed_tokens.weight

    def run_graph(self, source, **request):
        with handoffs(lambda event: self.events.append(event), name="observe"):
            self.events = []
            return self.execute(graph(source), self.e, request)

    def test_operands(self):
        torch = self.torch
        values = []
        module = self.e.body.layers[0]
        def record(m, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            values.append(x[0].clone())
        source = ("input digit a, b\nlet x = bind(a)\nlet l = add(x, b)\n"
                  "let r = subtract(a, b)\nlet v = soft_bind(r)\nlet y = greater(l, v)\nemit y")
        with module.register_forward_pre_hook(record, with_kwargs=True):
            result = self.run_graph(source, a=6, b=2)
        self.assertEqual(len(values), 3)
        self.assertEqual(result["emitted"], "y")
        from residual_assembly.backends.qwen35.graph import TEMPLATES as template
        weights = self.e.head.weight.detach()
        for x, kind in zip(values, ("add", "subtract", "greater")):
            slots = [i for i, v in enumerate(self.e.encode(template[kind])) if v < 10][-2:]
            if kind == "greater":
                expected = torch.stack([ev.value[:10].double().softmax(0) @ weights[:10].double()
                                        for ev in self.events if ev.frame.op in ("add", "subtract")])
                torch.testing.assert_close(x[slots], expected.float())
            else:
                torch.testing.assert_close(x[slots], weights[[6,2]])
        self.assertFalse(self.e.body.embed_tokens._forward_hooks)
        for bad in (True, -1, "5", 10):
            with self.assertRaises(ValueError):
                self.run_graph(source, a=bad, b=1)

    def test_gate(self):
        t = self.torch
        module = self.e.body.layers[0].mlp.gate_proj
        w = module.weight.detach().clone()
        prompt = "abc"
        plain = "input text x\nlet y = forward(x)\nemit y"
        before = self.run_graph(plain, x=prompt)
        self.assertTrue(t.equal(self.events[-1].value, self.e.body(
            input_ids=t.tensor([[10,10,10]]), use_cache=False).last_hidden_state[0,-1]))
        source = ("input text x\nlet a, b = split(0, 12)\nlet l = swap(a, 1, 2)\n"
                  "let r = cycle(b, [0, 1, 2])\nlet p = permute(r, [1, 0, 2])\n"
                  "let g = combine(l, p)\nlet m = materialize(g)\nlet y = forward(x, g)\nemit y")
        self.run_graph(source, x=prompt)
        matrix = self.events[-2].value.matrix
        t.testing.assert_close(matrix[:3,:12], w[[0,2,1],:12])
        t.testing.assert_close(matrix[:3,12:], w[[2,1,0],12:])
        t.testing.assert_close(matrix[3:], w[3:])
        split = self.events[-1].value
        self.run_graph(source.replace("forward(x, g)", "forward(x, m)"), x=prompt)
        t.testing.assert_close(split, self.events[-1].value, atol=2e-5, rtol=2e-5)
        self.assertTrue(t.equal(module.weight, w))
        self.assertFalse(module._forward_hooks)
        self.assertEqual(before, self.run_graph(plain, x=prompt))

    def test_states(self):
        t = self.torch
        self.run_graph("input text a, b\nlet x = forward(a)\nlet y = forward(b)\n"
                       "let c = contrast(x,y)\nlet z = steer(x,y,0.25)\n"
                       "let r = align(z,[1,2,3],1)\nlet m = mean(r,c)\n"
                       "let d = choose(m,[1,2,3])\nemit d", a="1", b="2")
        x,y,c,z,r,m,d = (event.value for event in self.events)
        w = self.e.head.weight[1:4].detach()
        t.testing.assert_close(c, (x-y)/2)
        t.testing.assert_close(z, x + .25*(x-y))
        t.testing.assert_close(w@r, (w@z).roll(1))
        t.testing.assert_close(m, (r+c)/2)
        self.assertEqual(d, (w@m).argmax().item() + 1)
        from residual_assembly.backends.qwen35.graph import align
        with self.assertRaisesRegex(ValueError, "Cannot realize"):
            align(t.tensor([1., 0.]), t.tensor([[1., 0.], [0., 0.]]), 1)

    def test_return_paths(self):
        from unittest.mock import patch
        from residual_assembly.backends.qwen35.graph import Graph
        cfg = compile_program(EXAMPLES/"fallback.ra")
        first = dict(text="{}", satisfied=True, tokens=1)
        miss = dict(text="{", satisfied=False, tokens=1)
        for outputs, key in (([first], "first"), ([miss, first], "fallback")):
            with patch.object(Graph, "generate", side_effect=outputs) as fn:
                result = self.execute(cfg, self.e, {"request":"q","specification":"prefix"})
                self.assertEqual(fn.call_count, len(outputs))
                self.assertEqual(result["emitted"], key)
                self.assertEqual(result["output"], first)

    def test_generation(self):
        self.e.tok = SimpleNamespace(
            eos_token_id=31,
            decode=lambda ids, **kw: "{}" if ids else "",
            batch_decode=lambda rows, **kw: ["{}"] * len(rows),
        )
        for call in ("generate(x, 3, rule)", "generate(y, x, 0.25, 3, rule)"):
            result = self.run_graph(
                'input text x, y\nlet rule = stop_when("json")\n'
                f'let answer = {call}\nemit answer', x="1", y="23")
            self.assertEqual(result["output"], dict(text="{}", tokens=1, satisfied=True))
            self.assertFalse(self.e.body.norm._forward_hooks)
        self.e.tok.decode = lambda ids, **kw: "{"
        self.e.tok.batch_decode = lambda rows, **kw: ["{"] * len(rows)
        self.e.tok.eos_token_id = None
        with self.assertRaisesRegex(ValueError, "EOS"):
            self.run_graph('input text x\nlet r = stop_when("json")\n'
                           'let a = generate(x, 1, r)\nemit a', x="1")
