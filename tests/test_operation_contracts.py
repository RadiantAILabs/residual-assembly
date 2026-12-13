"""Conformance witnesses for the public catalog. No external services or model downloads."""
import ast
import importlib.util
import inspect
import json
import os
from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from residual_assembly import compiler
from residual_assembly.compiler import (
    core, grid_tick_plan, literal_plan, occurrence_plan, readable, record_plan, search_flow,
)
from residual_assembly.contracts import BINDINGS, OPERATIONS
from residual_assembly.language.operators import EVIDENCE_OPERATORS, MEMORY_OPERATORS
from residual_assembly.runtime import policy


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/residual_assembly"
BENCH = SRC / "benchmarks"
TORCH = importlib.util.find_spec("torch") is not None
QWEN = all(importlib.util.find_spec(p) for p in ("torch", "transformers", "safetensors"))


def compile_text(source):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / ("program.tq" if source.startswith("TARDIS") else "program.ra")
        path.write_text(source)
        return compiler.compile_program(path)


def ids(prefix):
    return {name.removeprefix(prefix + ".") for name in OPERATIONS if name.startswith(prefix + ".")}


def parse_module(path):
    return ast.parse((SRC / path).read_text())


def dispatch_map(path, variable):
    """Literal keys of a named table in the actual executor. No model import."""
    for node in ast.walk(parse_module(path)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in node.targets):
            return {ast.literal_eval(key) for key in node.value.keys}
    raise AssertionError(f"Missing {variable} in {path}")


def stage_ops(binding):
    return {stage.op for op in OPERATIONS.values() for stage in op.stages if stage.binding == binding}


def call_names(tree, functions, index, dynamic=None):
    """Case-sensitive names in actual frame constructors, expanding known opcode operands."""
    names = set()
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and ast.unparse(call.func) in functions:
            operand = call.args[index]
            if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                names.add(operand.value)
            else:
                key = ast.unparse(operand)
                if dynamic is None or key not in dynamic:
                    raise AssertionError(f"Unaccounted dispatch operand in {ast.unparse(call)}")
                names.update(dynamic[key])
    return names


def compared_ops(tree, name):
    """Literal opcode comparisons in a validator or dispatcher."""
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and ast.unparse(node.left) == name:
            if isinstance(node.ops[0], (ast.Eq, ast.In)):
                value = ast.literal_eval(node.comparators[0])
                result.update(value if isinstance(value, tuple) else (value,))
    return result


class InventoryTests(unittest.TestCase):
    def test_shipped_source_declarations_are_accounted_for(self):
        headers = set()
        for folder in (ROOT / "examples", SRC, ROOT / "tests"):
            for pattern in ("*.ra", "*.tq"):
                for path in folder.rglob(pattern):
                    statements = (line.partition("#")[0].strip() for line in path.read_text().splitlines())
                    headers.add(next(line for line in statements if line))
        compiler_headers = {"target " + b.source for b in BINDINGS} | {"TARDIS " + b.dialect for b in BINDINGS if b.dialect}
        self.assertEqual(headers, compiler_headers | {"target qwen.question_operands"})

    def test_all_compiler_targets_have_catalog_entries_and_compile(self):
        decls = {node.value for node in ast.walk(ast.parse(inspect.getsource(core.compile_program)))
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertEqual({s[7:] for s in decls if s.startswith("target qwen.")} | readable._TARGETS.keys(),
                         {binding.source for binding in BINDINGS})
        self.assertEqual({s for s in decls if s.startswith("TARDIS ")},
                         {"TARDIS " + b.dialect for b in BINDINGS if b.dialect})
        # Only dispatcher branches. A key mentioned merely to reject CLI flags must not count.
        guards = (n.test for n in ast.walk(parse_module("runtime/qexec.py")) if isinstance(n, ast.If)
                  and any(isinstance(stmt, ast.ImportFrom) for stmt in n.body))
        runtime_keys = {test.left.value for guard in guards for test in ast.walk(guard)
                        if isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.In)
                        and ast.unparse(test.comparators[0]) == "config" and isinstance(test.left, ast.Constant)}
        self.assertEqual(runtime_keys, {b.discriminator for b in BINDINGS if b.discriminator})
        for binding in BINDINGS:
            with self.subTest(binding=binding):
                path = ROOT / binding.example
                self.assertEqual(path.read_text().splitlines()[0], "target " + binding.source)
                self.assertTrue(ids(binding.family))
                config = compiler.compile_program(path)
                if binding.discriminator:
                    self.assertIn(binding.discriminator, config)
                plan = compiler.build_plan(config)
                self.assertEqual((plan["format"], plan["target"]), (binding.plan_format, binding.plan_target))
                with TemporaryDirectory() as tmp:
                    compiled = Path(tmp) / "plan.tqc"
                    compiled.write_text(json.dumps(plan))
                    self.assertEqual(compiler.load_plan(compiled), config)
                    compiled.write_text(json.dumps({**plan, "target": "unknown"}))
                    with self.assertRaises(ValueError):
                        compiler.load_plan(compiled)

    def test_lowering_tables_and_executor_opcodes(self):
        record_names = {name.lower().replace(" ", "_") for name in record_plan.TRANSITIONS}
        self.assertEqual(ids("records"), record_names | {"input", "return_lf"})
        self.assertEqual(ids("tick"), dispatch_map("backends/qwen35/arcade.py", "operations") | {"assign"})
        self.assertEqual({name.partition(".")[0] for name in ids("search")}, search_flow._OPERANDS.keys())
        self.assertEqual({name for name in ids("search") if "." in name}, {"read.relation"})
        self.assertEqual({"evidence." + n for n in ids("evidence")}, set(EVIDENCE_OPERATORS))
        self.assertLessEqual({op.name for op in MEMORY_OPERATORS.values()}, OPERATIONS.keys())
        self.assertEqual({"literal." + n for n in literal_plan.ORDERS},
                         {"literal." + n for n in ids("literal") - {"aligned", "read", "emit", "release", "return_lf", "single_head", "retry_fitted"}})
        self.assertEqual({"spans.input_" + n for n in core.BINDINGS.values()},
                         {k for k in OPERATIONS if k.startswith("spans.input_")})
        self.assertEqual({"spans.stop_" + n for n in core.STOPS.values()},
                         {k for k in OPERATIONS if k.startswith("spans.stop_")})
        self.assertEqual(set(core.ADDRESSES.values()), {"forward", "reverse", "model"})
        for node in ast.walk(parse_module("backends/qwen35/memory_runtime.py")):
            if isinstance(node, ast.MatchSequence):
                opcode = node.patterns[0]
                self.assertIn("memory." + ast.literal_eval(opcode.value), OPERATIONS)
        for src, target in (("backends/qwen35/board_runtime.py", "grid"), ("backends/qwen35/record_runtime.py", "records")):
            for node in ast.walk(parse_module(src)):
                if isinstance(node, ast.Compare) and ast.unparse(node.left) == "op" and isinstance(node.ops[0], ast.Eq):
                    self.assertIn(target + "." + ast.literal_eval(node.comparators[0]).lower().replace(" ", "_"), OPERATIONS)
        self.assertLessEqual({op.lower() for op in dispatch_map("backends/qwen35/board_runtime.py", "binary_ops")}, ids("grid"))

    def test_registered_policy_ports_and_independent_signatures(self):
        actual = {f"policy.{scope}.{name}": (port.inputs, port.output)
                  for scope in policy.POLICIES for name, port in policy.ports_for(scope).items()}
        catalog = {op.id: (tuple(arg.split(":")[1] for arg in op.inputs), op.output)
                   for op in OPERATIONS.values() if op.status == "port"}
        self.assertEqual(catalog, actual)

    def test_public_search_frame_names_follow_instruction_and_nested_dispatch(self):
        tree = parse_module("backends/qwen35/search.py")
        nested = {n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and n.func.attr == "boundary"
                  and len(n.args) == 2 and isinstance(n.args[1], ast.Constant)}
        inner = set().union(*(call_names(parse_module("backends/qwen35/" + path), {"reader_operation"}, 0)
                              for path in ("search_native.py", "search_relation.py", "search_evidence.py")))
        expected = set(search_flow._OPERANDS) | nested | inner
        self.assertEqual(ids("handoff.search"), expected)
        self.assertEqual(stage_ops("search"), expected)

    def test_evidence_and_policy_stage_families_match_dispatch(self):
        from residual_assembly.language.operators.evidence import HANDOFF
        evidence = parse_module("runtime/evidence.py")
        standalone = set(EVIDENCE_OPERATORS) - {"evidence.receive"}
        stages = call_names(evidence, {"stage"}, 1, {
            "instruction['op']": standalone, "HANDOFF.name": {HANDOFF.name}})
        writer = parse_module("backends/qwen35/evidence_deployment/writer.py")
        stages.update(call_names(writer, {"operation"}, 2))
        self.assertEqual(stages, stage_ops("evidence"))
        for call in ast.walk(writer):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == "operation":
                self.assertEqual([ast.literal_eval(arg) for arg in call.args[:2]], ["qwen.evidence", 4])
                self.assertEqual(ast.literal_eval(call.args[3]), {"op": "evidence.receive"})
        self.assertEqual(stage_ops("policy"), {"<registered port>", "select", "return"})
        # Each named port is dispatched under its actual op and its namespace in the instruction.
        vm = parse_module("runtime/policy.py")
        call, = [n for n in ast.walk(vm) if isinstance(n, ast.Call) and ast.unparse(n.func) == "operation"]
        self.assertEqual(ast.unparse(call.args[2]), "op")
        self.assertEqual(ast.unparse(call.args[3]), "dict(step, policy=config['policy'])")

    def test_reached_stages_have_behavioral_checks_and_cover_each_binding(self):
        bindings = set()
        for op in OPERATIONS.values():
            for stage in op.stages:
                with self.subTest(operation=op.id, binding=stage.binding, stage=stage.op):
                    bindings.add(stage.binding)
                    self.assertTrue(all((stage.op, stage.original, stage.owner, stage.resumption, stage.postcondition)))
                    self.assertTrue(stage.checks)
                    self.assertLessEqual(set(stage.checks), set(op.checks))
                    self.assertTrue(any(".test_" in check and ".InventoryTests." not in check
                                        for check in stage.checks))
        self.assertEqual(bindings, {b.family for b in BINDINGS} | {"native_sites"})
        # Distinct producers can send the same frame name on the same target.
        # Dropping the count-head handoff, for example, still leaves a copy "read".
        for binding, name, expected in (
            ("lookup", "read", {"lookup.read_embeddings", "python.occurrence_count_head"}),
            ("evidence", "evidence.handoff", {"handoff.evidence.standalone.handoff", "handoff.evidence.handoff"}),
        ):
            self.assertEqual({op.id for op in OPERATIONS.values()
                              if any((s.binding, s.op) == (binding, name) for s in op.stages)}, expected)

    def test_physical_site_families_follow_loaded_modules(self):
        from residual_assembly.backends.qwen35.native_handoff import available_sites
        body = SimpleNamespace(embed_tokens=object(), norm=object(), layers=[
            SimpleNamespace(mlp=object(), self_attn=object()), SimpleNamespace(mlp=object(), linear_attn=object())])
        named = (("", None), ("model.layers.0.self_attn.q_proj", object()))
        model = SimpleNamespace(model=body, named_modules=lambda: named, get_output_embeddings=object)
        expanded = set()
        for site in stage_ops("native_sites"):
            if site == "module:<path>":
                expanded.update("module:" + path for path, _ in named if path)
            elif "[i]" in site:
                indices = {"full_attention": [0], "linear_attention": [1]}.get(site.split(".")[-1], [0, 1])
                expanded.update(site.replace("[i]", f"[{i}]") for i in indices)
            else:
                expanded.add(site)
        self.assertEqual(expanded, set(available_sites(model, include_named=True)))

    def test_structured_stage_families_follow_frame_constructors_and_opcode_domains(self):
        root = "backends/qwen35/"
        frames = {"stages.open", "stages.call", "self.stages.call"}
        board = parse_module(root + "board_runtime.py")
        board_vm = parse_module("compiler/board_plan.py")
        scan_ops = compared_ops(board_vm, "op") | {"CONST n"}
        shared_writer = next(node for node in board.body if getattr(node, "name", None) == "GridMachine")
        writer_methods = [node for node in shared_writer.body if getattr(node, "name", None) in ("_finish", "_emit")]
        writer = set().union(*(call_names(node, frames, 1) for node in writer_methods))
        self.assertEqual(stage_ops("grid"), call_names(board, frames, 1, {"op": scan_ops}))
        self.assertEqual(stage_ops("records"), writer | call_names(parse_module(root + "record_runtime.py"),
                         frames, 1, {"op": record_plan.TRANSITIONS}))
        arcade = root + "arcade.py"
        self.assertEqual(stage_ops("tick"), call_names(parse_module(arcade), frames, 1,
                                                     {"op": dispatch_map(arcade, "operations")}))
        memory = parse_module(root + "memory_runtime.py")
        self.assertEqual(stage_ops("memory"), call_names(memory, frames, 1, {"op": compared_ops(memory, "op")}))
        counters = parse_module(root + "counter_machine.py")
        row_kind, = [n.value for n in ast.walk(counters) if isinstance(n, ast.Assign)
                     and ast.unparse(n.targets[0]) == "op" and isinstance(n.value, ast.IfExp)]
        self.assertEqual(stage_ops("counters"), call_names(counters, frames, 1, {
            "kind": compared_ops(counters, "kind"), "op": (row_kind.body.value, row_kind.orelse.value)}))

    def test_generation_stage_families_follow_each_decoder(self):
        root = "backends/qwen35/"
        transfer = parse_module(root + "transfer_runtime.py")
        edits = call_names(parse_module(root + "operators/operator_hooks.py"), {"self.rounded"}, 0)
        request = call_names(transfer, {"operation"}, 2, {"op": ()})
        helpers = next(node for node in transfer.body if getattr(node, "name", None) == "GenerationStages")
        emission = call_names(helpers, {"self.send"}, 0, {"op": ()})

        def decoder(tree, dynamic=None):
            names = call_names(tree, {"stages.send", "stages.tensor", "self.stages.tensor"}, 0, dynamic)
            functions = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
            if "stages.emit" in functions:
                names.update(emission)
            if "run_request" in functions:
                names.update(request)
            return names

        self.assertEqual({"request"}, request)
        self.assertEqual({"emit"}, emission)
        all_transfer = decoder(transfer, {"stage": edits})
        self.assertEqual(stage_ops("spans"), all_transfer)
        self.assertEqual(stage_ops("generate"), all_transfer - edits - {"retain_cache", "boundary", "boundary_readout"})
        for binding, path in (("literal", root + "literal_runtime.py"), ("reversal", "runtime/qrun.py"),
                              ("lookup", root + "occurrence.py"), ("residual_lookup", root + "residual_lookup.py")):
            with self.subTest(binding=binding):
                self.assertEqual(stage_ops(binding), decoder(parse_module(path)))
        classic = parse_module(root + "composition.py")
        self.assertEqual(stage_ops("compose"), decoder(classic) | call_names(classic, {"operation"}, 2) | emission)

    def test_fixed_and_stage_instruction_drift(self):
        from residual_assembly.compiler import board_plan, composition_plan, operator_plan
        # Instructions of a fused kernel do not survive as individual plan keys.
        lookup = {k: OPERATIONS["lookup." + k].surface.split(" / ")[0] for k in ids("lookup")}
        self.assertEqual(set(lookup.values()), {*occurrence_plan.BODY, "RETURN LF", "RELEASE"})
        self.assertEqual(board_plan.TAIL, ["STORE", "END", "READ TOP_LEFT", "WRITE DECIMAL", "RETURN LF"])
        compiled_edits = {kw.value.value for kw in ast.walk(ast.parse(inspect.getsource(operator_plan.instruction)))
                          if isinstance(kw, ast.keyword) and kw.arg == "op"}
        self.assertEqual(compiled_edits, {op.id.split(".")[-1] for op in OPERATIONS.values()
                                         if op.lowering.startswith("compiler.operator_plan")
                                         and op.dispatch == "backends.qwen35.operators.operator_hooks"})
        for path, family in [("compiler/composition_plan.py", "compose"), ("compiler/search_plan.py", "search")]:
            emitted = {kw.value.value for kw in ast.walk(parse_module(path))
                       if isinstance(kw, ast.keyword) and kw.arg == "op" and isinstance(kw.value, ast.Constant)}
            self.assertLessEqual(emitted, ids(family))
        # capture/replace come from a regex capture and do not appear as constant op= keywords.
        bindings = set()
        for node in ast.walk(ast.parse(inspect.getsource(composition_plan.validate_generation))):
            if isinstance(node, ast.Compare) and ast.unparse(node.left) == "op":
                value = ast.literal_eval(node.comparators[0])
                bindings.update(value if isinstance(value, tuple) else [value])
        self.assertEqual(bindings, ids("compose") - {"generate", "tokens", "prompt_argmax"})

        # Exercise both routes into the validator, including dynamically named capture/replace.
        source = """target qwen.compose
generate first from input.tokens for 1:
    capture attention block[3].head[1] at decision 0 as focus
    capture final_norm at decision 0 as row
    emit tokens as ids
generate second from prompt_argmax(focus) + ids for 1:
    replace final_norm at decision 0 from row
    emit tokens as result
"""
        native = "native forward probe from result:\n    emit output as raw"
        for tail, key in (("", "generations"), (native, "native_program")):
            with self.subTest(key=key):
                config = compile_text(source + tail)
                emitted = [b["op"] for c in config[key][:2] for b in c["bindings"]]
                self.assertEqual(set(emitted), bindings)
                self.assertEqual(config[key][1]["prompt"], [{"op": "prompt_argmax", "name": "focus"}, "ids"])
                config[key][1]["bindings"][0]["op"] = "misspelled"
                with self.assertRaisesRegex(ValueError, "Invalid generation binding"):
                    compiler.build_plan(config)

    def test_native_opcodes_reach_runtime_dispatch(self):
        from residual_assembly.compiler import native_plan
        from residual_assembly.runtime import native_program

        # Compare the source parser's opcodes, the runtime loop that appends each executed
        # step, and the compiled operations whose public owners are recorded in the plan.
        opcodes = {kw.value.value for kw in ast.walk(ast.parse(inspect.getsource(native_plan.parse_operation)))
                   if isinstance(kw, ast.keyword) and kw.arg == "op"}
        execute = ast.parse(inspect.getsource(native_program.execute))
        loop, = [n for n in ast.walk(execute) if isinstance(n, ast.For)
                 and any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                         and ast.unparse(s.value.func) == "steps.append" for s in n.body)]
        dispatched = set()
        for node in ast.walk(loop):
            if isinstance(node, ast.Compare) and ast.unparse(node.left) == "call.get('op')":
                value = ast.literal_eval(node.comparators[0])
                dispatched.update(value if isinstance(value, tuple) else [value])
        self.assertEqual(dispatched, opcodes)
        # The observed name is the step opcode, with the RA call as the default.
        framed, = [n for n in ast.walk(loop) if isinstance(n, ast.Call) and ast.unparse(n.func) == "operation"]
        self.assertEqual(ast.unparse(framed.args[2]), "op")
        discriminator, = [n.value for n in ast.walk(loop) if isinstance(n, ast.Assign)
                          and ast.unparse(n.targets[0]) == "op"]
        self.assertEqual(ast.unparse(discriminator.func), "call.get")
        self.assertEqual(discriminator.args[0].value, "op")
        self.assertEqual(stage_ops("native"), opcodes | {discriminator.args[1].value})
        contracts = {"native": "generate", "forward": "forward", "resume": "resume", "project": "project_artifact"}
        self.assertEqual(opcodes, contracts.keys())
        config = compiler.compile_program(ROOT / "examples/native/forward-resume.ra")
        calls = config["native_program"]
        self.assertEqual({c["op"] for c in calls if "op" in c}, opcodes)
        plan = compiler.build_plan(config)
        owners = {"native": "model.generate", "forward": "model.__call__", "resume": "host.resume",
                  "project": "host", None: "ra"}
        self.assertEqual(plan["schedule"], [{"name": c["name"], "owner": owners[c.get("op")]} for c in calls])
        for name in contracts.values():
            self.assertIn("native." + name, OPERATIONS)
        self.assertEqual(native_plan.NATIVE_KINDS, {"tokens": "tokens", "output": "native_output", "cache": "cache"})
        self.assertEqual(native_plan.FORWARD_KINDS, {"output": "forward_output", "cache": "cache"})

    @unittest.skipUnless(QWEN, "requires Qwen composition backend")
    def test_ra_bindings_reach_distinct_executor_slots(self):
        from residual_assembly.backends.qwen35.composition import _bindings

        src = """target qwen.compose
generate reader from input.tokens for 2:
    capture final_norm at decision 1 as row
    capture attention block[3].head[1] at decision 0 as focus
    emit tokens as ids
generate writer from prompt_argmax(focus) for 2:
    replace final_norm at decision 0 from row
    emit tokens as answer
"""
        for tail, key in (("", "generations"), ("native forward last from answer:\n    emit output as raw", "native_program")):
            with self.subTest(key=key):
                reader, writer = compile_text(src + tail)[key][:2]
                self.assertEqual(_bindings(reader), ("ids", {1: "row"}, {}, {0: [
                    {"op": "capture_attention", "name": "focus", "decision": 0, "block": 3, "head": 1}]}))
                self.assertEqual(_bindings(writer), ("answer", {}, {0: "row"}, {}))

    def test_public_cli_and_checker_references(self):
        proc = subprocess.run([sys.executable, "-m", "residual_assembly.contracts", "memory.read"],
                              check=True, capture_output=True, text=True)
        record = json.loads(proc.stdout)
        self.assertEqual((record["id"], record["inputs"], record["status"]),
                         ("memory.read", ["address", "bank"], "compiled"))
        self.assertEqual(record["check_command"], "python -m residual_assembly.contracts memory.read --check")
        proc = subprocess.run([sys.executable, "-m", "residual_assembly.contracts", "memory.re"],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        checked = subprocess.run([sys.executable, "-m", "residual_assembly.contracts", "--check",
                                  "python.verify_field_donor"], capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("Ran 1 test", checked.stderr)
        # Validate unittest selectors against actual definitions without importing optional extras.
        modules = {}
        for selector in {s for op in OPERATIONS.values() for s in op.checks}:
            module, *names = selector.split(".")
            if module not in modules:
                modules[module] = ast.parse((ROOT / "tests" / f"{module}.py").read_text()).body
            body = modules[module]
            for name in names:
                found = [node for node in body if getattr(node, "name", None) == name]
                self.assertEqual(len(found), 1, selector)
                body = found[0].body


class EmbeddedTests(unittest.TestCase):
    vendor = SRC / "backends/qwen35/evidence_deployment/vendor/question_operands"

    def test_manifests_match_their_executor_and_require_specialized_loader(self):
        records = [op for op in OPERATIONS.values() if op.id.startswith("question_operands.")]
        self.assertEqual({op.surface for op in records},
                         {p.relative_to(self.vendor).as_posix() for p in self.vendor.rglob("*.ra")})
        for op in records:
            with self.subTest(operation=op.id):
                path = self.vendor / op.surface
                module = SRC.joinpath(*op.lowering.split(".")[:-1])
                module = module / "__init__.py" if module.is_dir() else module.with_suffix(".py")
                body = ast.parse(module.read_text()).body
                stages, = [ast.literal_eval(n.value) for n in body if isinstance(n, ast.Assign)
                           and ast.unparse(n.targets[0]) == "STAGES"]
                self.assertEqual(path.read_text().splitlines(), ["target qwen.question_operands", *stages])
                with self.assertRaises(ValueError):
                    compiler.compile_program(path)

    def test_conditional_order_executes_only_the_selected_readers(self):
        # Load the real router with controlled reader results, including both abstention paths.
        name = "contract_order_fixture"
        spec = importlib.util.spec_from_file_location(name, self.vendor / "order/__init__.py")
        router = importlib.util.module_from_spec(spec)
        primary, earlier = Mock(), Mock()
        deps = {name: router, name + ".primary": SimpleNamespace(question_operands=primary),
                name + ".earlier": SimpleNamespace(question_operands=earlier),
                name + ".earlier.question_operands": earlier}
        with patch.dict(sys.modules, deps):
            spec.loader.exec_module(router)
        self.assertEqual(router.inspect_plan()["target"], "qwen.question_operands")
        first = dict(ordered_roles=["weekday", "status"])
        primary.parse.return_value = first
        self.assertIs(router.parse("which?", ["a", "b"]), first)
        earlier.parse.assert_not_called()
        first.update(ordered_roles=[], order_problem="empty", request_frame={})
        for roles, digest in ((["status", "weekday"], router.EARLIER), ([], None)):
            earlier.parse.return_value = dict(ordered_roles=roles, request_layout=None, order_problem="no frame")
            result = router.parse("which?", ["b", "a"])
            earlier.parse.assert_called_with("which?", ["b", "a"])
            self.assertEqual(result["request_frame"]["route"]["selected_sha256"], digest)
            self.assertEqual(result["ordered_roles"], roles)
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "route.ra").write_text("target qwen.question_operands\n" + "\n".join(reversed(router.STAGES)))
            with patch.object(router, "__file__", str(Path(tmp) / "__init__.py")):
                router.inspect_plan.cache_clear()
                with self.assertRaisesRegex(ValueError, "unsupported conditional order"):
                    router.parse("which?", [])


class DialectTests(unittest.TestCase):
    def test_macros_replace_whole_operands_and_check_expanded_body(self):
        lines = ["FUNC PUSH N", "CONST $N", "END_FUNC", "FUNC TWICE X", "CALL PUSH $X",
                 "CALL PUSH $X", "SUB", "END_FUNC", "CALL TWICE -7"]
        self.assertEqual(compiler.expand_functions(lines), ["CONST -7", "CONST -7", "SUB"])
        with self.assertRaisesRegex(ValueError, "expects"):
            compiler.expand_functions([*lines[:-1], "CALL TWICE"])
        with self.assertRaisesRegex(ValueError, "Unbound"):
            compiler.expand_functions(["FUNC F N", "CONST $M", "END_FUNC"])

    def test_fixed_kernels_and_private_policy_target(self):
        from residual_assembly.policies._ruler.adapters import copy_config
        from residual_assembly.policies._ruler.posttrained_plan import EXPERIMENT
        self.assertEqual(copy_config(), {"occurrence": "predecessor", "finish": "return_lf", "target": EXPERIMENT})
        with self.assertRaises(ValueError):
            compiler.compile_program(SRC / "policies/_ruler/posttrained-copy.tq")
        for finish, lowered in [("RELEASE", "native"), ("RETURN LF", "return_lf")]:
            ops = ["TARDIS 0.4", *occurrence_plan.BODY, finish]
            self.assertEqual(compile_text("\n".join(ops)), {"occurrence": "predecessor", "finish": lowered})
            for index in range(1, len(ops)):
                with self.subTest(missing=ops[index]), self.assertRaises(ValueError):
                    compile_text("\n".join(ops[:index] + ops[index + 1:]))
        reversal = "target qwen.reversal\nfor each output token:\n    read reverse gain 1.5\n    suppress conflict once\n    emit greedy"
        self.assertEqual(compile_text(reversal), {"address": "external", "scale": 1.5, "suppress": True})
        for bad in ("read forward gain 1", "read attention gain 2"):
            with self.assertRaises(ValueError):
                compile_text(reversal.replace("read reverse gain 1.5", bad))

    def test_span_source_positions_and_empty_matches(self):
        from residual_assembly.backends.qwen35.transfer_runtime import source_slots, _source_position
        from test_literal_generation import CharacterTokenizer
        tokenizer = CharacterTokenizer()
        cases = {
            "data_digits": ("2 7\nred fig", [0, 2]),
            "data_words": ("2 7\nred fig", list(range(4, 11))),
            "data_last_word": ("2 7\nred fig", [8, 9, 10]),
            "queried_word": ("The first letter of elm is", [20, 21, 22]),
            "operands": ("test: 8 + 6 =", [6, 10]),
            "list": ("List: red ox\nCopy:", list(range(6, 12))),
            "mixed_words": ("red 23 ox", [0, 1, 2, 7, 8]),
        }
        for binding, (prompt, positions) in cases.items():
            with self.subTest(binding=binding):
                self.assertEqual(source_slots(tokenizer, prompt, binding)[1], positions)
                with self.assertRaises(ValueError):
                    source_slots(tokenizer, "!?", binding)
        self.assertEqual([_source_position("reverse", [3, 9, 10], i, None, 1) for i in range(4)], [10, 9, 3, None])

    def test_stage_specific_edits_and_invalid_operands(self):
        from residual_assembly.compiler.operator_plan import instruction, validate_ops
        examples = {
            "B12 SUBTRACT PCA .75": {"op": "subtract_pca", "fraction": .75},
            "B12 REDIRECT PCA .25": {"op": "redirect_pca", "fraction": .25},
            "B12 ADD FORMAT GAIN -2": {"op": "add_format", "gain": -2},
            "B12 ADD SHARED GAIN 3": {"op": "add_shared", "gain": 3},
            "B12 ADD TASK COPY SHARED -1 SPECIFIC 2": {"op": "add_task", "task": "copy", "shared": -1, "specific": 2},
            "B12 ADD SIGNAL REVERSE WRONG GAIN 2": {"op": "add_signal", "task": "reverse", "direction": "wrong", "gain": 2},
            "B12 SCALE 0": {"op": "scale", "gain": 0},
            "B12 RESTORE RMS": {"op": "restore_rms"},
            "POST27 H1 GAIN .25": {"op": "h1_gain", "gain": .25},
            "POST27 SCALE -1": {"op": "scale", "gain": -1},
            "POST27 RESTORE RMS": {"op": "restore_rms"},
        }
        for line, expected in examples.items():
            stage = line.split()[0].lower()
            with self.subTest(line=line):
                self.assertIn("spans." + expected["op"], OPERATIONS)
                self.assertEqual(instruction(line), expected)
                validate_ops([expected], stage)
                with self.assertRaises(ValueError):
                    validate_ops([dict(expected, extra=True)], stage)
        for bad in ("B12 REDIRECT PCA 1.1", "B12 ADD SIGNAL COPY OTHER GAIN 1", "POST27 SCALE nan"):
            with self.assertRaises(ValueError):
                validate_ops([instruction(bad)], bad.split()[0].lower())
        program = (ROOT / "examples/bindings/copy-source.ra").read_text().replace(
            "    read forward", "    retain clean prefill\n    prefill scale 0.25\n    read forward\n"
            "    after attention h1 gain 2\n    observe boundary\n    suppress boundary until steps 2")
        config = compile_text(program)
        self.assertEqual((config["prefill_cache"], config["post27"], config["observe_boundary"], config["boundary_until"]),
                         ("clean", [{"op": "h1_gain", "gain": 2}], True, 2))
        with self.assertRaises(ValueError):
            compile_text(program.replace("data_line", "first_symbol"))

    @unittest.skipUnless(TORCH, "requires torch")
    def test_edit_formulas_and_order_against_distinct_vectors(self):
        import torch
        from residual_assembly.backends.qwen35.operators.operator_hooks import block12, post_attention
        from residual_assembly.compiler.operator_plan import instruction
        ref = torch.tensor([5., -2.])
        fit = {"mu": torch.tensor([1., 1.]), "U": torch.tensor([[1.], [0.]]),
               "W": torch.tensor([[0.], [1.]]), "s": torch.tensor([1., -2.]),
               "copy.q": torch.tensor([-3., 4.]), "copy.d": torch.tensor([-2., 2.]),
               "format_shift": torch.tensor([2., 3.])}
        banks = {"fit": fit, "signal": {"copy.right": torch.tensor([2., -4.])}}
        for line, expected in [("SUBTRACT PCA .5", [3., -2.]), ("REDIRECT PCA .5", [5., -4.]),
                               ("ADD TASK COPY SHARED 2 SPECIFIC -1", [10., -10.]),
                               ("ADD TASK COPY SHARED 1 SPECIFIC 1", [3., 0.]),
                               ("ADD FORMAT GAIN 2", [9., 4.]), ("ADD SHARED GAIN -2", [3., 2.]),
                               ("ADD SIGNAL COPY RIGHT GAIN -1", [3., 2.])]:
            with self.subTest(line=line):
                self.assertEqual(block12(ref, [instruction("B12 " + line)], banks).tolist(), expected)
        scale = instruction("B12 SCALE -2")
        restore = instruction("B12 RESTORE RMS")
        self.assertTrue(torch.allclose(block12(ref, [scale, restore], banks), -ref))
        with self.assertRaisesRegex(ValueError, "zero"):
            block12(ref, [instruction("B12 SCALE 0"), restore], banks)
        addressed = torch.tensor([2., 8.])
        gain = instruction("POST27 H1 GAIN 0.5")
        self.assertEqual(post_attention(ref, addressed, [scale, gain]).tolist(), [.5, -9.])
        self.assertEqual(post_attention(ref, addressed, [gain, scale]).tolist(), [-7., -6.])


class GridAndRecordTests(unittest.TestCase):
    def test_scan_postfix_and_direction_against_full_state(self):
        from residual_assembly.policies._longbench.compiled import scalar_scan
        source = "target qwen.grid\nscan from bottom_right exit -4:\n    store max(cell - min(right,down), -3)"
        config = compile_text(source)
        self.assertEqual(config["board_ops"], ["CELL", "RIGHT", "DOWN", "MIN", "SUB", "CONST -3", "MAX"])
        self.assertEqual(scalar_scan(config, [[5, 7, 1], [-1, 3, -2]]), [[7, 8, -1], [-2, 1, 2]])
        with self.assertRaises(ValueError):
            compiler.build_plan(dict(config, board_ops=["CONST -3", "SUB"]))
        with self.assertRaises(ValueError):
            scalar_scan(config, [[2, 9], [4]])

    def test_each_record_opcode_in_a_typed_pipeline(self):
        seen = set()
        for path, output, ops in (
            ("words.reverse.join_space", "characters", ["WORDS", "REVERSE", "JOIN SPACE", "WRITE CHARACTERS"]),
            ("words.last.first_character", "characters", ["WORDS", "LAST", "FIRST CHARACTER", "WRITE CHARACTERS"]),
            ("integers.sum", "decimal", ["INTEGERS", "SUM", "WRITE DECIMAL"]),
        ):
            cfg = compile_text(f"target qwen.records\nemit input.{path} as {output}")
            self.assertEqual(cfg["record_ops"], ops)
            seen.update(ops)
            for i, op in enumerate(ops):
                # Applying the operation to a value of another type must fail even for unused output.
                wrong = "WORDS" if record_plan.TRANSITIONS[op][0] != "words" else "INTEGERS"
                with self.subTest(op=op), self.assertRaises(ValueError):
                    compiler.build_plan({"record_ops": [wrong, op, *ops[i + 1:]]})
        self.assertEqual(seen, set(record_plan.TRANSITIONS))

    @unittest.skipUnless(TORCH, "requires torch")
    def test_real_record_machine_proposed_ids_and_rejections(self):
        from residual_assembly.backends.qwen35.record_runtime import RecordMachine
        class Tokenizer:
            def get_vocab(self):
                return {("Ġ" if i == 32 else "Ċ" if i == 10 else chr(i)): i for i in range(128)}
        machine = RecordMachine(SimpleNamespace(tok=Tokenizer(), encode=lambda s: list(s.encode())))
        machine.emit = lambda _, ids, *, _stages=None, _state=None: bytes(ids.tolist()).decode()
        text = "aa -2 b 003 aa -7 ox"
        for path, kind, expected in (("integers.sum", "decimal", "-6\n"),
                                     ("words.reverse.join_space", "characters", "ox aa b aa\n"),
                                     ("words.last.first_character", "characters", "o\n")):
            cfg = compile_text(f"target qwen.records\nemit input.{path} as {kind}")
            self.assertEqual(machine.run(cfg, text), expected)
            with self.assertRaises(ValueError):
                machine.run(cfg, "word -oops")
        with self.assertRaisesRegex(ValueError, "LAST"):
            machine.run(cfg, "123")


class MemoryCounterTests(unittest.TestCase):
    def test_counted_take_resolves_labels_after_expansion(self):
        src = "target qwen.counters\ncounters left,right\nagain:\ntake 2 from left else done\ninc right -> again\ndone:\nhalt"
        self.assertEqual(compile_text(src)["counter_ops"],
                         [["decjz", 0, 3, 1], ["decjz", 0, 3, 2], ["inc", 1, 0], ["halt"]])
        for bad in (src.replace("else done", "else missing"), src.replace("take 2", "take 0"), src.replace("right -> again", "third -> again")):
            with self.assertRaises(ValueError):
                compile_text(bad)

    def test_readable_snapshot_macros_and_scope(self):
        src = """target qwen.memory
carry = read(slots.last).value
for key in slots:
    old = read(key)
    write(key, carry)
    carry = old.value
    copy = carry
    clear(key)
    emit old
    emit read(key)
"""
        expected = [["read", "LAST(SLOTS)", "read_result"], ["value", "read_result", "carry"],
                    ["for", "key", [["read", "key", "old"], ["write", "key", "carry"],
                                    ["value", "old", "carry"], ["bind", "carry", "copy"],
                                    ["clear", "key"], ["emit", "old"],
                                    ["read", "key", "read_result"], ["emit", "read_result"]]]]
        self.assertEqual(compiler.build_plan(compile_text(src))["instructions"], expected)
        for bad in (src.replace("write(key, carry)", "write(key, old)"),
                    src + "emit old\n", src.replace("slots.last", "requests.last")):
            with self.assertRaises(ValueError):
                compile_text(bad)

    @unittest.skipUnless(QWEN, "requires Qwen tensor dependencies")
    def test_snapshot_after_overwrite_clear_and_empty_address_list(self):
        import torch
        from residual_assembly.backends.qwen35.memory_port import apply_routed_memory
        from residual_assembly.backends.qwen35.memory_runtime import execute
        # Inject *only* the Qwen route. Both the interpreter and passive port are real.
        class Routed:
            registers, depth, capacity, width = "DIJKM", 1, 5, 2
            empty = torch.tensor([-2., 4., 0.])

            def advance(self, bank, opcode, address, value):
                slot = torch.eye(5)[self.registers.index(address)]
                bus = torch.eye(3)["ABC".index(opcode)]
                return apply_routed_memory(bank, value, self.empty, slot, bus)

        route = Routed()
        initial = route.empty.repeat(5, 1)
        initial[0, -1] = 1  # Occupied marker, identical payload to an absent row.
        initial[3] = torch.tensor([8.25, -3.5, 1.])
        src = """target qwen.memory
carry = read(requests.last).value
for k in requests:
    before = read(k)
    write(k, carry)
    written = read(k)
    clear(k)
    emit before
    emit written
    emit read(k)
"""
        block = compiler.build_plan(compile_text(src))["instructions"]
        final, out = execute(route, initial, ["D", "D", "K"], block)
        self.assertEqual([e.present for e in out], [True, True, False, False, True, False, True, True, False])
        self.assertEqual([e.value.tolist() for e in out[:3]], [[-2., 4.], [8.25, -3.5], [-2., 4.]])
        self.assertTrue(torch.equal(final, route.empty.repeat(5, 1)))
        self.assertEqual(initial[3].tolist(), [8.25, -3.5, 1.])
        with self.assertRaisesRegex(ValueError, "LAST"):
            execute(route, initial, [], block)


class ArcadeTests(unittest.TestCase):
    def test_gate_lowering_correct_operands_and_bad_types(self):
        lines = compiler.compile_program(ROOT / "examples/snake/snake.ra")["grid_tick_source"]
        cases = {
            "and": ("head & food", ["head", "food"], "head & length"),
            "or": ("head | food", ["head", "food"], "head | length"),
            "xor": ("food ^ head", ["food", "head"], "food ^ ages"),
            "not": ("~requested", ["requested"], "not(requested)"),
            "choose": ("choose(food, ages, next_ages)", ["food", "ages", "next_ages"], "choose(ages, head, food)"),
            "opposite": ("opposite(requested)", ["requested"], "opposite(head)"),
            "shift": ("shift(food, heading)", ["food", "heading"], "shift(heading, food)"),
            "any_bit": ("any_bit(food)", ["food"], "any_bit(length)"),
            "all_bits": ("all_bits(length)", ["length"], "all_bits(ages)"),
            "bits_set": ("bits_set(ages)", ["ages"], "bits_set(length)"),
            "high_bits_set": ("high_bits_set(ages)", ["ages"], "high_bits_set(head)"),
            "increment_if": ("increment_if(length, dead)", ["length", "dead"], "increment_if(length, head)"),
            "decrement_if": ("decrement_if(ages, food)", ["ages", "food"], "decrement_if(ages, dead)"),
            "spread": ("spread(length)", ["length"], "spread(ages)"),
        }
        for op, (expr, args, bad) in cases.items():
            with self.subTest(op=op):
                plan = grid_tick_plan.build({"grid_tick_source": [*lines, "witness = " + expr]})
                self.assertEqual(plan["instructions"][-1], ["witness", [op, *args]])
                with self.assertRaises(ValueError):
                    grid_tick_plan.build({"grid_tick_source": [*lines, "witness = " + bad]})
        self.assertEqual(set(cases) | {"assign"}, ids("tick"))

    @unittest.skipUnless(QWEN, "requires compact Qwen gate dependencies")
    def test_actual_gate_unit_on_edge_and_carried_words(self):
        from residual_assembly.backends.qwen35.arcade import ArcadeGame, Logic
        source = compiler.compile_program(ROOT / "examples/snake/snake.ra")
        instructions = compiler.build_plan(source)["instructions"]
        gates = Logic()
        pickup = ArcadeGame(gates, "15 17\nf9 g9 h9\nR\ni9", instructions)
        state = pickup.turn("L")["state"]
        self.assertEqual((state["heading"], state["event"], state["body"]), ("R", "GROW", ["f9","g9","h9","i9"]))
        # Crossing an edge must leave the board empty of shifted head bits, not wrap around.
        edge = ArcadeGame(gates, "15 17\nm1 n1 o1\nR\na3", instructions)
        self.assertEqual(edge.turn("R")["state"]["event"], "DEAD")
        with self.assertRaises(ValueError):
            edge.turn("L")


class LiveLookupTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RA_LOOKUP_CHECKPOINT"), "set RA_LOOKUP_CHECKPOINT to Qwen3.5-4B-Base")
    def test_live_compiled_standalone_space_lookup(self):
        from residual_assembly.backends.qwen35.residual_lookup import execute

        example = ROOT / "examples/lookup/standalone-space.ra"
        prompt = example.with_suffix(".txt").read_bytes().decode("utf-8")
        result = execute(compiler.compile_program(example), os.environ["RA_LOOKUP_CHECKPOINT"], prompt)
        self.assertEqual(result["canonical_scores"]["word_boundary"], "literal_space_reset")
        self.assertEqual(result["source_char_ranges"], [[15, 18], [18, 20]])
        self.assertEqual(result["consumed_positions"], result["positions"])
        copied = [step for step in result["decisions"] if step["addressed_position"] is not None]
        self.assertEqual([step["source_token_id"] for step in copied], [2906, 656])
        self.assertEqual([step["emitted_token_id"] for step in copied], [2906, 656])
        self.assertEqual((result["first_line"], result["stop"]), ("icaob", "EOS"))


class GenerationTests(unittest.TestCase):
    @unittest.skipUnless(QWEN, "requires Qwen tensor dependencies")
    def test_reversal_conflict_needs_unique_peak_and_strict_gap(self):
        import torch
        from residual_assembly.backends.qwen35.reversal import choose
        words = ["fig", "ox"]
        scores = torch.tensor([0., 5., 3.])
        spell = lambda ids: words[ids[0] - 1]
        for probs, boost, expected in (([.2, .8], 3, True), ([.2, .8], 2, False),
                                       ([.5, .5], 10, False), ([.8, .2], 10, False)):
            decision = choose(words, torch.tensor(probs), scores, [1, 2], spell, {"fig": boost, "ox": 0})
            self.assertEqual(decision["suppress"], expected)
            if probs[0] < probs[1]:
                self.assertEqual((decision["proposal"], decision["winner"], decision["gap"]), ("ox", "fig", 2.))

    def test_native_capture_dependencies_and_rejected_cross_type_use(self):
        prog = """target qwen.compose
generate producer from input.tokens for 3:
    capture attention block[27].head[1] at decision 1 as address
    capture final_norm at decision 2 as donor
    emit tokens as first
generate consumer from prompt_argmax(address) + first + first for 2:
    replace final_norm at decision 0 from donor
    emit tokens as second
"""
        plan = compiler.build_plan(compile_text(prog))
        schedule = plan["schedule"]
        self.assertEqual(schedule["waves"], [[0], [1]])
        reader = schedule["nodes"][1]
        self.assertEqual(reader["requires"], [0])
        self.assertEqual([(r["op"], r["artifact"]) for r in reader["reads"]],
                         [("prompt_argmax", "address"), ("tokens", "first"), ("tokens", "first"), ("replace", "donor")])
        for bad in (prog.replace("argmax(address)", "argmax(donor)"), prog.replace("from donor", "from first"),
                    prog.replace("decision 2", "decision 3"), prog.replace("block[27]", "block[26]")):
            with self.assertRaises(ValueError):
                compile_text(bad)

    def test_residual_sequence_fixed_and_generation_controls(self):
        path = ROOT / "examples/lookup/residual-predecessor-v3.ra"
        src = path.read_text()
        self.assertEqual(compile_text(src), dict(residual_lookup="ordered_identity", gain=.5, block=0, limit=16))
        for i in range(1, len(src.splitlines())):
            with self.subTest(line=i), self.assertRaises(ValueError):
                compile_text("\n".join(src.splitlines()[:i] + src.splitlines()[i + 1:]))
        for old, new in [("gain 0.5", "gain 0.6"), ("block 0", "block 1"), ("limit 16", "limit 17")]:
            with self.assertRaises(ValueError):
                compile_text(src.replace(old, new))
        token = (ROOT / "examples/read-backwards.ra").read_text()
        config = compile_text(token)
        self.assertEqual((config["address"], config["read_site"]), ("reverse", [27, 1]))
        with self.assertRaises(ValueError):
            compile_text(token.replace(".next()", ".previous()"))

    def test_literal_piece_orders(self):
        from residual_assembly.backends.qwen35.literal_runtime import bind
        from test_literal_generation import CharacterTokenizer
        for order, data, want in [("mixed_reversal", "ox 33 ox a", [9, 6, 7, 0, 1]),
                                  ("pair_swap", "ax b cd e", [3, 0, 1, 8, 5, 6]),
                                  ("deinterleave", "a bb c", [0, 5, 2, 3])]:
            with self.subTest(order=order):
                cfg = compiler.compile_program(ROOT / "examples/literal" / (order.replace("_", "-") + ".ra"))
                bound = bind(CharacterTokenizer(), cfg["literal_order"], data)
                self.assertEqual([p - bound["data_start"] for p in bound["source_schedule"]], want)
                with self.assertRaises(ValueError):
                    bind(CharacterTokenizer(), order, data + "\n")


class FlowTests(unittest.TestCase):
    def test_search_retry_branch_and_return_with_an_empty_pool(self):
        from residual_assembly.backends.qwen35.search import _execute
        program = """target qwen.search
read note = "Which value?" from unread for 3 tokens
check verdict = input.question against note
retry note if verdict is insufficient up to 2
if verdict is insufficient goto unknown
collect cited = note.span
return cited
unknown:
return verdict
"""
        steps = compile_text(program)["search_steps"]
        result = _execute(steps, {"question": "Which report?", "notes": {}}, None)
        self.assertEqual((result["value"], result["address"]), ("insufficient", None))
        self.assertEqual([step["op"] for step in result["trace"]], ["read", "check", "retry", "if", "label", "return"])
        self.assertTrue(result["trace"][3]["taken"])
        self.assertFalse(result["trace"][2]["retried"])
        for bad in (program.replace("up to 2", "up to 0"), program.replace("return verdict", "return cited"),
                    program.replace("note.span", "verdict.span")):
            with self.assertRaises(ValueError):
                compile_text(bad)

    def test_handoff_original_text_and_stale_citation(self):
        from residual_assembly.runtime.evidence import execute
        base = ROOT / "examples/evidence/selected-sentences"
        config = compiler.compile_program(base.with_suffix(".ra"))
        packet = json.loads(base.with_suffix(".json").read_text())
        handoff = execute(config, packet)
        self.assertEqual(handoff["witnesses"][0]["text"], "Consent is “pending”.")
        bad = deepcopy(packet)
        bad["selections"][0]["document_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "document"):
            execute(config, bad)
        cfg = compiler.compile_program(ROOT / "examples/evidence/semantic-writer.ra")
        self.assertEqual(cfg["evidence_program"], ["evidence.subject", "evidence.status", "evidence.handoff",
                                                  "evidence.field", "evidence.receive"])
        with self.assertRaises(ValueError):
            compiler.build_plan({"evidence_program": ["evidence.receive"]})


class BoundaryTests(unittest.TestCase):
    @unittest.skipUnless(QWEN, "requires stock search reader")
    def test_original_ground_continuation_consumes_the_projected_tuple(self):
        from test_search_runtime import NativeTests
        from residual_assembly.backends.qwen35 import search_native
        from residual_assembly.runtime.handoffs import Projection, handoffs

        engine = NativeTests().engine([{77: 5}, {0: 2}])
        reader = search_native.NativeSearch(engine)
        # The original compose interface supplies the same generation kernel without GenerationStages.
        original = SimpleNamespace(_generate=search_native.composition._generate)
        seen = []
        def opening(edge):
            if edge.frame.op == "ground_tokens":
                seen.append((edge.phase, edge.projectable))
                if edge.phase == "before":
                    self.assertEqual(edge.value, (77,))
                    return Projection((78,))
                self.assertEqual(edge.details["effective_tokens"], (78,))
        with patch.object(search_native, "composition", original), handoffs(opening, name="original_compose"):
            result = reader.ground("query")
        self.assertEqual(seen, [("before", True), ("after", False)])
        self.assertEqual(result["generations"][0]["tokens"], [77])
        self.assertEqual(result["token_ids"], [78, 0])
        self.assertEqual(engine.body.calls[1][1], [engine.encode("query") + [78]])

    @unittest.skipUnless(QWEN, "requires structured memory backend")
    def test_delivery_and_decode_use_projected_payload_but_preserve_bank_and_buses(self):
        import torch
        from residual_assembly.backends.qwen35 import memory_runtime
        from residual_assembly.runtime.handoffs import Projection, handoffs

        # Supply a deterministic two-slot router and codec. Keep the real tensor
        # transition, delivery loop, Entry binding, decode and persisted bank.
        class Bank(memory_runtime.LatentMemory):
            registers = ("D", "I")

            def _bind(self, model, tokenizer, depth):
                self.depth, self.width, self.capacity = depth, 2, 2
                self.empty = torch.tensor([-1., -1., 0.])

            def encode(self, symbol):
                return torch.tensor([float(symbol), 0.])

            def decode(self, vector):
                return str(vector.tolist())

            def routes(self, opcode, key):
                return (torch.tensor([float(k == key) for k in self.registers]),
                        torch.tensor([float(c == opcode) for c in "ABC"]), torch.zeros(5))

        engine = SimpleNamespace(model=torch.nn.Module(), body=torch.nn.Module(), tok=None)
        engine.body.layers = torch.nn.ModuleList()
        program = compile_text("target qwen.memory\nfor k in requests:\n    emit read(k)\n")
        packet = dict(put=[["I", "7"]], requests=["I"])
        def change(edge):
            self.assertEqual(edge.frame.request, packet)
            if (edge.frame.op, edge.phase) == ("encode", "after"):
                self.assertEqual(edge.value.tolist(), [7., 0.])
                return Projection(torch.tensor([3., .5]))
            if (edge.frame.op, edge.phase) == ("apply", "before") and edge.frame.parent.op == "put":
                slots, opcode, payload = edge.value
                self.assertEqual(payload.tolist(), [3., .5])
                return Projection((slots, opcode, payload + 1))
            if (edge.frame.op, edge.phase) == ("put", "after"):
                self.assertEqual(edge.value.value.tolist(), [4., 1.5])
            if (edge.frame.op, edge.phase) == ("decode", "after"):
                self.assertEqual(edge.value, "[4.0, 1.5]")
                return Projection("display")

        with TemporaryDirectory() as folder, patch.object(memory_runtime, "LatentMemory", Bank), \
             patch("residual_assembly.backends.qwen35.engine.Engine", return_value=engine):
            path, output = Path(folder) / "input.json", Path(folder) / "bank.pt"
            path.write_text(json.dumps(packet))
            with handoffs(change, name="delivery") as receipts:
                rows = memory_runtime.live(program, None, path, save_path=output)
            self.assertEqual([r["op"] for r in receipts], ["encode", "apply", "decode"])
            self.assertEqual(rows, [dict(key="I", value="display", present=True)])
            self.assertEqual(torch.load(output, weights_only=True).tolist(), [[-1., -1., 0.], [4., 1.5, 1.]])
            def redirect(edge):
                if (edge.frame.op, edge.phase) == ("apply", "before"):
                    slots, opcode, payload = edge.value
                    return Projection((slots.flip(0), opcode, payload))
            with handoffs(redirect, name="bad_bus"), self.assertRaisesRegex(ValueError, "Invalid projection"):
                memory_runtime.live(program, None, path)

    @unittest.skipUnless(QWEN, "requires structured counter backend")
    def test_direct_halt_tick_and_terminal_observation(self):
        from test_structured_handoffs import DecimalCell
        from residual_assembly.backends.qwen35.counter_machine import execute, tick
        from residual_assembly.runtime.handoffs import Projection, handoffs

        program = [["halt"]]
        phases = []
        def visit(edge):
            if edge.frame.op == "halt":
                phases.append((edge.phase, edge.projectable))
                if edge.projectable and edge.phase == "before":
                    self.assertEqual(edge.value, ["0", "1"])
                    return Projection(["2", "1"])
                if edge.projectable:
                    self.assertEqual(edge.value, (["02", "01"], ["1"]))
                    return Projection((["03", "01"], ["1"]))

        with handoffs(visit, name="halt_tick"):
            digits, pointer = tick(DecimalCell(), program, [["0"], ["1"]], ["1"])
            row, = execute(DecimalCell(), program, "0", "1")
        self.assertEqual((digits, pointer), ([["3", "0"], ["1", "0"]], ["1"]))
        self.assertEqual((row["halted"], row["counters"]), (True, ["0", "1"]))
        self.assertEqual(phases, [("before", True), ("after", True), ("before", False), ("after", False)])

    @unittest.skipUnless(QWEN, "requires Qwen composition backend")
    def test_native_steps_observe_source_order_and_published_artifacts(self):
        from test_composition_batch import native_engine
        from residual_assembly.runtime.handoffs import handoffs
        from residual_assembly.runtime.native_program import execute

        folder = ROOT / "examples/native"
        config = compiler.compile_program(folder / "forward-resume.ra")
        with patch.object(sys, "path", [str(folder), *sys.path]):
            from forward_resume import deployment
        engine = native_engine()
        bindings = deployment()
        inputs, request = bindings.prepare(engine, (folder / "forward-resume.json").read_bytes())
        visits, snapshots = [], []

        def observe(edge):
            frame = edge.frame
            self.assertIs(frame.request, request)
            self.assertIs(frame.engine, engine)
            self.assertFalse(edge.projectable)
            self.assertEqual(dict(frame.instruction), config["native_program"][frame.pc])
            visits.append((frame.pc, frame.op, edge.phase))
            if edge.phase == "before":
                self.assertIsNone(edge.value)
            elif edge.phase == "after":
                snapshots.append((edge.value, dict(frame.artifacts)))

        with handoffs(observe, name="observe_native") as receipts:
            result = execute(config, engine.model, inputs, request=request, engine=engine,
                             projections=bindings.projections, site_scopes=bindings.site_scopes,
                             forward_kwargs=bindings.forward_kwargs)
        self.assertEqual(receipts, [])
        self.assertEqual(visits, [(pc, call.get("op", "generate"), phase)
                                  for pc, call in enumerate(config["native_program"])
                                  for phase in ("before", "after")])
        self.assertEqual([row for row, _ in snapshots], result.steps)
        for call, (_, artifacts) in zip(config["native_program"], snapshots):
            if "exports" in call:
                names = call["exports"].values()
            elif "bindings" in call:
                names = [b["name"] for b in call["bindings"] if b["op"] != "replace"]
            else:
                names = [call["name"]]
            for name in names:
                self.assertIs(artifacts[name], result.artifacts[name], name)

    def test_ground_and_read_subcalls_retain_original_data(self):
        from residual_assembly.backends.qwen35 import search
        from residual_assembly.runtime.handoffs import Projection, handoffs

        source = 'target qwen.search\nground seed = "Which noun?"\nread hit = "Find it" using seed\nreturn hit'
        packet = {"question": "Count red lamps", "notes": {"C": "red lanterns"}}
        reader = Mock()
        reader.ground.return_value = {"first_raw": "red", "raw_text": "red\n"}
        reader.read.return_value = {"first_raw": " C", "raw_text": " C: red\n"}
        visits = []

        def choose(edge):
            visits.append(edge)
            self.assertIs(edge.frame.request, packet)
            if edge.frame.op == "ground" and edge.phase == "before":
                return Projection("What color?")
            if edge.frame.op == "ground" and edge.phase == "after":
                return Projection("lamps")
            if edge.frame.op in ("ground_field", "read_field") and edge.phase == "before":
                self.assertEqual(edge.frame.parent.pc, edge.frame.pc)
                return Projection("Bound prompt: " + edge.value)

        with handoffs(choose, name="bound_prompt") as receipts:
            result = search.execute(compile_text(source), packet, reader)
        self.assertEqual(result["value"], "red")
        self.assertEqual(result["artifacts"]["seed"]["value_span"], [10, 15])
        ground_prompt, = reader.ground.call_args.args
        self.assertTrue(ground_prompt.startswith("Bound prompt: "))
        self.assertIn("What color?", ground_prompt)
        prompt, notes, mode, eligible, scorer = reader.read.call_args.args
        self.assertTrue(prompt.startswith("Bound prompt: "))
        self.assertIn("seed: lamps", prompt)
        self.assertIs(notes, packet["notes"])
        self.assertEqual((mode, eligible, scorer), ("direct", ["C"], None))
        self.assertEqual([r["op"] for r in receipts], ["ground", "ground_field", "ground", "read_field"])
        raw = {e.frame.op: e for e in visits if e.phase == "after" and e.frame.parent}
        self.assertIs(raw["ground_field"].value, reader.ground.return_value)
        self.assertIs(raw["read_field"].value, reader.read.return_value)
        self.assertFalse(any(e.projectable for e in raw.values()))

    def test_projected_verdict_drives_branch(self):
        from residual_assembly.backends.qwen35 import search
        from residual_assembly.runtime.handoffs import Projection, handoffs

        source = """target qwen.search
read answer = "Which color?"
check verdict = input.question against answer
if verdict is contradicted goto alternate
return verdict
alternate:
ground replacement = "New value?"
return replacement
"""
        config = compile_text(source)
        packet = {"question": "Which color?", "notes": {}}
        reader = Mock()
        reader.ground.return_value = {"first_raw": "amber", "raw_text": "amber\n"}
        # No eligible note. The check reaches insufficient without a scorer.
        self.assertEqual(search.execute(config, packet, reader)["value"], "insufficient")
        reader.ground.assert_not_called()
        for value, error in (("contradicted", False), ("Yes", True)):
            def project(edge):
                if (edge.frame.op, edge.phase) == ("check", "after"):
                    self.assertEqual(edge.value, "insufficient")
                    return Projection(value)
            with handoffs(project, name="rebind") as receipts:
                if error:
                    with self.assertRaisesRegex(ValueError, "Invalid projection"):
                        search.execute(config, packet, reader)
                    self.assertFalse(receipts)
                else:
                    result = search.execute(config, packet, reader)
                    self.assertEqual(result["value"], "amber")
                    self.assertEqual(result["trace"][2]["observed"], value)
                    self.assertTrue(result["trace"][2]["taken"])
                    reader.ground.assert_called_once()

    def test_retry_projection_still_obeys_limit(self):
        from test_search_evidence_ops import setup_engine
        from residual_assembly.backends.qwen35 import search
        from residual_assembly.runtime.handoffs import Projection, handoffs

        config = compile_text('target qwen.search\nread hit = "Read"\ncheck v = input.question against hit\n'
                              'retry hit if v is contradicted up to 1\nreturn hit')
        packet = {"question": "What color?", "notes": {"A": "red", "B": "blue", "C": "green"}}
        # Supply two Yes-leading categorical reads. Collection, claim scoring, guards
        # and retry admission run through the search interpreter on the actual notes.
        reader = setup_engine(scores=[[4, 1, 0], [3, -1, 2]])
        reader.read = Mock(side_effect=[{"first_raw": k, "raw_text": k + ": " + word + "\n"}
                                        for k, word in packet["notes"].items()])

        def retry(edge):
            if (edge.frame.op, edge.phase) == ("retry", "before"):
                self.assertIs(edge.value, False)
                return Projection(True)

        with handoffs(retry, name="retry") as receipts:
            result = search.execute(config, packet, reader)
        self.assertEqual([c.args[3] for c in reader.read.call_args_list], [["A", "B", "C"], ["B", "C"]])
        self.assertEqual((result["value"], result["address"]), ("blue", "B"))
        retries = [s for s in result["trace"] if s["op"] == "retry"]
        self.assertEqual([s["retried"] for s in retries], [True, False])
        self.assertEqual(retries[-1]["reason"], "limit_reached")
        self.assertEqual(len({r["id"] for r in receipts}), 2)

    def test_policy_projects_arguments_guard_and_taken_value(self):
        from residual_assembly.runtime.handoffs import Projection, handoffs

        cfg = compile_text('target qwen.policy\npolicy longmem\ninput a: text\ninput b: text\n'
                           'let empty = stripped_empty(a)\nreturn a unless empty\nreturn b')
        packet = {"a": "kept", "b": "fallback"}
        def change(edge):
            if edge.frame.op == "stripped_empty" and edge.phase == "before":
                return Projection([" "])
            if edge.frame.op == "return" and edge.phase == "before" and edge.projectable:
                self.assertIs(edge.value, True)
                return Projection(False)
            if edge.frame.op == "return" and edge.phase == "after":
                self.assertEqual((edge.value, edge.details), ("kept", {"taken": True}))
                return Projection("edited")
        with handoffs(change, name="edit") as receipts:
            result = policy.execute(cfg, packet)
        self.assertEqual(result["value"], "edited")
        self.assertIs(result["trace"][0]["value"], True)
        self.assertEqual([(r["pc"], r["phase"]) for r in receipts], [(0, "before"), (1, "before"), (1, "after")])

    def test_four_standalone_evidence_frames_borrow_the_checked_value(self):
        from test_evidence_handoff import packet as selected
        from test_evidence_status import native, packet as status
        from residual_assembly.runtime import evidence
        from residual_assembly.runtime.handoffs import Projection, handoffs

        status_inputs = status([("Unit has a review.", native(-3, 2))])
        cases = {
            "evidence.subject": dict(question="Ask Blue Oak", document="Blue Oak.",
                                     question_spans=[[4, 8], [9, 12]], document_span=[0, 8]),
            "evidence.status": dict(zip(EVIDENCE_OPERATORS["evidence.status"].inputs, status_inputs, strict=True)),
            "evidence.handoff": selected(),
            "evidence.field": dict(role="weekday", quotes=[], field=None),
        }
        for name, packet in cases.items():
            cfg = compile_text("target qwen.evidence\n" + EVIDENCE_OPERATORS[name].statement)
            with self.subTest(name=name):
                events = []
                with handoffs(events.append, name="observe") as receipts:
                    value = evidence.execute(cfg, packet)
                before, after = events
                self.assertEqual((before.phase, after.phase, after.frame.op), ("before", "after", name))
                self.assertIs(before.frame, after.frame)
                self.assertIs(before.value, packet)
                self.assertIs(after.value, value)
                self.assertEqual((before.projectable, after.projectable, receipts), (False, False, []))
                with handoffs(lambda e: Projection(None) if e.phase == "after" else None, name="reject"):
                    with self.assertRaisesRegex(ValueError, "Invalid projection"):
                        evidence.execute(cfg, packet)


class PolicyTests(unittest.TestCase):
    def test_every_real_port_compiles_and_refuses_wrong_arity(self):
        for op in OPERATIONS.values():
            if op.status != "port":
                continue
            _, scope, name = op.id.split(".")
            fields = [arg.split(":") for arg in op.inputs]
            header = ["target qwen.policy", f"policy {scope}",
                      *[f"input {key}: {kind}" for key, kind in fields], "input guard: bool"]
            args = [key for key, _ in fields]
            with self.subTest(op=op.id):
                def program(args):
                    return "\n".join([*header, "let port_result = " + name + "(" + ",".join(args) + ")", "return port_result"])
                plan = compiler.build_plan(compile_text(program(args)))
                self.assertEqual(plan["ports"], {name: {"inputs": [k for _, k in fields], "output": op.output}})
                self.assertEqual(plan["result"], op.output)
                with self.assertRaisesRegex(ValueError, "Wrong signature"):
                    compile_text(program([*args, "guard"]))

    def test_boolean_numeric_ties_and_returns_use_actual_ports(self):
        cases = [
            ("ruler", "literal_refusal", ["  Not provided in the documents. "], True),
            ("ruler", "literal_refusal", ["Not provided in the documents. More follows."], False),
            ("longmem", "unique_yes", [{"Yes": -2, "No": -3, "Unknown": -4}], True),
            ("longmem", "unique_yes", [{"Yes": -2, "No": -3, "Unknown": -2}], False),
            ("longbench", "unique_letter", [[-3, -1, -2, -4]], "B"),
            ("longbench", "unique_letter", [[-1, -1, -2, -4]], ""),
            ("mmlu", "cash_total", [[{"contribution": "1/3"}, {"contribution": "1/6"}]], "1/2"),
            ("mmlu", "unique_option", [[False, True, True]], -1),
            ("gpqa", "common_second", [[["A","D"], ["C","D"], ["B","D"]]], "D"),
            ("gpqa", "common_second", [[["A","D"], ["C","A"], ["B","D"]]], ""),
            ("livecode", "first_passing_edit", [["zero","one","two"], [0,2], [1,2,0], "base"], "two"),
            ("livecode", "first_passing_edit", [["zero","one","two"], [0,2], [1,0,2], "base"], "base"),
        ]
        for scope, name, values, expected in cases:
            with self.subTest(scope=scope, name=name, values=values):
                op = OPERATIONS[f"policy.{scope}.{name}"]
                fields = dict(arg.split(":") for arg in op.inputs)
                config = {"policy": scope, "inputs": fields, "steps": [
                    {"let": "out", "call": name, "args": list(fields)}, {"return": "out"}]}
                packet = dict(zip(fields, values))
                self.assertEqual(policy.execute(config, packet)["value"], expected)
                with self.assertRaises(ValueError):
                    policy.execute(config, {**packet, "extra": None})

    def test_authenticated_policy_replays_and_parent_integrity(self):
        for suite, key in [("gpqa-diamond", "model_manifest"), ("mmlu-pro", "width"), ("livecodebench-v6", "proof")]:
            path = BENCH / suite
            plan = compiler.compile_program(path / "policy.ra")
            packet = json.loads((path / "fixtures/cli-example.json").read_text())
            with self.subTest(suite=suite):
                expected = json.loads((path / "fixtures/cli-expected.json").read_text())["value"]
                result = policy.execute(plan, packet)
                self.assertEqual(result["value"], expected)
                self.assertTrue(result["trace"][-1]["taken"])
                # Keep the VM's top-level JSON type and break a binding inside it.
                del packet["row"][key]
                with self.assertRaises(ValueError):
                    policy.execute(plan, packet)

    def test_ruler_stage_receipts_and_copy_splice(self):
        path = BENCH / "ruler"
        plan = compiler.compile_program(path / "ruler.ra")
        packet = json.loads((path / "tests/qa-refusal.json").read_text())
        result = policy.execute(plan, packet)
        self.assertEqual(result["value"], "  Iris\n")
        self.assertEqual([s["value"] for s in result["trace"] if s.get("let") in ("refusal", "fallback")],
                         [True, True])
        packet["row"]["input"] += "!"
        with self.assertRaisesRegex(ValueError, "Foreign"):
            policy.execute(plan, packet)
        ports = policy.ports_for("ruler")
        row = json.loads((path / "tests/fwe-live-copy.json").read_text())["row"]
        native = ports["sample_completion"].run(ports["native_request"].run(row))
        ticket = ports["singleton_ticket"].run(row, native)
        self.assertEqual(ticket["card"]["word"], "mint")
        self.assertEqual(ports["splice_word"].run(row, native, ticket, " mint\n"), native.replace("mimt", "mint"))
        with self.assertRaisesRegex(ValueError, "provenance"):
            ports["splice_word"].run(row, native, ticket, " mist\n")

    def test_longmem_current_and_historical_paths_with_supplied_reads(self):
        from residual_assembly.policies._longmem.operations import supplied_reads
        path = BENCH / "longmemeval"
        plan = compiler.compile_program(path / "longmem.ra")
        packet = json.loads((path / "tests/current.json").read_text())
        provider = Mock()
        provider.user_read.return_value = dict(status="returned", value="8 pounds.", address="A", lead=None)
        for yes, expected in [(3., "8 pounds"), (2., "")]:
            provider.claim_scores.return_value = {"Yes": yes, "No": 1., "Unknown": 2.}
            with supplied_reads(provider):
                result = policy.execute(plan, packet)
            self.assertEqual(result["value"], expected)
            self.assertEqual(provider.user_read.call_args.args[0]["notes"], {"A": "My travel bag weighs 8 pounds."})
        packet = json.loads((path / "tests/historical.json").read_text())
        search_input = json.loads((path / "tests/historical-scalar-packet.json").read_text())
        note = search_input["notes"]["A"]
        start = note.index("8 pounds")
        field = dict(value="8 pounds", address="A", source_text=note, value_span=[start, start + 8])
        provider.search.return_value = dict(status="returned", address="A", selected="A", value="8 pounds",
                                            lead=1., fact=field)
        with supplied_reads(provider):
            self.assertEqual(policy.execute(plan, packet)["value"], "8 pounds")
            provider.search.assert_called_once_with("historical-scalar.ra", search_input)
            provider.search.return_value["selected"] = "B"
            with self.assertRaisesRegex(ValueError, "selected address"):
                policy.execute(plan, packet)

    def test_longbench_real_writer_handoff_with_controlled_tokenizer_and_logits(self):
        from residual_assembly.policies._longbench import support, windows, writer

        class Encoding(dict):
            __getattr__ = dict.__getitem__

        class Codec:
            is_fast = True

            def encode(self, text, **kwargs):
                return [ord(ch) - 33 if ch in "ABCD" else ord(ch) + 256 for ch in text]

            def decode(self, tokens, **kwargs):
                return "".join(chr(i + 33 if 32 <= i <= 35 else i - 256) for i in tokens)

            def __call__(self, text, **kwargs):
                ids = self.encode(text)
                return Encoding(input_ids=ids, offset_mapping=[(i, i + 1) for i in range(len(ids))])

        path = BENCH / "longbench-v2"
        plan = compiler.compile_program(path / "qwen-choice.ra")
        provider = Mock()
        provider.native.return_value = " carry\n"
        packet = json.loads((path / "tests/passage.json").read_text())
        with ExitStack() as stack:
            for module in (support, windows, writer):
                stack.enter_context(patch.object(module, "tokenizer", return_value=Codec()))
            stack.enter_context(support.using_observations(provider))
            for logits, want in [([-3, 2, 1, -4], r"Answer: \boxed{B}"), ([0, 2, 2, -4], " carry\n")]:
                provider.scores.return_value = logits
                result = policy.execute(plan, packet, full_trace=True)
                self.assertEqual(result["value"], want)
                intermediate = {s["let"]: s["value"] for s in result["trace"] if "let" in s}
                views = intermediate["views"]["views"]
                self.assertEqual(views["scoped"]["positions"], views["unscoped"]["positions"])
                prompt, = provider.scores.call_args.args
                for source in views["unscoped"]["sources"]:
                    self.assertIn(source["text"], prompt)
            provider.scores.return_value = [3., 2., float("inf"), 0.]
            with self.assertRaisesRegex(ValueError, "finite|logits"):
                policy.execute(plan, packet)


class PythonOperatorTests(unittest.TestCase):
    @unittest.skipUnless(QWEN, "requires Qwen tensor dependencies")
    def test_occurrence_roles_with_controlled_values_and_tied_head(self):
        import torch
        from residual_assembly.backends.qwen35 import occurrence

        from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

        # Identity embeddings make the pre-norm copy proposal observable. The
        # ordinary first decision, routed V and amplified H1 have different winners.
        size = 128
        site = SimpleNamespace(num_key_value_groups=2)
        vocabulary = {chr(i): i for i in range(size)}
        vocabulary["Ġ"] = vocabulary.pop(" ")
        vocabulary["Ċ"] = vocabulary.pop("\n")
        tok = SimpleNamespace(get_vocab=lambda: vocabulary, eos_token_id=0,
                              decode=lambda ids, **kwargs: bytes(ids).decode())

        def attention(module, q, k, values):
            b, _, n, _ = values.shape
            mix = torch.zeros(b, n, 2, size)
            mix[:, :, 0, ord("n")] = 1.5
            mix[:, :, 1, ord("x")] = 1.
            return mix, torch.full((b, 2, n, n), 1 / n)

        class Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding.from_pretrained(torch.eye(size))
                self.norm = torch.nn.Identity()
                self.layers = [None] * 27 + [SimpleNamespace(self_attn=site)]

            def forward(self, input_ids, **kwargs):
                values = self.embed_tokens(input_ids)[:, None] * 4
                values[..., ord("o")] *= 2
                mixed, _ = qm.eager_attention_forward(site, None, None, values)
                return SimpleNamespace(last_hidden_state=self.norm(mixed.sum(2)), past_key_values=None)

        body = Body()
        head = torch.nn.Linear(size, size, bias=False)
        head.weight = body.embed_tokens.weight
        machine = occurrence.Machine(SimpleNamespace(body=body, head=head, tok=tok, encode=lambda s: list(s.encode())))
        source = list(b"ox 2 aim ax 7 aim")
        roles = [*occurrence.ROLES, "copy_return", "copy_return"]
        with patch.object(qm, "eager_attention_forward", attention):
            rows = machine.run([source] * 7, ["aim"] * 6 + ["absent"], [1] * 5 + [2, 1], roles, cap=3)
        self.assertEqual([row["text"] for row in rows], ["nnn", "xnn", "onn", "oxn", "ox\n", "ax\n", "nnn"])
        self.assertEqual([row["boundary_write"] for row in rows], [False] * 4 + [True, True, False])
        self.assertEqual(rows[5]["copy_piece_matches"], [True, True])
        self.assertFalse(rows[6]["valid"])
        with self.assertRaisesRegex(ValueError, "Unknown occurrence"):
            machine.run([source], ["aim"], [1], ["unbound"], cap=3)

    @unittest.skipUnless(TORCH, "requires torch")
    def test_scalar_measures_and_zero_restore(self):
        import torch
        from residual_assembly.backends.qwen35.operators.operator_hooks import restore, rms
        x = torch.tensor([-3., 4.])
        self.assertAlmostEqual(rms(x).item(), (12.5 ** .5), places=5)
        self.assertTrue(torch.allclose(restore(x, torch.tensor([0., 10.]), rms), 2 * x))
        zero = torch.zeros_like(x)
        self.assertIs(restore(zero, zero, rms), zero)
        with self.assertRaises(ValueError):
            restore(zero, x, rms)

    @unittest.skipUnless(QWEN, "requires Qwen tensor dependencies")
    def test_linear_and_quadratic_word_fits_and_writer_gate_scope(self):
        import torch
        from safetensors.torch import save_file
        from residual_assembly.operators.boundaries import CachedWordBoundary, QuadraticSpace, WordBoundary
        from residual_assembly.operators.writes import GatedWriter

        rows = torch.zeros(1, 3, 2560)
        rows[0, :, 0] = torch.tensor([1., -1., 0.])
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "fit.safetensors")
            fit = torch.zeros(3, 2560)
            fit[1, 0], fit[2, 0] = 1., -1.
            save_file({"weight": fit, "bias": torch.zeros(3)}, path)
            lexical = WordBoundary(path)
            with patch.object(lexical.digits, "forward", return_value=torch.tensor([[False, False, True]])):
                self.assertEqual(lexical(rows).tolist(), [[1, 2, 0]])
            quad = QuadraticSpace()
            with torch.no_grad():
                for param in quad.parameters():
                    param.zero_()
                quad.left.weight[:, 0] = 1
                quad.right.weight[:, 0] = 1
            save_file(quad.state_dict(), path)
            cached = CachedWordBoundary(path, quadratic=True)
            with patch.object(cached.digits, "forward", return_value=torch.zeros((1, 3), dtype=torch.bool)):
                self.assertEqual(cached(rows).tolist(), [[1, 1, 2]])

        controls = torch.zeros(2, 2, 16)
        controls[0, 1, 5], controls[1, 1, 3] = -2., 3.
        layers = [SimpleNamespace(self_attn=SimpleNamespace(q_proj=torch.nn.Identity())) for _ in range(32)]
        engine = SimpleNamespace(body=SimpleNamespace(layers=layers))
        writer = GatedWriter(controls)
        packed = torch.zeros(2, 3, 64)
        with ExitStack() as hooks:
            writer.gates(engine, hooks, [1])
            for layer, head, gain in ((27, 5, -2.), (31, 3, 3.)):
                expected = torch.zeros(2, 3, 16, 2, 2)
                expected[1, -1, head, 1] = gain
                actual = layers[layer].self_attn.q_proj(packed)
                self.assertTrue(torch.equal(actual, expected.flatten(2)))
        self.assertTrue(torch.equal(layers[27].self_attn.q_proj(packed), torch.zeros_like(packed)))

    @unittest.skipUnless(QWEN, "requires Qwen tensor dependencies")
    def test_fitted_features_and_line_feed_boundaries(self):
        import torch
        from residual_assembly.backends.qwen35.operators.addressing import SourceSelector
        from residual_assembly.backends.qwen35.operators.lookup import token_features, word_tags
        rows = torch.tensor([[0., 0.], [1., torch.e]])
        self.assertTrue(torch.allclose(token_features(rows), torch.tensor([[0., 0.], [-1., 1.]])))
        hidden = torch.tensor([[[1., 0.], [0., 1.], [-1., 0.], [0., 1.]]])
        bank = {"space.weight": torch.zeros(1, 2), "space.bias": torch.tensor([-10.]),
                "lfWeight": torch.tensor([1., 0.]), "lfBias": 0.}
        self.assertEqual(word_tags(hidden, torch.zeros((1, 4), dtype=torch.bool), bank).tolist(), [[0, 1, 2, 2]])
        fit = SimpleNamespace(x_mean=torch.tensor([1., 3.]), x_sd=torch.tensor([2., 1.]),
                              x_weights=torch.tensor([3., -1.]))
        self.assertEqual(SourceSelector.score(fit, torch.tensor([[5., 7.]]), "x").item(), 2.)
        with self.assertRaises(AttributeError):
            SourceSelector.score(fit, torch.zeros(1, 2), "absent")

    def test_occurrence_mode_inventory(self):
        tree = parse_module("backends/qwen35/occurrence.py")
        value, = (node.value for node in tree.body if isinstance(node, ast.Assign)
                  and ast.unparse(node.targets[0]) == "ROLES")
        self.assertEqual({"occurrence_" + role for role in ast.literal_eval(value)},
                         {name for name in ids("python") if name.startswith("occurrence_")})

    @unittest.skipUnless(QWEN, "requires Qwen tensor dependencies")
    def test_tensor_read_gain_ties_boundaries_and_writer(self):
        import torch
        from residual_assembly.operators.addressing import SourceSelector, joint_read, signed_read
        from residual_assembly.operators.boundaries import boundaries, cached_boundaries
        from residual_assembly.operators.writes import GatedWriter
        from residual_assembly.operators.digits import DigitReadout
        rows = torch.tensor([[1., 4.], [2., 2.], [1., float("inf")]])
        self.assertEqual(SourceSelector.unique_peak(rows).tolist(), [1, -1, -1])
        selector = SourceSelector()
        with self.assertRaises(ValueError):
            selector(torch.zeros(1, 112, 4), torch.ones(1, 4, dtype=torch.bool))
        values = torch.tensor([[[6.], [8.]], [[5.], [9.]]])
        mix = torch.tensor([[2.], [3.]])
        src = torch.tensor([1, -1])
        self.assertEqual(signed_read(mix, values, src, -.5).tolist(), [[-1.], [3.]])
        heads = mix[:, None].expand(-1, 2, -1)
        self.assertEqual(joint_read(heads, values[:, None], src, torch.tensor([0., 1.]), 2).tolist(),
                         [[[2.], [8.]], [[3.], [3.]]])
        flags = torch.tensor([[False, True, False, False]])
        self.assertEqual(boundaries(torch.tensor([[2, 1, 2, 2]]), flags).tolist(), [[1, 0, 2, 2]])
        self.assertEqual(cached_boundaries(torch.zeros_like(flags), flags).tolist(), [[0, 0, 1, 2]])
        weights = torch.zeros(2, 2, 16)
        writer = GatedWriter(weights)
        weights.fill_(6)
        self.assertEqual(writer.controls.abs().max().item(), 0)
        with self.assertRaises(ValueError):
            GatedWriter(weights)
        digit = DigitReadout()
        hidden = torch.stack((digit.weights, -digit.weights))
        self.assertTrue(torch.equal(digit(hidden), digit.logits(hidden) > 0))


if __name__ == "__main__":
    unittest.main()
