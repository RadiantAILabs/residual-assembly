"""Experimental graph contracts and their observation points."""
from ..compiler.graph_plan import SIGNATURES, OUTPUTS
from .schema import Family, StageBinding

CHECK = "test_graphs.GraphTests."
FAMILY = Family(
    "graph", "compiler.graph_plan.build", "backends.qwen35.graph.execute",
    "qwen.compose ra.composition/4. Single-request, typed, source-order graph on Qwen3.5-4B-Base.",
    "Bind results locally. Hook scopes end at the model call. No writes to pretrained weights.",
    "Graph host", "Invalid graph or request raises ValueError. Model errors propagate.",
    "compiled", ("test_graphs.CompilerTests",),
)
QWEN = "Qwen forward with host operand binding"
GATE = "Host routing of gate rows"
CONTROL = "Host acting on Qwen states"
RULES = {
    "bind": ("Read the tied embedding of the supplied integer digit.", "operands", QWEN),
    "soft_bind": ("Mix ten digit embeddings with the normalized digit scores.", "operands", QWEN),
    "add": ("Bind two operands to the addition prompt and return unrestricted logits.", "operands", QWEN),
    "subtract": ("Bind two operands in order to the subtraction prompt and return logits.", "operands", QWEN),
    "greater": ("Bind the two availability vectors at A and B and return unrestricted logits.", "operands", QWEN),
    "split": ("Create left and right gate column ranges with identity row maps.", "gate", GATE),
    "swap": ("Exchange the sources of exactly two distinct destinations.", "gate", GATE),
    "cycle": ("Each listed row reads the next row, wrapping at the end.", "gate", GATE),
    "permute": ("Replace prefix row sources by the supplied bijection, retaining the suffix.", "gate", GATE),
    "combine": ("Pair the two routed halves from one split before SiLU.", "gate", GATE),
    "materialize": ("Copy the selected row halves into a separate matrix.", "gate", GATE),
    "forward": ("Return the final normalized state, applying any gate edit only at the last position.", "gate", QWEN),
    "contrast": ("Return half the difference of two states.", "states", CONTROL),
    "steer": ("Add scale times the difference from the reference to the first state.", "states", CONTROL),
    "align": ("Roll the selected label scores by the given rotation within their row span.", "states", CONTROL),
    "mean": ("Average two states elementwise in FP32.", "states", CONTROL),
    "choose": ("Return the highest scoring token among the supplied output rows.", "states", CONTROL),
    "stop_when": ("Select the JSON object or four-line math boundary.", "return_paths", CONTROL),
    "generate": ("Run bounded greedy generation and report whether the suffix met the boundary.",
                 "return_paths", "Transformers generation with host callbacks"),
    "return_if_satisfied": ("Return only a completed response early, else continue to the fallback.",
                            "return_paths", CONTROL),
}


def contract(name, postcondition, test, owner):
    signatures = SIGNATURES[name]
    surface = " / ".join(f"{name}({sig.replace(' ', ', ')})" for sig in signatures)
    checks = (CHECK + "test_" + test,)
    stage = StageBinding("graph", "Original named input object", owner, "Next node or early return", checks)
    key = "graph." + name
    inputs = signatures[0].replace(" ", ", ") if len(signatures) == 1 else " or ".join(signatures)
    output = "part pair" if name == "split" else OUTPUTS.get(name, "guarded return")
    return FAMILY.op(name, surface, inputs, output,
                     postcondition, owner=owner, stability="experimental", checks=FAMILY.checks + checks,
                     stages=(stage.at(key, name, postcondition)[1],))


GRAPH = tuple(contract(name, *detail) for name, detail in RULES.items())
