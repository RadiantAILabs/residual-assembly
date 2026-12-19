"""Execute a typed qwen.compose graph over a single request."""
from functools import cached_property

import torch
from transformers import StoppingCriteriaList

from ...compiler.graph_plan import build
from ...runtime.handoffs import operation
from .boundaries import AnswerComplete, complete
from .engine import Engine
from .gate_routes import Gate, Part
from .native_handoff import native_sites

TEMPLATES = {
    "add": "0+1=1\n1+2=3\n7+1=",
    "subtract": "0+1=1\n1+2=3\n7-1=",
    "greater": "Which is larger?\nA=1 B=2: B\nA=5 B=2: A\nA=3 B=7: B\nA=8 B=4: A\nA=7 B=1:",
}


def validate_inputs(plan, request):
    if not isinstance(request, dict) or request.keys() != plan["inputs"].keys():
        raise ValueError(f"Expected fields {list(plan['inputs'])}")
    for name, kind in plan["inputs"].items():
        value = request[name]
        if kind == "digit" and not (type(value) is int and 0 <= value <= 9):
            raise ValueError(f"Expected one integer digit for {name}")
        if kind == "text" and (not isinstance(value, str) or not value):
            raise ValueError(f"Expected nonempty text for {name}")


def steer(positive, raw, scale):
    return (positive.float() + scale * (positive.float() - raw.float())).to(positive.dtype)


def align(state, rows, rotation):
    """Rotate only the selected output scores, using the minimum-norm correction."""
    w, h = rows.float(), state.float()
    scores = h @ w.T
    target = scores.roll(rotation, -1)
    result = h + (target - scores) @ torch.linalg.pinv(w).T
    if not torch.allclose(result @ w.T, target, atol=1e-4, rtol=1e-4):
        raise ValueError("Cannot realize this label permutation")
    return result


class Graph:
    def __init__(self, engine):
        self.engine = engine
        self.device = engine.head.weight.device

    @cached_property
    def digits(self):
        ids = [self.engine.encode(str(i)) for i in range(10)]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 10:
            raise ValueError("Expected ten distinct single-token digits")
        if self.engine.body.embed_tokens.weight.data_ptr() != self.engine.head.weight.data_ptr():
            raise ValueError("Expected tied embedding and output weights")
        return [x[0] for x in ids]

    def bind(self, kind, value):
        if kind == "identity":
            return value
        rows = self.engine.head.weight
        if kind == "bind":
            return rows[self.digits[value]]
        scores = value[self.digits].double().softmax(-1)
        return (scores @ rows[self.digits].double()).to(rows.dtype)

    def arithmetic(self, node, args):
        engine = self.engine
        ids = engine.encode(TEMPLATES[node["op"]])
        slots = [i for i, token in enumerate(ids) if token in self.digits][-2:]
        if [ids[i] for i in slots] != [self.digits[7], self.digits[1]]:
            raise ValueError("Missing operand placeholders")
        pair = torch.stack([self.bind(k, v) for k, v in zip(node["bindings"], args)])
        delivered = []

        def install(module, inputs, output):
            edited = output.clone()
            edited[0, slots] = pair
            delivered.append(torch.equal(edited[0, slots], pair))
            return edited

        with native_sites(engine.model, {"embeddings": install}):
            result = engine.model(input_ids=torch.tensor([ids], device=self.device),
                                  use_cache=False, logits_to_keep=1)
        if delivered != [True]:
            raise ValueError("Expected a single verified operand delivery")
        return result.logits[0, -1]

    def gate(self, layer):
        if layer >= len(self.engine.body.layers):
            raise ValueError("No such layer")
        return self.engine.body.layers[layer].mlp.gate_proj

    def forward(self, text, gate=None):
        ids = torch.tensor([self.engine.encode(text)], device=self.device)
        sites = {} if gate is None else {f"module:model.layers.{gate.layer}.mlp.gate_proj": gate.hook}
        with native_sites(self.engine.model, sites):
            out = self.engine.body(input_ids=ids, use_cache=False)
        return out.last_hidden_state[0, -1].clone()

    def generate(self, args, params):
        tok = self.engine.tok
        rule = args[-1]
        paired = len(args) == 3
        texts = [args[0] + args[1], args[1]] if paired else [args[0]]
        ids = [self.engine.encode(text) for text in texts]
        width = max(map(len, ids))
        eos = tok.eos_token_id
        if eos is None or not all(ids):
            raise ValueError("Generation needs an EOS token and a nonempty prompt")
        padded = [[eos] * (width-len(row)) + row for row in ids]
        masks = [[0] * (width-len(row)) + [1] * len(row) for row in ids]

        def edit(module, inputs, output):
            modified = output.clone()
            modified[:, -1] = steer(output[0, -1], output[1, -1], params[0])
            return modified

        criteria = StoppingCriteriaList([AnswerComplete(tok, rule, width)])
        with native_sites(self.engine.model, {"final_norm": edit} if paired else {}):
            result = self.engine.model.generate(
                input_ids=torch.tensor(padded, device=self.device),
                attention_mask=torch.tensor(masks, device=self.device), max_new_tokens=params[-1],
                do_sample=False, use_cache=True, pad_token_id=eos, eos_token_id=eos,
                stopping_criteria=criteria, return_dict_in_generate=False)
        tokens = result[:, width:]
        if paired and not torch.equal(tokens[0], tokens[1]):
            raise ValueError("Steered branches diverged")
        text = tok.decode(tokens[0].tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return dict(text=text.strip(), satisfied=complete(rule, text), tokens=tokens.shape[1])

    def evaluate(self, node, args):
        op, p = node["op"], node["params"]
        if op in TEMPLATES:
            return self.arithmetic(node, args)
        if op in ("bind", "soft_bind"):
            return self.bind(op, args[0])
        if op == "split":
            layer, column = p
            weight = self.gate(layer).weight
            if column >= weight.shape[1]:
                raise ValueError("Split exceeds gate input width")
            part = Part(layer, column, tuple(range(weight.shape[0])))
            return part, part
        if op in ("swap", "cycle", "permute"):
            return args[0].route(op, p)
        if op == "combine":
            return Gate(*args)
        if op == "materialize":
            return args[0].materialize(self.gate(args[0].layer).weight)
        if op == "forward":
            return self.forward(*args)
        if op == "steer":
            return steer(*args, p[0])
        if op in ("contrast", "mean"):
            a, b = (x.float() for x in args)
            return ((a-b) if op == "contrast" else (a+b)) / 2
        if op in ("align", "choose"):
            if max(p[0]) >= self.engine.head.weight.shape[0]:
                raise ValueError("No such vocabulary row")
            rows = self.engine.head.weight[p[0]]
            if op == "align":
                return align(args[0], rows, p[1])
            return p[0][(rows.float() @ args[0].float()).argmax().item()]
        if op == "stop_when":
            return p[0]
        if op == "generate":
            return self.generate(args, p)
        raise ValueError(f"Unknown graph operation {op}")

    def readout(self, kind, value):
        if kind == "response":
            return value
        if kind == "state":
            value = self.engine.head(value.to(self.engine.head.weight.dtype))
        token = value if isinstance(value, int) else value.argmax().item()
        return dict(text=self.engine.tok.decode([token]).strip(), token=token)


@torch.inference_mode()
def execute(config, engine, request):
    plan = build(config)
    validate_inputs(plan, request)
    graph = Graph(engine)
    values, steps = dict(request), []
    name = plan["emit"]
    for pc, node in enumerate(plan["schedule"]):
        op = node["op"]
        args = [values[key] for key in node["inputs"]]
        step = {"op": op, "outputs": node["outputs"]}
        steps.append(step)
        with operation("graph", pc, op, node, request, values, engine=engine) as port:
            if op == "return_if_satisfied":
                step["returned"] = args[0]["satisfied"]
                port.send("after", step["returned"])
                if step["returned"]:
                    name = node["inputs"][0]
                    break
                continue
            result = graph.evaluate(node, args)
            port.send("after", result)
            values.update(zip(node["outputs"], result if op == "split" else (result,), strict=True))
    return dict(output=graph.readout(plan["types"][name], values[name]), emitted=name, steps=steps)


def live(config, checkpoint, request, **kwargs):
    validate_inputs(build(config), request)
    return execute(config, Engine(checkpoint, **kwargs), request)
