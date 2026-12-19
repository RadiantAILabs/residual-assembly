"""Supply four digit fields to a three-call qwen.compose program on CPU."""
import argparse
from pathlib import Path

import torch

from residual_assembly.backends.qwen35.engine import Engine
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.native_program import execute

ROOT = Path(__file__).resolve().parent
TEMPLATES = {
    "addition": "0+1=1\n1+2=3\n7+1=",
    "subtraction": "0+1=1\n1+2=3\n7-1=",
    "larger": "Which is larger?\nA=1 B=2: B\nA=5 B=2: A\nA=3 B=7: B\nA=8 B=4: A\nA=7 B=1:",
}


@torch.inference_mode()
def run(engine, task, fields):
    plan = compile_program(ROOT / f"{task}.ra")
    encoded = [engine.encode(str(i)) for i in range(10)]
    if any(len(ids) != 1 for ids in encoded):
        raise ValueError("The binding requires one token per digit")
    digits = [ids[0] for ids in encoded]
    embedding = engine.body.embed_tokens.weight
    if embedding.data_ptr() != engine.head.weight.data_ptr():
        raise ValueError("The checkpoint must tie the embedding and output weights")
    digit_rows = embedding[digits]
    inputs = {"input_ids": torch.tensor([[digits[n] for n in fields]])}
    projections = {
        name: lambda _, s=text: {"input_ids": torch.tensor([engine.encode(s)])}
        for name, text in TEMPLATES.items()
    }
    for i in range(4):
        projections[f"field{i}"] = lambda src, k=i: embedding[src["input_ids"][:, k]]

    def operand(value):
        if torch.is_tensor(value):
            return value
        scores = value.logits[:, -1, digits].double()
        return (scores.softmax(-1) @ digit_rows.double()).to(embedding.dtype)

    deliveries = []

    def bind(left, right):
        pair = torch.stack([operand(left), operand(right)], dim=1)

        def install(module, args, output):
            ids = args[0][0].tolist()
            slots = [i for i, token in enumerate(ids) if token in digits][-2:]
            if [ids[i] for i in slots] != [digits[7], digits[1]]:
                raise ValueError("Expected the two operand placeholders 7 and 1")
            edited = output.clone()
            edited[:, slots] = pair
            deliveries.append(torch.equal(edited[:, slots], pair))
            return edited

        return {"embeddings": install}

    options = {op["name"]: {"logits_to_keep": 1}
               for op in plan["native_program"] if op["op"] == "forward"}
    result = execute(plan, engine.model, inputs, request=task, projections=projections,
                     site_scopes={"bind": bind}, forward_kwargs=options)
    if deliveries != [True, True, True]:
        raise RuntimeError("Expected three verified operand deliveries")
    # Decode only after the last forward. All vocabulary IDs compete.
    return {key: engine.tok.decode([result.artifacts[key].logits[0, -1].argmax().item()]).strip()
            for key in ("left", "right", "answer")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("task", choices=("depots", "ledger"))
    parser.add_argument("fields", type=int, nargs=4, choices=range(10))
    args = parser.parse_args()
    print(run(Engine(args.model), args.task, args.fields))
