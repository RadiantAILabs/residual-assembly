"""Run frozen two-context RA with a per-request output boundary."""
import argparse
from pathlib import Path

import torch
from transformers import StoppingCriteriaList

from residual_assembly.backends.qwen35.engine import Engine
from residual_assembly.backends.qwen35.boundaries import AnswerComplete
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.native_program import execute

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def generate(engine, task, prompts):
    """Return the emitted token IDs for each request, omitting batch padding."""
    if task not in ("sql", "math") or not prompts:
        raise ValueError("Choose sql or math and supply at least one prompt")
    n = len(prompts)
    tok = engine.tok
    prefix = (ROOT / f"{task}.txt").read_text()
    ctx = tok([prefix + p for p in prompts] + prompts, padding=True,
              add_special_tokens=False, return_tensors="pt").to(engine.head.weight.device)
    width = ctx.input_ids.shape[1]

    def steer(module, args, output):
        positive, raw = output[:n, -1].float(), output[n:, -1].float()
        changed = (positive + 0.25 * (positive - raw)).to(output.dtype)
        edited = output.clone()
        edited[:, -1] = torch.cat([changed, changed])
        return edited

    settings = {
        "pad_token_id": tok.eos_token_id,
        "eos_token_id": tok.eos_token_id,
        "stopping_criteria": StoppingCriteriaList([AnswerComplete(tok, "json" if task == "sql" else task, width)]),
    }
    plan = compile_program(ROOT / f"{task}.ra")
    result = execute(plan, engine.model, {}, request=prompts,
                     projections={f"{task}_contexts": lambda _: dict(ctx)},
                     site_scopes={"steer": lambda _: {"final_norm": steer}},
                     generation_kwargs={"answer": settings})
    generated = result.artifacts["outcome"][:, width:]
    if not torch.equal(generated[:n], generated[n:]):
        raise RuntimeError("The two branches diverged")
    rows = []
    for ids in generated[:n].tolist():
        if tok.eos_token_id in ids:
            ids = ids[:ids.index(tok.eos_token_id)]
        rows.append(ids)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("task", choices=("sql", "math"))
    parser.add_argument("request")
    args = parser.parse_args()
    engine = Engine(args.model)
    engine.tok.padding_side = "left"
    engine.tok.pad_token = engine.tok.eos_token
    prompt = f"Task: {args.request}\nResponse:\n"
    ids, = generate(engine, args.task, [prompt])
    print(engine.tok.decode(ids, skip_special_tokens=True).strip())
