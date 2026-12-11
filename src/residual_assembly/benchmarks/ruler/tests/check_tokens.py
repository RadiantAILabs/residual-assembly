"""Exercise explicit generated-token inputs with the pinned tokenizer, without weights."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._ruler import adapters, requests
from residual_assembly.policies._ruler.fwe import require

HERE = Path(__file__).resolve().parent


def check(checkpoint):
    tok = adapters.load_tokenizer(checkpoint)
    sample = json.loads((HERE / "qa-refusal.json").read_bytes())["row"]
    row = {k: v for k, v in sample.items() if k != "samples"}
    row.update(task="qa_2", seed=25, input=row["input"].replace("pear", "plum"))
    for stage, continuation in [("native", "  Slate  "), ("top8", "\nSilver\t")]:
        req = requests.generation_request(row, stage)
        prompt, ids, ranges = adapters.encode_request(tok, req)
        row.setdefault("samples", {})[stage] = dict(stage=stage, seed=req["seed"],
            row_sha256=req["row_sha256"], prompt_sha256=requests.digest(prompt),
            input_ids_sha256=requests.digest(requests.canonical(ids)), ranges=ranges,
            token_ids=tok.encode(continuation, add_special_tokens=False) + [248046])
    plan = compile_program(HERE.parent / "ruler.ra")
    require(execute(plan, {"row": row}, model=checkpoint)["value"] == "\nSilver\t", "Token decoding")
    rejected = 0
    for key, value in [("seed", 26), ("row_sha256", "0" * 64), ("input_ids_sha256", "1" * 64),
                       ("ranges", []), ("prompt_sha256", "2" * 64), ("stage", "native"),
                       ("token_ids", [248046, 42, 248046])]:
        bad = deepcopy(row)
        bad["samples"]["top8"][key] = value
        try:
            execute(plan, {"row": bad}, model=checkpoint)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError(f"Accepted changed {key}")
    return dict(exact_token_decode=1, rejected_tape_mutations=rejected, live_generation_calls=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    print(json.dumps(check(parser.parse_args().tokenizer), indent=2, sort_keys=True))
