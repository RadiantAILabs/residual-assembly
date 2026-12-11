"""Replay the packaged artifact with the installed shared residual-assembly core."""
import json
import sys
from functools import lru_cache
from pathlib import Path

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.runtime.policy import execute

HERE = Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def plan():
    artifact = HERE / "livecode.tqc"
    config = load_plan(artifact)
    if build_plan(config) != build_plan(compile_program(HERE / "policy.ra")):
        raise ValueError("compiled artifact and policy source differ")
    return config


def read_json(data):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate JSON key")
        return obj
    def invalid(value):
        raise ValueError("invalid JSON number")
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def evaluate(payload):
    result = execute(plan(),payload,full_trace=True)
    return result["value"], {s["let"]:s["value"] for s in result["trace"] if "let" in s}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 replay.py row.json")
    print(json.dumps(evaluate(read_json(Path(sys.argv[1]).read_bytes()))[0],ensure_ascii=False))
