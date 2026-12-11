"""Compile and run every qwen.policy source with the installed CLI and public fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent


def check(compiler, runner):
    cases = [
        ("ruler.ra", "qa-refusal.json", "  Iris\n"),
        ("programs/native.ra", "qa-refusal.json", "  Iris\n"),
        ("programs/qa-reader.ra", "qa-refusal.json", "  Iris\n"),
        ("programs/fwe-copy.ra", "fwe-closed.json", "  1. pear 2. plum 3. mint\n"),
    ]
    receipts = []
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "ruler.tqc"
        for program, fixture, expected in cases:
            subprocess.run([compiler, BUNDLE / program, "-o", target], check=True)
            out = subprocess.check_output([runner, target, "--prompt-file", HERE / fixture])
            result = json.loads(out)
            if result["value"] != expected:
                raise ValueError(f"Unexpected public example result for {program}")
            receipts.append(dict(program=program, packet="tests/" + fixture, expected=expected,
                                 utf8_sha256=hashlib.sha256(expected.encode()).hexdigest()))
    return dict(compiled=len(cases), executed=len(cases), samples="explicit synthetic raw generations",
                live_generation_calls=0, cases=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="ra-compile")
    parser.add_argument("--runner", default="ra-run")
    a = parser.parse_args()
    print(json.dumps(check(a.compiler, a.runner), indent=2, sort_keys=True))
