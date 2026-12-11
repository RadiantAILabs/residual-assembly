#!/usr/bin/env python3
"""Compile both entrypoints with the installed CLI and execute safe fixtures without weights."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent


def main():
    expected_native = "  Filed.\nAnswer: \\boxed{\\text{A}}\n\t"
    jobs = (("scoped","bypass",expected_native), ("qwen-choice","bypass",expected_native),
            ("scoped","passage","Answer: \\boxed{C}"))
    runs = []
    env = dict(os.environ)
    env.pop("QWEN_MODEL", None)
    with TemporaryDirectory() as folder:
        for program, fixture, expected in jobs:
            plan = Path(folder) / (program + ".tqc")
            subprocess.run(["ra-compile", str(BUNDLE / (program + ".ra")), "-o", str(plan)],
                           cwd=folder, env=env, check=True, capture_output=True)
            proc = subprocess.run(["ra-run", str(plan), "--prompt-file", str(HERE / (fixture + ".json"))],
                                  cwd=folder, env=env, check=True, capture_output=True)
            value = json.loads(proc.stdout)["value"]
            if value.encode() != expected.encode():
                raise ValueError("fresh CLI result differs")
            runs.append(dict(program=program, fixture=fixture, value=value,
                             utf8_sha256=hashlib.sha256(value.encode()).hexdigest(),
                             compiled_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest()))
    print(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()
