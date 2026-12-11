#!/usr/bin/env python3
"""Integration check for a separately installed shared policy compiler and runner."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from replay import evaluate, read_json


def matches(stdout, expected):
    # The CLI may print a text value or serialize its return. Preserve every
    # byte inside a literal string, including blank or trailing lines.
    if stdout == expected.encode() + b"\n":
        return True
    if not stdout:
        return False
    try:
        value = read_json(stdout)
    except (UnicodeError, ValueError):
        return False
    return value == expected or (isinstance(value,dict) and value.get("value") == expected)


def check():
    compiler, runner = shutil.which("ra-compile"), shutil.which("ra-run")
    if not compiler or not runner:
        raise SystemExit("Install the shared qwen.policy core and the delivered livecode ports to run the compiled check.")
    fixture = PACKAGE/"fixtures"
    cases = [read_json(line) for line in (fixture/"archive.jsonl").read_bytes().splitlines()]
    cases.extend(read_json((fixture/f).read_bytes()) for f in ["cli-example.json","synthetic-empty.json"])
    env = dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        artifact, packet = root/"livecode.tqc", root/"row.json"
        subprocess.run([compiler,PACKAGE/"policy.ra","-o",artifact],check=True,env=env,
                       stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,timeout=30)
        for case in cases:
            expected,_ = evaluate(case)
            packet.write_text(json.dumps(case))
            result = subprocess.run([runner,artifact,"--prompt-file",packet],check=True,env=env,
                                    stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,timeout=30)
            if not matches(result.stdout,expected):
                raise ValueError("compiled core and source interpreter differ")
        return dict(compiled_outputs=len(cases),tqc_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())


if __name__=="__main__":
    print(json.dumps(check()))
