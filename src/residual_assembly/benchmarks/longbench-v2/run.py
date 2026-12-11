#!/usr/bin/env python3
"""Run a LongBench program on one public input and print the exact result as a JSON string."""
import argparse
import json
from pathlib import Path

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    packet = json.loads(args.packet.read_bytes())
    result = execute(compile_program(args.program), packet, args.model)
    print(json.dumps(result["value"], ensure_ascii=False))
