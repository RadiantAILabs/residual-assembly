"""Read four-field UTF-8 JSONL on stdin or from a file."""
import argparse
import json
import sys

from . import bind_operands, inspect_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("inputs", nargs="?", type=argparse.FileType("r", encoding="utf-8"), default=sys.stdin)
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(inspect_plan()))
        return
    for line in args.inputs:
        print(json.dumps(bind_operands(**json.loads(line)), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
