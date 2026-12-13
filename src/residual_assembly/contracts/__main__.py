"""List RA operation IDs or inspect one operation's executable contract."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from . import OPERATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", help="stable operation ID or family prefix")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="emit full records as a JSON array")
    mode.add_argument("--check", action="store_true", help="run the selected unittest witnesses from the checkout root")
    mode.add_argument("--evidence", action="store_true", help="show scoped behavioral measurements for each selected ID")
    mode.add_argument("--trace", type=Path, metavar="RUN.json", help="check a free-running composed program")
    parser.add_argument("--input", type=Path, help="independent original literal data or search reference JSON")
    parser.add_argument("--checkpoint", type=Path, help="local tokenizer/config directory for literal checks")
    parser.add_argument("--program", type=Path, help="check a literal trace against the intended .ra source or .tqc plan")
    args = parser.parse_args()
    if args.trace:
        from .trace_cli import check_trace
        if args.input is None:
            parser.error("--trace requires --input")
        try:
            result = check_trace(args.id, args.trace, args.input, args.checkpoint, args.program)
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return {"satisfied": 0, "violated": 1, "incomplete": 2}[result["status"]]
    if args.input is not None or args.checkpoint is not None or args.program is not None:
        parser.error("--input, --checkpoint and --program require --trace")
    matches = [op for name, op in sorted(OPERATIONS.items())
               if not args.id or name == args.id or name.startswith(args.id + ".")]
    if not matches:
        parser.error(f"unknown operation or family {args.id!r}")
    if args.evidence:
        from .qualification import measurements

        print(json.dumps({op.id: measurements(op.id) for op in matches}, indent=2))
        return 0
    if args.check:
        if not Path("tests/test_operation_contracts.py").is_file():
            parser.error("--check requires a source checkout with tests as the current directory")
        selectors = {ref for op in matches for ref in op.checks}
        if args.id is None:
            selectors.add("test_operation_contracts.InventoryTests")
        # A class selector already includes its individual methods.
        selectors = sorted(ref for ref in selectors if ref.rpartition(".")[0] not in selectors)
        # Discovery imports sibling test fixtures by their top-level module names.
        runner = "import sys, unittest; sys.path.insert(0, 'tests'); unittest.main(module=None)"
        return subprocess.run([sys.executable, "-c", runner, *selectors]).returncode
    if args.json or args.id in OPERATIONS:
        records = [dict(asdict(op), check_command=op.check_command) for op in matches]
        print(json.dumps(records if args.json else records[0], indent=2, ensure_ascii=False))
    else:
        for op in matches:
            print(f"{op.id:<36} {op.surface}")


if __name__ == "__main__":
    raise SystemExit(main())
