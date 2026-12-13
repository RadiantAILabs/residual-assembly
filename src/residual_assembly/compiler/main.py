"""Compile TARDIS source to a portable, versioned Qwen execution plan."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import build_plan, compile_program
from ..benchmarks import PROGRAMS, program_source
from ..language import LANGUAGE_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language-version", "--version", action="version",
                        version=f"Residual Assembly language {LANGUAGE_VERSION}",
                        help="print the supported RA language version and exit")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("source", nargs="?", type=Path)
    inputs.add_argument("--policy", choices=sorted(PROGRAMS), help="Compile an installed benchmark program")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("-o", "--output", type=Path)
    dest.add_argument("--inspect", action="store_true", help="Print the resolved plan as JSON")
    args = parser.parse_args()
    try:
        source = program_source(args.policy) if args.policy else args.source
        if args.output and isinstance(source, Path) and source.resolve() == args.output.resolve():
            raise ValueError("Source and output must be different paths")
        plan = build_plan(compile_program(source))
        if args.inspect:
            print(json.dumps(plan, indent=2))
            return
        with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            tmp.write_text(json.dumps(plan, indent=2) + "\n")
            tmp.replace(args.output)
        finally:
            tmp.unlink(missing_ok=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
