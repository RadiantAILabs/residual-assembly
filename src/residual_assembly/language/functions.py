"""Expand named TARDIS instruction sequences before target validation."""

import re


def expand_functions(lines):
    """Inline named instruction sequences before checking the target grammar."""
    definitions = {}
    expanded = []
    name = None
    for line in lines:
        op, *args = line.split()
        if op == "FUNC":
            if name is not None or not args:
                raise ValueError("Expected a top-level FUNC name followed by optional parameters")
            name, *params = args
            if not all(re.fullmatch(r"[A-Z][A-Z0-9_]*", arg) for arg in args):
                raise ValueError("Function and parameter names must be uppercase identifiers")
            if name in definitions or len(params) != len(set(params)):
                raise ValueError(f"Duplicate function or parameter in {name}")
            body = []
        elif op == "END_FUNC":
            if name is None or args or not body:
                raise ValueError("END_FUNC requires an open function with a body")
            definitions[name] = (params, body)
            name = None
        else:
            if op == "CALL":
                if not args or args[0] not in definitions:
                    raise ValueError(f"Declare the function before calling it: {line}")
                formals, template = definitions[args[0]]
                if len(args) - 1 != len(formals):
                    raise ValueError(f"{args[0]} expects {len(formals)} operands")
                bindings = dict(zip(("$" + p for p in formals), args[1:]))
                instructions = [[bindings.get(word, word) for word in words] for words in template]
            else:
                instructions = [[op, *args]]
            for words in instructions:
                for word in words:
                    if word.startswith("$") and (name is None or word[1:] not in params):
                        raise ValueError(f"Unbound function parameter {word}")
                if name is None:
                    expanded.append(" ".join(words))
                else:
                    body.append(words)
    if name is not None:
        raise ValueError(f"Missing END_FUNC for {name}")
    return expanded
