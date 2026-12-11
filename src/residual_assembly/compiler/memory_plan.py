"""Compile typed register-bank instructions. Address loops iterate the caller's key list."""

import re

TARGET = "qwen.memory"
NAME = r"[a-z_][a-z0-9_]*"
COLLECTIONS = ("slots", "requests")


def lower(source):
    """Translate readable statements to TARDIS 0.7, including snapshot temporaries."""
    lines = [line.partition("#")[0].expandtabs(4).rstrip() for line in source.splitlines()]
    lines = [line for line in lines if line][1:]
    temporary = "read_result"
    names = set(re.findall(NAME, source))
    while temporary in names:
        temporary += "_"
    collections = set()
    output = []
    in_loop = False

    def address(value):
        if value.endswith(".last"):
            collection = value[:-5]
            collections.add(collection)
            return f"LAST({collection.upper()})"
        return value

    operand = rf"({NAME}(?:\.last)?)"
    for line in lines:
        statement = line.lstrip(" ")
        indent = len(line) - len(statement)
        if indent == 0 and in_loop:
            output.append("END")
            in_loop = False
        if indent != (4 if in_loop else 0):
            raise ValueError(f"Unexpected indentation: {line}")
        loop = re.fullmatch(rf"for ({NAME}) in (slots|requests):", statement)
        read = re.fullmatch(rf"({NAME}) = read\({operand}\)(\.value)?", statement)
        emit_read = re.fullmatch(rf"emit read\({operand}\)", statement)
        bind = re.fullmatch(rf"({NAME}) = ({NAME})(\.value)?", statement)
        write = re.fullmatch(rf"write\({operand},\s*({NAME})\)", statement)
        clear = re.fullmatch(rf"clear\({operand}\)", statement)
        emit = re.fullmatch(rf"emit ({NAME})", statement)
        if loop and not in_loop:
            slot, collection = loop.groups()
            collections.add(collection)
            output.append(f"FOR {slot} IN {collection.upper()}")
            in_loop = True
        elif read:
            dest, key, project = read.groups()
            output.append(f"READ {address(key)} INTO {temporary if project else dest}")
            if project:
                output.append(f"BIND {dest} FROM {temporary}.VALUE")
        elif emit_read:
            output.extend([f"READ {address(emit_read[1])} INTO {temporary}", f"EMIT {temporary}"])
        elif bind:
            dest, src, project = bind.groups()
            output.append(f"BIND {dest} FROM {src}" + (".VALUE" if project else ""))
        elif write:
            output.append(f"WRITE {address(write[1])} FROM {write[2]}")
        elif clear:
            output.append(f"CLEAR {address(clear[1])}")
        elif emit:
            output.append(f"EMIT {emit[1]}")
        else:
            raise ValueError(f"Invalid memory statement: {line}")
    if in_loop:
        output.append("END")
    if len(collections) != 1 or not collections.issubset(COLLECTIONS):
        raise ValueError("Use one address list, slots or requests")
    return ["TARDIS 0.7", "INPUT " + collections.pop().upper(), *output]


def parse(lines):
    if len(lines) < 3 or lines[1] not in ("INPUT SLOTS", "INPUT REQUESTS"):
        raise ValueError("Expected INPUT SLOTS or INPUT REQUESTS and a memory program")
    collection = lines[1].split()[1]
    program = []
    body = program
    outer_types = {}
    types = outer_types
    for line in lines[2:]:
        words = line.split()
        match words:
            case ["FOR", key, "IN", source]:
                if body is not program or source != collection or key in types or not re.fullmatch(NAME, key):
                    raise ValueError(f"Invalid address loop: {line}")
                body = []
                program.append(["for", key, body])
                types = {**outer_types, key: "address"}
                continue
            case ["END"]:
                if body is program or not body:
                    raise ValueError("END requires a nonempty memory loop")
                body, types = program, outer_types
                continue
            case ["READ", address, "INTO", dest]:
                operation = ["read", address, dest]
                kind = "entry"
            case ["BIND", dest, "FROM", operand]:
                address = None
                name = operand.removesuffix(".VALUE")
                if operand != name and types.get(name) == "entry":
                    operation = ["value", name, dest]
                elif operand == name and types.get(name) == "payload":
                    operation = ["bind", name, dest]
                else:
                    raise ValueError(f"Expected an entry.VALUE or a bound payload: {line}")
                kind = "payload"
            case ["WRITE", address, "FROM", payload]:
                if types.get(payload) != "payload":
                    raise ValueError(f"Expected a bound payload: {line}")
                operation, dest = ["write", address, payload], None
            case ["CLEAR", address]:
                operation, dest = ["clear", address], None
            case ["EMIT", entry] if types.get(entry) == "entry":
                operation, dest, address = ["emit", entry], None, None
            case _:
                raise ValueError(f"Invalid memory instruction: {line}")
        if address is not None and address != f"LAST({collection})" and types.get(address) != "address":
            raise ValueError(f"Unknown address: {address}")
        if dest is not None:
            if not re.fullmatch(NAME, dest) or dest == collection.lower() or types.get(dest, kind) != kind:
                raise ValueError(f"Invalid {kind} destination: {dest}")
            types[dest] = kind
        body.append(operation)
    if body is not program:
        raise ValueError("Missing END for memory loop")
    return {"memory_source": lines[1:]}, program


def build(config):
    if not isinstance(config, dict) or config.keys() != {"memory_source"}:
        raise ValueError("Invalid memory operands")
    source = config["memory_source"]
    if not isinstance(source, list) or not all(isinstance(line, str) for line in source):
        raise ValueError("Expected memory instructions")
    _, program = parse(["TARDIS 0.7", *source])
    return {"format": "ra.memory/1", "target": TARGET, "operands": config, "instructions": program}
