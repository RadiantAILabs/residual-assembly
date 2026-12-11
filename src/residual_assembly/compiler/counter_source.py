"""Lower the readable two-counter dialect to the executor's numbered instruction list."""
import re


TARGET = "qwen.counters"
NAME = r"[a-z][a-z0-9_]*"


def compile_counter_source(source):
    lines = [(n, line.partition("#")[0].strip()) for n, line in enumerate(source.splitlines(), 1)]
    lines = [(n, text) for n, text in lines if text]
    if not lines or lines[0][1] != "target qwen.counters":
        raise ValueError("Expected target qwen.counters")
    header = re.fullmatch(rf"counters ({NAME}), *({NAME})", lines[1][1]) if len(lines) > 1 else None
    if not header or header[1] == header[2]:
        raise ValueError("Declare two distinct counters with 'counters a, b'")
    registers = {header[1]: 0, header[2]: 1}
    labels = {}
    pending = []

    for n, text in lines[2:]:
        label = re.fullmatch(rf"({NAME}):", text)
        if label:
            if label[1] in labels:
                raise ValueError(f"Line {n}: duplicate label {label[1]}")
            labels[label[1]] = len(pending)
            continue
        if text == "halt":
            pending.append((n, ["halt"]))
            continue

        take = re.fullmatch(rf"take (?:([1-9][0-9]*) from )?({NAME}) else ({NAME})(?: -> ({NAME}))?", text)
        add = re.fullmatch(rf"inc ({NAME})(?: -> ({NAME}))?", text)
        if take:
            count, register, empty, success = take.groups()
        elif add:
            register, success = add.groups()
        else:
            raise ValueError(f"Line {n}: unrecognized counter instruction: {text}")
        if register not in registers:
            raise ValueError(f"Line {n}: undeclared counter {register}")
        reg = registers[register]
        if take:
            for _ in range(int(count or 1) - 1):
                pending.append((n, ["decjz", reg, empty, None]))
            pending.append((n, ["decjz", reg, empty, success]))
        else:
            pending.append((n, ["inc", reg, success]))

    # Labels refer to machine instructions, so resolve them after counted takes expand.
    program = []
    for index, (n, row) in enumerate(pending):
        for operand in range(2, len(row)):
            label = row[operand]
            destination = index + 1 if label is None else labels.get(label)
            if destination is None or destination >= len(pending):
                raise ValueError(f"Line {n}: destination must name an instruction")
            row[operand] = destination
        program.append(row)
    if program.count(["halt"]) != 1:
        raise ValueError("A counter program needs exactly one halt")
    return program


def validate_program(program):
    if not isinstance(program, (list, tuple)):
        raise ValueError("Expected a list of counter instructions")
    for row in program:
        if not isinstance(row, (list, tuple)) or not row or not isinstance(row[0], str):
            raise ValueError("Expected a counter instruction")
        op, *args = row
        arity = {"halt": 0, "inc": 2, "decjz": 3}.get(op)
        if arity != len(args):
            raise ValueError(f"Invalid instruction: {op} {args}")
        if args and (type(args[0]) is not int or args[0] not in (0, 1)):
            raise ValueError("Register must be 0 or 1")
        if any(type(label) is not int or not 0 <= label < len(program) for label in args[1:]):
            raise ValueError("Destination must be an instruction index")
    if [row[0] for row in program].count("halt") != 1:
        raise ValueError("Program must have one halt site")


def build(config):
    if not isinstance(config, dict) or set(config) != {"counter_ops"}:
        raise ValueError("Expected counter program operands")
    validate_program(config["counter_ops"])
    return {"format": "ra.counters/1", "target": TARGET, "operands": config}
