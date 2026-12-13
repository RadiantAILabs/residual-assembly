"""Execute a two-counter machine by wiring together calls to Qwen's decimal cell."""

import argparse
import json
from pathlib import Path

from residual_assembly.backends.qwen35.board_runtime import _Stages, _identity, _observing
from residual_assembly.backends.qwen35.qwen_decimal import Cell
from residual_assembly.compiler.counter_source import validate_program


def sweep(cell, digits, direction, flag):
    """Scan least-significant digit first, passing the carry or borrow to the next digit."""
    result = []
    for digit in digits:
        value, flag = cell.step(digit, direction, flag)
        result.append(value)
    return result, flag


def _tick(cell, program, counters, state):
    """Advance both counters and the one-hot instruction pointer by one clock.

    Instruction types and destinations are fixed by the program. Qwen supplies
    the bits that enable each counter update and choose the next label.
    """
    def inhibit(x, y):
        """The borrow bit of x − y equals (NOT x) AND y for one-bit operands."""
        return cell.step(x, "-", y)[1]

    def any_active(bits):
        """Combine incoming control bits with OR built from Qwen's borrow operation."""
        if not bits:
            return "0"
        result = bits[0]
        for bit in bits[1:]:
            result = inhibit(inhibit(result, inhibit(bit, "1")), "1")
        return result

    # A high zero accommodates a possible increment. A borrow past that digit
    # when subtracting one identifies a zero counter.
    words = [digits + ["0"] for digits in counters]
    zero_flags = [sweep(cell, digits, "-", "1")[1] for digits in words]

    increments = [[], []]
    decrements = [[], []]
    incoming = [[] for _ in program]
    for label, instruction in enumerate(program):
        active = state[label]
        kind, *args = instruction
        if kind == "halt":
            incoming[label].append(active)
        elif kind == "inc":
            register, destination = args
            increments[register].append(active)
            incoming[destination].append(active)
        elif kind == "decjz":
            register, zero_destination, positive_destination = args
            positive = inhibit(zero_flags[register], active)
            zero = inhibit(positive, active)
            decrements[register].append(positive)
            incoming[positive_destination].append(positive)
            incoming[zero_destination].append(zero)
        else:
            raise ValueError(kind)

    updated = []
    for register, digits in enumerate(words):
        after_increment, _ = sweep(cell, digits, "+", any_active(increments[register]))
        after_decrement, _ = sweep(cell, after_increment, "-", any_active(decrements[register]))
        updated.append(after_decrement)
    return updated, [any_active(bits) for bits in incoming]


def _words(counters):
    return ["".join(reversed(digits)) for digits in counters]


def _digits(words):
    return [list(reversed(word)) for word in words]


def _valid_words(value, widths):
    return (isinstance(value, list) and len(value) == 2 and
            all(isinstance(w, str) and len(w) == width and w.isascii() and w.isdigit()
                for w, width in zip(value, widths)))


def _one_hot(bits, size):
    return (isinstance(bits, list) and len(bits) == size and bits.count("1") == 1
            and all(b in ("0", "1") for b in bits))


class _ObservedCell:
    def __init__(self, cell, stages, pc, artifacts):
        self.cell, self.stages, self.pc, self.artifacts = cell, stages, pc, artifacts
        self.index = 0

    def step(self, digit, direction, carry):
        index = self.index
        self.index += 1
        return self.stages.call(self.pc, "cell", self.artifacts, (digit, direction, carry),
            lambda args: self.cell.step(*args),
            before=lambda v: (isinstance(v, tuple) and len(v) == 3 and _digit(v[0])
                              and v[1] == direction and v[2] in ("0", "1")),
            after=lambda v: (isinstance(v, tuple) and len(v) == 2 and _digit(v[0])
                             and v[1] in ("0", "1")),
            instruction=dict(op="cell", index=index, direction=direction))


def _digit(value):
    return isinstance(value, str) and len(value) == 1 and value in "0123456789"


def tick(cell, program, counters, state, *, _request=None, _clock=0):
    if not _observing():
        return _tick(cell, program, counters, state)

    words = _words(counters)
    if not _one_hot(state, len(program)):
        raise ValueError("Expected one active counter instruction")
    pc = state.index("1")
    kind, *args = program[pc]
    artifacts = dict(clock=_clock, counters=words, state=state, program=program)
    request = _request if _request is not None else dict(counters=words, state=state)
    stages = _Stages("qwen.counters", request, model=getattr(cell, "model", None))
    widths = [len(w) for w in words]
    destinations = args[1:] if args else [pc]
    with stages.open(pc, kind, artifacts, {"op": kind, "args": args}) as port:
        words = stages.send(port, "before", words, lambda v: _valid_words(v, widths))
        observed = _ObservedCell(cell, stages, pc, dict(artifacts, counters=words))
        updated, pointer = _tick(observed, program, _digits(words), state)

        def successor(value):
            return (isinstance(value, tuple) and len(value) == 2
                    and _valid_words(value[0], [w + 1 for w in widths])
                    and _one_hot(value[1], len(program)) and value[1].index("1") in destinations)

        result = stages.send(port, "after", (_words(updated), pointer), successor,
                             {"operands": words, "cell_calls": observed.index})
        if stages.changed and not successor(result):
            raise ValueError("Projected cell output produced an invalid counter successor")
        return _digits(result[0]), result[1]


def execute(cell, program, a, b, cap=None):
    """Yield the initial state and each successor, including the final observed state.

    Counter words in the trace use most-significant digit first and retain
    padding. The halt bit comes from the active label. A cap limits clock steps.
    """
    for word in (a, b):
        if not (word.isascii() and word.isdigit()):
            raise ValueError("Counter inputs must be nonempty unsigned decimal words")
    validate_program(program)
    if cap is not None and cap < 0:
        raise ValueError("Observation cap must be nonnegative")

    halt_label = next(i for i, row in enumerate(program) if row[0] == "halt")
    counters = [list(reversed(a)), list(reversed(b))]
    state = ["1"] + ["0"] * (len(program) - 1)
    request = dict(counters=[a, b], cap=cap)
    clock = 0
    while True:
        row = {
            "clock": clock,
            "counters": _words(counters),
            "state": state,
            "halted": state[halt_label] == "1",
        }
        if _observing():
            stages = _Stages("qwen.counters", request, model=getattr(cell, "model", None))
            pc = state.index("1")
            op = "halt" if row["halted"] else "observe"
            stages.call(pc, op, dict(row, program=program), row, _identity,
                        instruction={"op": op, "instruction": program[pc]})
        yield row
        if state[halt_label] == "1" or clock == cap:
            return
        counters, state = tick(cell, program, counters, state, _request=request, _clock=clock)
        clock += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("program", type=Path, help="Readable .ra source or a JSON list of instructions")
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--cap", type=int, help="Optional observation limit in machine steps")
    args = parser.parse_args()
    source = args.program.read_text()
    if args.program.suffix == ".ra":
        from residual_assembly.compiler.counter_source import compile_counter_source

        try:
            program = compile_counter_source(source)
        except ValueError as error:
            parser.error(str(error))
    else:
        program = json.loads(source)
    for row in execute(Cell(args.checkpoint), program, args.a, args.b, args.cap):
        print(json.dumps(row), flush=True)
