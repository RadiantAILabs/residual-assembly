"""Execute a two-counter machine by wiring together calls to Qwen's decimal cell."""

import argparse
import json
from pathlib import Path

from residual_assembly.backends.qwen35.qwen_decimal import Cell
from residual_assembly.compiler.counter_source import validate_program


def sweep(cell, digits, direction, flag):
    """Scan least-significant digit first, passing the carry or borrow to the next digit."""
    result = []
    for digit in digits:
        value, flag = cell.step(digit, direction, flag)
        result.append(value)
    return result, flag


def tick(cell, program, counters, state):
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
    clock = 0
    while True:
        yield {
            "clock": clock,
            "counters": ["".join(reversed(digits)) for digits in counters],
            "state": state,
            "halted": state[halt_label] == "1",
        }
        if state[halt_label] == "1" or clock == cap:
            return
        counters, state = tick(cell, program, counters, state)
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
