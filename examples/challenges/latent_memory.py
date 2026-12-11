"""Two challenges using Qwen-routed external memory. Run with --help for inputs."""

import argparse
import json

from residual_assembly.backends.qwen35.latent_memory import LatentMemory

READ, WRITE, CLEAR = "A", "B", "C"


def rotate_right(memory, bank, keys):
    """Rotate occupied slots one place right, carrying one latent payload across iterations."""
    unused = memory.empty[:-1]  # The read and clear instructions ignore the payload wire.
    bank, carry, _ = memory.advance(bank, READ, keys[-1], unused)
    for key in keys:
        bank, outgoing, _ = memory.advance(bank, READ, key, unused)
        bank, _, _ = memory.advance(bank, WRITE, key, carry)
        carry = outgoing
    return bank


def collect_once(memory, bank, keys):
    """Read and clear each requested mailbox. Keep the presence bit from the read."""
    unused = memory.empty[:-1]
    for key in keys:
        bank, value, present = memory.advance(bank, READ, key, unused)
        bank, _, _ = memory.advance(bank, CLEAR, key, unused)
        yield key, value, present


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    commands = parser.add_subparsers(dest="command", required=True)
    rotate = commands.add_parser("rotate", help="Rotate one to five single-token payloads right.")
    rotate.add_argument("values", nargs="+")
    collect = commands.add_parser("collect", help="Deliver to mailboxes, then collect in request order.")
    collect.add_argument("--put", nargs=2, action="append", default=[], metavar=("KEY", "VALUE"))
    collect.add_argument("keys", nargs="+", choices=LatentMemory.registers)

    args = parser.parse_args()
    if args.command == "rotate":
        if len(args.values) > len(LatentMemory.registers):
            parser.error("rotate accepts at most five values")
        keys = LatentMemory.registers[:len(args.values)]
        deliveries = zip(keys, args.values)
    else:
        if any(key not in LatentMemory.registers for key, _ in args.put):
            parser.error("--put keys must be D, I, J, K or M")
        keys = args.keys
        deliveries = args.put

    memory = LatentMemory(args.checkpoint)
    bank = memory.empty_bank()
    for key, symbol in deliveries:
        bank, _, _ = memory.advance(bank, WRITE, key, memory.encode(symbol))

    if args.command == "rotate":
        bank = rotate_right(memory, bank, keys)
        for key in keys:
            bank, value, present = memory.advance(bank, READ, key, memory.empty[:-1])
            print(json.dumps({"key": key, "value": memory.decode(value), "present": present}))
    else:
        for key, value, present in collect_once(memory, bank, keys):
            print(json.dumps({"key": key, "value": memory.decode(value), "present": present}))


if __name__ == "__main__":
    main()
