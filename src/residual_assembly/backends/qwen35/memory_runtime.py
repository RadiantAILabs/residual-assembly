"""Execute a validated memory plan on Qwen-routed external storage."""

import json
from typing import NamedTuple

import torch

from ...compiler import memory_plan
from .latent_memory import LatentMemory, save_bank
from .memory_port import validate_memory_inputs


class Entry(NamedTuple):
    key: str
    value: torch.Tensor
    present: bool


def execute(memory, bank, keys, instructions):
    """Return the final bank and emitted snapshots. Payloads stay tensors throughout."""
    unused = memory.empty[:-1]
    validate_memory_inputs(bank, unused, memory.capacity, memory.width)
    if not isinstance(keys, list) or any(
        not isinstance(key, str) or len(key) != memory.depth
        or any(digit not in memory.registers for digit in key) for key in keys
    ):
        raise ValueError("Expected an ordered list of valid memory addresses")
    bindings = {}
    outputs = []

    def address(operand):
        if operand.startswith("LAST("):
            if not keys:
                raise ValueError("LAST requires a nonempty address list")
            return keys[-1]
        return bindings[operand]

    def run(block):
        nonlocal bank
        for instruction in block:
            match instruction:
                case ["for", name, body]:
                    for key in keys:
                        bindings[name] = key
                        run(body)
                case ["read", operand, dest]:
                    key = address(operand)
                    bank, value, present = memory.advance(bank, "A", key, unused)
                    bindings[dest] = Entry(key, value, present)
                case ["value", entry, dest]:
                    bindings[dest] = bindings[entry].value
                case ["bind", payload, dest]:
                    bindings[dest] = bindings[payload]
                case ["write", operand, payload]:
                    bank, _, _ = memory.advance(bank, "B", address(operand), bindings[payload])
                case ["clear", operand]:
                    bank, _, _ = memory.advance(bank, "C", address(operand), unused)
                case ["emit", entry]:
                    outputs.append(bindings[entry])
                case _:
                    raise ValueError(f"Unknown memory instruction: {instruction}")

    run(instructions)
    return bank, outputs


def live(config, checkpoint, path, load_path=None, save_path=None):
    """Initialize or resume the tensor bank, run the program, then decode emitted entries."""
    plan = memory_plan.build(config)
    collection = config["memory_source"][0].split()[1].lower()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or collection not in data or data.keys() - {collection, "put", "depth"}:
        raise ValueError(f"Expected JSON with {collection} and optional put and depth")
    deliveries = data.get("put", [])
    if not isinstance(deliveries, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)
        for pair in deliveries
    ):
        raise ValueError("put must contain [address, single-token payload] pairs")
    depth = data.get("depth", 1)
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    memory = LatentMemory(checkpoint, depth)
    bank = torch.load(load_path, weights_only=True, map_location="cpu") if load_path else memory.empty_bank()
    for key, symbol in deliveries:
        bank, _, _ = memory.advance(bank, "B", key, memory.encode(symbol))
    bank, entries = execute(memory, bank, data[collection], plan["instructions"])
    result = [dict(key=e.key, value=memory.decode(e.value), present=e.present) for e in entries]
    if save_path:
        save_bank(bank, save_path)
    return result
