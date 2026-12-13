"""Execute a validated memory plan on Qwen-routed external storage."""

import json
from copy import copy
from typing import NamedTuple

import torch

from ...compiler import memory_plan
from .board_runtime import _Stages, _identity, _like, _observing
from .latent_memory import LatentMemory, save_bank
from .memory_port import apply_routed_memory, validate_memory_inputs


class Entry(NamedTuple):
    key: str
    value: torch.Tensor
    present: bool


def _address(memory, key):
    return (isinstance(key, str) and len(key) == memory.depth
            and all(digit in memory.registers for digit in key))


def _payload(value, template):
    return _like(value, template) and bool(torch.isfinite(value).all())


def _entry(value, original):
    return (isinstance(value, Entry) and value.key == original.key and value.present is original.present
            and _payload(value.value, original.value)
            and (original.present or torch.equal(value.value, original.value)))


def _advance(memory, bank, opcode, key, payload, stages, pc):
    if getattr(memory.advance, "__func__", None) is not LatentMemory.advance:
        return memory.advance(bank, opcode, key, payload)
    # Use the two halves of the stock advance once. The Qwen-selected buses
    # and the resulting bank/presence are observable effects of this operation.
    validate_memory_inputs(bank, payload, memory.capacity, memory.width)
    state = dict(bank=bank, key=key, opcode=opcode, payload=payload)
    slot, instruction, _ = stages.call(pc, "route", state, (opcode, key),
                                       lambda args: memory.routes(*args))

    def write_operands(args):
        return (isinstance(args, tuple) and len(args) == 3 and _like(args[0], slot)
                and torch.equal(args[0], slot) and _like(args[1], instruction)
                and torch.equal(args[1], instruction) and _payload(args[2], payload))

    @torch.inference_mode()
    def apply(args):
        slot, opcode_bus, payload = args
        return apply_routed_memory(bank, payload, memory.empty, slot, opcode_bus)

    return stages.call(pc, "apply", state, (slot, instruction, payload), apply,
                       before=write_operands if opcode == "B" and instruction[1].item() == 1 else None)


def _native_model(memory):
    model = getattr(memory, "model", None)
    if (model is not None and isinstance(memory, LatentMemory)
            and len(model.model.layers) != model.config.get_text_config().num_hidden_layers):
        # Standalone LatentMemory.__init__ releases the suffix. A deployment
        # that owns only that prefix supplies its own stock model in the handler.
        return None
    return model


def execute(memory, bank, keys, instructions, *, _stages=None):
    """Return the final bank and emitted snapshots. Payloads stay tensors throughout."""
    unused = memory.empty[:-1]
    validate_memory_inputs(bank, unused, memory.capacity, memory.width)
    if not isinstance(keys, list) or any(not _address(memory, key) for key in keys):
        raise ValueError("Expected an ordered list of valid memory addresses")
    stages = _stages
    if stages is None and _observing():
        stages = _Stages("qwen.memory", dict(keys=keys, bank=bank), model=_native_model(memory))
    bindings = {}
    outputs = []

    def address(operand):
        if operand.startswith("LAST("):
            if not keys:
                raise ValueError("LAST requires a nonempty address list")
            return keys[-1]
        return bindings[operand]

    def run(block, path=(), iteration=None):
        nonlocal bank
        for pc, instruction in enumerate(block):
            op, *args = instruction
            if stages:
                state = dict(bank=bank, bindings=bindings, outputs=outputs, keys=keys, iteration=iteration)
                desc = dict(op=op, args=args, path=(*path, pc))
            if op == "for":
                name, body = args
                if stages:
                    with stages.open(pc, op, state, desc) as port:
                        stages.send(port, "before", keys)
                        for index, key in enumerate(keys):
                            loop_state = dict(bank=bank, bindings=bindings, outputs=outputs, keys=keys, index=index)
                            bindings[name] = stages.call(pc, "iteration", loop_state, key, _identity,
                                                         after=lambda v: _address(memory, v), instruction=desc)
                            run(body, (*path, pc), index)
                        stages.send(port, "after", bindings, details={"bank": bank})
                else:
                    for key in keys:
                        bindings[name] = key
                        run(body)
            elif op in ("read", "write", "clear"):
                opcode = {"read": "A", "write": "B", "clear": "C"}[op]
                if stages:
                    with stages.open(pc, op, state, desc) as port:
                        key = address(args[0])
                        if op == "write":
                            key, payload = stages.send(port, "before", (key, bindings[args[1]]),
                                lambda v: isinstance(v, tuple) and len(v) == 2 and _address(memory, v[0])
                                and _payload(v[1], unused))
                        else:
                            key = stages.send(port, "before", key, lambda v: _address(memory, v))
                            payload = unused
                        bank, value, present = _advance(memory, bank, opcode, key, payload, stages, pc)
                        entry = Entry(key, value, present)
                        entry = stages.send(port, "after", entry,
                                            (lambda v: _entry(v, entry)) if op == "read" else None,
                                            {"bank": bank, "key": key, "payload": payload})
                else:
                    key = address(args[0])
                    payload = bindings[args[1]] if op == "write" else unused
                    bank, value, present = memory.advance(bank, opcode, key, payload)
                    if op == "read":
                        entry = Entry(key, value, present)
                if op == "read":
                    bindings[args[1]] = entry
            elif op in ("value", "bind", "emit"):
                source = bindings[args[0]]
                if stages:
                    is_payload = lambda v: _payload(v, unused)
                    is_entry = lambda v: _entry(v, source)
                    value = stages.call(pc, op, state, source,
                                        (lambda e: e.value) if op == "value" else _identity,
                                        before=is_payload if op == "bind" else is_entry,
                                        after=is_entry if op == "emit" else is_payload, instruction=desc)
                else:
                    value = source.value if op == "value" else source
                if op == "emit":
                    outputs.append(value)
                else:
                    bindings[args[1]] = value
            else:
                raise ValueError(f"Unknown memory instruction: {instruction}")

    run(instructions)
    return bank, outputs


def _with_children(module, **children):
    """Make a module view with its own child table, sharing the frozen weights."""
    view = copy(module)
    view._modules = {**module._modules, **children}
    return view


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
    stages = None
    if _observing():
        from .engine import Engine

        engine = Engine(checkpoint, configure_threads=False)
        # Give the router the same prefix as its standalone loader. The
        # handler borrows the complete model and both views share parameters.
        body = _with_children(engine.body, layers=engine.body.layers[:LatentMemory.layer + 1])
        router = _with_children(engine.model, model=body)
        memory = LatentMemory.__new__(LatentMemory)
        memory._bind(router, engine.tok, depth)
        stages = _Stages("qwen.memory", data, model=engine.model, engine=engine)
    else:
        memory = LatentMemory(checkpoint, depth)
    bank = torch.load(load_path, weights_only=True, map_location="cpu") if load_path else memory.empty_bank()
    for pc, (key, symbol) in enumerate(deliveries):
        if stages:
            with stages.open(pc, "put", {"bank": bank}, {"op": "put", "key": key, "symbol": symbol}) as port:
                stages.send(port, "before", (key, symbol))
                payload = stages.call(pc, "encode", {"key": key}, symbol, memory.encode,
                                      after=lambda v: _payload(v, memory.empty[:-1]))
                bank, value, present = _advance(memory, bank, "B", key, payload, stages, pc)
                stages.send(port, "after", Entry(key, value, present), details={"bank": bank})
        else:
            bank, _, _ = memory.advance(bank, "B", key, memory.encode(symbol))
    bank, entries = execute(memory, bank, data[collection], plan["instructions"], _stages=stages)
    result = []
    for pc, entry in enumerate(entries):
        if stages:
            symbol = stages.call(pc, "decode", {"bank": bank, "entry": entry}, entry.value, memory.decode,
                                 after=lambda v: isinstance(v, str))
        else:
            symbol = memory.decode(entry.value)
        result.append(dict(key=entry.key, value=symbol, present=entry.present))
    if save_path:
        save_bank(bank, save_path)
    return result
