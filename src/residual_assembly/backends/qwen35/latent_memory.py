"""External tensor memory addressed with frozen Qwen3.5 attention."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from threading import get_ident

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Keep the CLI usable when invoked by file path from a source checkout.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from residual_assembly.backends.qwen35.memory_port import (
    apply_routed_memory,
    validate_memory_inputs,
)
from residual_assembly.language.operators.memory import MemoryOperation


QWEN_MEMORY_OPCODES = {
    "A": MemoryOperation.READ,
    "B": MemoryOperation.WRITE,
    "C": MemoryOperation.CLEAR,
}


class LatentMemory:
    """Route A/B/C (read/write/clear) to a slot in a caller-owned tensor.

    The Qwen head selects one opcode and one address digit at a time. Each
    external row contains a payload of model width followed by a presence bit.
    """

    opcodes = tuple(QWEN_MEMORY_OPCODES)
    registers = ("D", "I", "J", "K", "M")
    layer = 19
    head = 12

    def __init__(self, checkpoint, depth=1):
        if not isinstance(depth, int) or depth < 1:
            raise ValueError("Address depth must be a positive integer")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager"
        ).eval().requires_grad_(False)
        self._bind(model, tokenizer, depth)
        # Only the standalone loader owns its layers and can release the unused suffix.
        model.model.layers = model.model.layers[: self.layer + 1]

    @classmethod
    def from_engine(cls, engine):
        """Borrow a frozen search Engine for single-digit memory on its existing CPU weights."""
        model = engine.model
        if (model.training or any(p.requires_grad for p in model.parameters())
                or model.get_input_embeddings().weight.device.type != "cpu"
                or engine.body.config._attn_implementation != "eager"):
            raise ValueError("Shared Qwen memory requires a frozen eager CPU engine")
        memory = cls.__new__(cls)
        memory._bind(model, engine.tok, depth=1)
        return memory

    def _bind(self, model, tokenizer, depth):
        self.model, self.tokenizer = model, tokenizer
        self.depth = depth
        self.capacity = len(self.registers) ** depth
        config = self.model.config.get_text_config()
        architecture = (config.model_type, config.hidden_size, config.num_attention_heads)
        if architecture != ("qwen3_5_text", 2560, 16):
            raise ValueError("The validated backend requires the 2560-wide, 16-head Qwen3.5 text model")
        if config.layer_types[self.layer] != "full_attention":
            raise ValueError("Expected a full attention layer at block 19")
        self.embedding = self.model.get_input_embeddings()
        self.output = self.model.get_output_embeddings()
        self.width = config.hidden_size
        alphabet = self.opcodes + self.registers + (":", "0", "1", "\n")
        self.ids = {symbol: self.token_id(symbol) for symbol in alphabet}
        self.empty = torch.cat((self.encode("-"), torch.zeros(1)))

    def token_id(self, symbol):
        ids = self.tokenizer.encode(symbol, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected one token, received {symbol!r}")
        return ids[0]

    @torch.inference_mode()
    def encode(self, symbol):
        embedding = self.embedding(torch.tensor(self.token_id(symbol)))
        return self.model.model.norm(embedding).float()

    @torch.inference_mode()
    def decode(self, vector):
        logits = self.output(vector.to(self.output.weight.dtype))
        return self.tokenizer.decode([int(logits.argmax())])

    def empty_bank(self):
        return self.empty.repeat(self.capacity, 1)

    @torch.inference_mode()
    def _digit_routes(self, opcode, digit):
        comparisons = [(digit, candidate) for candidate in self.registers]
        comparisons.extend((opcode, candidate) for candidate in self.opcodes)
        rows = []
        for target, candidate in comparisons:
            fields = (candidate, ":", "0", "\n", target, ":", "1", "\n", candidate, ":")
            rows.append([self.ids[symbol] for symbol in fields])
        # At the final candidate (position 8), compare attention to the target
        # separator (5) and default separator (1). A positive margin selects it.
        margins = None
        caller = get_ident()

        def observe(_module, _args, output):
            nonlocal margins
            if get_ident() == caller:
                query = output[1][:, self.head, 8]
                margins = query[:, 5].float() - query[:, 1].float()

        body = self.model.model
        with body.layers[self.layer].self_attn.register_forward_hook(observe):
            body(torch.tensor(rows), use_cache=False, output_attentions=False, output_hidden_states=False)
        if margins is None:
            raise RuntimeError("Qwen memory did not observe attention at block 19")
        routed = (margins > 0).float()
        register_count = len(self.registers)
        return routed[:register_count], routed[register_count:], margins

    @torch.inference_mode()
    def routes(self, opcode, address):
        """Return the slot weights, opcode weights, and attention margins for this request."""
        if (
            opcode not in self.opcodes
            or len(address) != self.depth
            or any(digit not in self.registers for digit in address)
        ):
            raise ValueError("Unrecognized opcode or address")
        address_bus = torch.ones(1)
        margins = []
        for digit in address:
            selected, instruction, margin = self._digit_routes(opcode, digit)
            if int(selected.sum()) != 1 or int(instruction.sum()) != 1:
                raise RuntimeError("Qwen failed to select a single address digit and instruction")
            # Extend the selection for the address prefix by one register digit.
            address_bus = torch.outer(address_bus, selected).flatten()
            margins.append(margin)
        return address_bus, instruction, torch.cat(margins)

    @torch.inference_mode()
    def advance(self, bank, opcode, address, payload):
        """Return (new bank, selected payload, present). All three operations use the same path."""
        validate_memory_inputs(bank, payload, self.capacity, self.width)
        slot, instruction, _ = self.routes(opcode, address)
        return apply_routed_memory(bank, payload, self.empty, slot, instruction)


def save_bank(bank, destination):
    path = Path(destination)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(bank, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--load-bank")
    parser.add_argument("--save-bank")
    args = parser.parse_args()
    memory = LatentMemory(args.checkpoint, depth=args.depth)
    bank = torch.load(args.load_bank, weights_only=True) if args.load_bank else memory.empty_bank()
    for line in sys.stdin:
        event = json.loads(line)
        payload = memory.encode(event.get("payload", "-"))
        bank, value, present = memory.advance(bank, event["op"], event["key"], payload)
        print(json.dumps({"value": memory.decode(value), "present": present}), flush=True)
    if args.save_bank:
        save_bank(bank, args.save_bank)


if __name__ == "__main__":
    main()
