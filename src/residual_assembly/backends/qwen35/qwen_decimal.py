"""Run a fixed-shape decimal digit operation on frozen Qwen."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Cell:
    """Generate an updated decimal digit and its outgoing carry or borrow bit."""

    def __init__(self, checkpoint):
        self.tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True
        ).eval()

    @torch.inference_mode()
    def emit(self, wire, width):
        """Return exactly `width` greedy token pieces from a fresh expression."""
        ids = self.tok(wire, add_special_tokens=False, return_tensors="pt").input_ids
        pieces = []
        for _ in range(width):
            next_token = self.model(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            pieces.append(self.tok.decode(next_token[0]))
            ids = torch.cat((ids, next_token), dim=1)
        return pieces

    def step(self, digit, direction, carry):
        """Apply + or − with an incoming bit. Return the low digit and the outgoing bit."""
        # Prefixing the digit with 2 keeps the answer two digits wide. For
        # example, 29+1 gives 30; its tens digit then supplies 3-2 = 1.
        high, low = self.emit("2" + digit + direction + carry + "=", 2)
        flag_expression = {"+": high + "-2=", "-": "2-" + high + "="}[direction]
        (outgoing_bit,) = self.emit(flag_expression, 1)
        return low, outgoing_bit
