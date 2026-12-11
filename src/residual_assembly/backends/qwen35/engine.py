"""Local frozen Qwen engine for compiled plans."""

import os

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


def model_dtype(precision, device):
    if precision not in ("bf16", "fp16"):
        raise ValueError(f"Unknown Qwen precision: {precision!r}")
    if precision == "fp16" and device != "cuda":
        raise ValueError("The FP16 composition binding requires CUDA")
    return torch.float16 if precision == "fp16" else torch.bfloat16


class Engine:
    """Expose the frozen transformer body and vocabulary projection to runtime hooks."""

    def __init__(self, checkpoint, *, configure_threads=True, device="cpu", precision="bf16"):
        dtype = model_dtype(precision, device)
        if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Unavailable Qwen device: {device!r}")
        if configure_threads:
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
        self.tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model, info = Qwen3_5ForCausalLM.from_pretrained(
            checkpoint,
            dtype=dtype,
            local_files_only=True,
            attn_implementation="eager",
            output_loading_info=True,
        )
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError("Checkpoint has missing or mismatched Qwen weights")
        if device == "cuda":
            self.model.to(device)
        self.model.eval().requires_grad_(False)
        self.body = self.model.model
        self.head = self.model.get_output_embeddings()

    def encode(self, text):
        """Tokenize literal program input without adding special tokens."""
        return self.tok.encode(text, add_special_tokens=False)

    def read(self, ids, positions=-1):
        """Return float32 vocabulary logits at selected positions of each input row."""
        hidden = self.body(input_ids=torch.tensor(ids, device=self.head.weight.device), use_cache=False).last_hidden_state
        return self.head(hidden[:, positions]).float()
