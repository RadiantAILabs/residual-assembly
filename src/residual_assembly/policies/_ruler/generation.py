"""CUDA sampled decoding from the deployed RULER runner."""
import os
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, TopKLogitsWarper, TopPLogitsWarper

class Engine:
    def __init__(self, path, device, chunk=512, profile="base"):
        self.profile = profile
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model, info = Qwen3_5ForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa",
            output_loading_info=True,
        )
        if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
            raise ValueError("incomplete language checkpoint")
        self.model.eval().requires_grad_(False).to(device)
        self.device = device
        self.chunk = chunk


@torch.inference_mode()
def generate(engine, ids, seed, eos_ids):
    limit, temperature, top_p, penalty = 512, 0.7, 0.8, 1.5
    if len(ids) + limit > engine.model.config.max_position_embeddings:
        raise ValueError("Input plus decoding limit exceeds checkpoint context")
    generator = torch.Generator(device='cuda').manual_seed(seed)
    eos = engine.model.config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    if engine.tok.eos_token_id in eos_ids:
        eos.add(engine.tok.eos_token_id)
    if eos != set(eos_ids):
        raise ValueError("Checkpoint EOS differs from the requested decoder")
    data = torch.tensor([ids], device='cuda')
    cache = None
    for chunk in data.split(1024, dim=1):
        out = engine.model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    seen = torch.zeros_like(out.logits[:, -1], dtype=torch.bool)
    keep_k = TopKLogitsWarper(20)
    keep_p = TopPLogitsWarper(top_p)
    tokens = []
    for step in range(limit):
        logits = out.logits[:, -1].float()
        if penalty:
            logits = logits - penalty * seen
        logits = keep_p(data, keep_k(data, logits / temperature))
        next_id = torch.multinomial(logits.softmax(-1), 1, generator=generator)
        value = next_id.item()
        tokens.append(value)
        if value in eos or step + 1 == limit:
            break
        seen[0, value] = True
        out = engine.model(input_ids=next_id, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    return tokens
