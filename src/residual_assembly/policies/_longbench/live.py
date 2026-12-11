"""Offline Qwen calls for the original CPU writer/game ports and CUDA native sampler."""
from functools import lru_cache
import hashlib

from .checkpoint import MATRIX
from .support import checkpoint, label_ids, need, tokenizer, verify_assets


@lru_cache(maxsize=1)
def cpu_engine(path):
    import torch
    from residual_assembly.backends.qwen35.engine import Engine
    verify_assets(path, True)
    engine = Engine(path)
    head = engine.head
    need(head.bias is None and head.weight.dtype == torch.bfloat16 and
         head.weight.device.type == "cpu" and head.weight.is_contiguous() and
         head.weight.data_ptr() == engine.model.get_input_embeddings().weight.data_ptr() and
         list(head.weight.shape) == [248320, 2560], "expected original BF16 posttrained tied head")
    matrix = head.weight.detach().view(torch.uint8).numpy()
    need(hashlib.sha256(memoryview(matrix).cast("B")).hexdigest() == MATRIX, "trained head hash mismatch")
    return engine


def writer_scores(prompt):
    import torch
    engine = cpu_engine(checkpoint())
    ids = engine.encode(prompt)
    labels = label_ids(prompt, ids)
    with torch.inference_mode():
        return engine.read([ids])[0, labels].tolist()


def search_reader():
    from residual_assembly.backends.qwen35.search_native import NativeSearch
    return NativeSearch(cpu_engine(checkpoint()))


@lru_cache(maxsize=1)
def _records(path):
    from residual_assembly.backends.qwen35.record_runtime import RecordMachine
    return RecordMachine(cpu_engine(path))


def record_machine():
    return _records(checkpoint())


@lru_cache(maxsize=1)
def _native_model(path):
    import torch
    from transformers import Qwen3_5ForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError("LongBench full-context native sampling requires CUDA or a bound native observation")
    verify_assets(path, True)
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", output_loading_info=True)
    need(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")),
         "incomplete language checkpoint")
    return model.eval().requires_grad_(False).to("cuda")


def native_sample(raw, identity):
    import torch
    from transformers import TopKLogitsWarper, TopPLogitsWarper
    model = _native_model(checkpoint())
    tok = tokenizer()
    rendered = tok.apply_chat_template([{"role": "user", "content": raw}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
    ids = tok.encode(rendered, add_special_tokens=False)
    limit = 32768
    need(len(ids) + limit <= model.config.max_position_embeddings, "native input plus budget exceeds context")
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], "big")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    eos = model.config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    data = torch.tensor([ids], device="cuda")
    cache = None
    with torch.inference_mode():
        for chunk in data.split(1024, dim=1):
            out = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        seen = torch.zeros_like(out.logits[:, -1], dtype=torch.bool)
        keep_k, keep_p = TopKLogitsWarper(20), TopPLogitsWarper(0.95)
        tokens = []
        for step in range(limit):
            logits = out.logits[:, -1].float() - 1.5 * seen
            logits = keep_p(data, keep_k(data, logits / 1.0))
            next_id = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            value = next_id.item()
            tokens.append(value)
            if value in eos or step + 1 == limit:
                break
            seen[0, value] = True
            out = model(input_ids=next_id, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
    decoded = tok.decode(tokens[:-1] if tokens[-1] in eos else tokens, skip_special_tokens=False)
    return decoded.split("</think>", 1)[1].lstrip() if "</think>" in decoded else ""
