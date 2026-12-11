"""GPQA branch of score-panel.predict (posttrained BF16 SDPA)."""
import hashlib
from time import monotonic


def native_stop_ids(config):
    """Frozen GPQA score-panel.predict uses the model-config EOS vocabulary."""
    eos = config.eos_token_id
    return {eos} if isinstance(eos, int) else set(eos)


def predict(engine, row):
    import torch
    from transformers import TopKLogitsWarper, TopPLogitsWarper
    from prepare import canonical_sha as digest

    thinking = True
    prompt = engine.tok.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = engine.tok.encode(prompt, add_special_tokens=False)
    limit = 32768
    if len(ids) + limit > engine.model.config.max_position_embeddings:
        raise ValueError('input plus decoding limit exceeds checkpoint context')
    temperature, top_p, penalty = 1.0, 0.95, 1.5
    seed = int.from_bytes(hashlib.sha256(row['id'].encode()).digest()[:4], 'big')
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    eos = native_stop_ids(engine.model.config)
    started = monotonic()
    data = torch.tensor([ids], device=engine.device)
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
    raw = engine.tok.decode(tokens, skip_special_tokens=False)
    decoded = engine.tok.decode(tokens[:-1] if tokens[-1] in eos else tokens, skip_special_tokens=False)
    boundary = decoded.partition("</think>")
    answer, channel = (boundary[2].lstrip(), "final") if boundary[1] else ("", "reasoning_incomplete")
    return dict(id=row['id'], benchmark='gpqa_diamond', arm='ordinary', prediction=answer,
                raw_generation=raw, token_ids=tokens, input_tokens=len(ids), input_ids_sha256=digest(ids),
                case_sha256=digest(row), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                history_condition=None,
                assistant_prefix=False,
                stop='eos' if tokens[-1] in eos else 'length',
                answer_channel=channel, reasoning_enabled=thinking, hook=None,
                elapsed_seconds=monotonic()-started, settings=dict(seed=seed, temperature=temperature,
                top_p=top_p, top_k=20, presence_penalty=penalty, max_new_tokens=limit))

