"""LiveCodeBench specialization of the original score_panel.predict loop."""
import torch
from time import monotonic
from transformers import TopKLogitsWarper, TopPLogitsWarper
from .render import render
from residual_assembly.policies.livecode_source import digest, final_text, need

@torch.inference_mode()
def draw(engine,row,seed):
    prompt,thinking = render(engine.tok,row,"posttrained")
    ids=engine.tok.encode(prompt,add_special_tokens=False)
    limit,temperature,top_p,penalty=32768,0.6,0.95,0.0
    need(len(ids)+limit <= engine.model.config.max_position_embeddings,"context limit")
    generator=torch.Generator(device=engine.device).manual_seed(seed)
    eos = engine.model.config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    if engine.tok.eos_token_id is not None:
        eos.add(engine.tok.eos_token_id)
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
    answer, channel = final_text(decoded, thinking)
    return dict(prediction=answer,raw_generation=raw,token_ids=tokens,input_tokens=len(ids),
                input_ids_sha256=digest(ids),answer_channel=channel,seed=seed,temperature=temperature,
                top_p=top_p,top_k=20,elapsed_seconds=monotonic()-started)
