"""Local, pinned post-trained Qwen native sampling and eager search."""
from functools import cached_property, lru_cache
from hashlib import sha256

from .operations import run_search
from .util import require


REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MEMBERS = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def verify_member(path, name):
    h = sha256()
    with (path / name).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    require(h.hexdigest() == MEMBERS[name], f"Qwen checkpoint mismatch for {name}")


@lru_cache(maxsize=1)
def local(path):
    require(path.is_dir(), "Live reader needs a local Qwen3.5-4B checkpoint directory")
    require((path / "REVISION").read_text().strip() == REVISION, "Wrong Qwen checkpoint revision")
    for name in MEMBERS:
        verify_member(path, name)
    return LocalQwen(path)


class LocalQwen:
    def __init__(self, path):
        self.path = path

    @cached_property
    def search_backend(self):
        from residual_assembly.backends.qwen35.engine import Engine
        from residual_assembly.backends.qwen35.search_native import NativeSearch
        return NativeSearch(Engine(self.path))

    def search(self, name, packet):
        import torch
        with torch.inference_mode():
            return run_search(name, packet, self.search_backend)

    def user_read(self, packet, users):
        return self.search("user-span.ra", packet)

    def claim_scores(self, claim, history):
        import torch
        from residual_assembly.backends.qwen35.search_claim import read_claim
        with torch.inference_mode():
            return read_claim(self.search_backend.engine, claim, history)["scores"]

    @cached_property
    def native_model(self):
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM
        require(torch.cuda.is_available(), "Historical native sampling requires CUDA")
        tok = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        model, info = Qwen3_5ForCausalLM.from_pretrained(self.path, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="sdpa", output_loading_info=True)
        require(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")),
                "Incomplete Qwen language checkpoint")
        return tok, model.eval().requires_grad_(False).to("cuda")

    def generate_native(self, prompt, seed):
        import torch
        tok, model = self.native_model
        with torch.inference_mode():
            return _sample(tok, model, prompt, seed)


def _sample(tok, model, prompt, seed):
    # LongMemEval branch of score-panel.predict, including presence penalty and EOS handling.
    import torch
    from transformers import TopKLogitsWarper, TopPLogitsWarper

    rendered = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
    ids = tok.encode(rendered, add_special_tokens=False)
    limit = 32768
    require(len(ids) + limit <= model.config.max_position_embeddings, "Native context window exceeded")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    eos = model.config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    data = torch.tensor([ids], device="cuda")
    cache = None
    for chunk in data.split(1024, dim=1):
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    seen = torch.zeros_like(out.logits[:, -1], dtype=torch.bool)
    keep_k = TopKLogitsWarper(20)
    keep_p = TopPLogitsWarper(0.95)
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
    return tok.decode(tokens[:-1] if tokens[-1] in eos else tokens, skip_special_tokens=False)
