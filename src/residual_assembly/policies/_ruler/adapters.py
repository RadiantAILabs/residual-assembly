"""Stage providers return generated IDs or actual instrumented Qwen observations."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

from .checkpoint import verify
from .fwe import require
from .requests import canonical, digest

_provider = ContextVar("ruler_stage_provider", default=None)


@contextmanager
def using_provider(provider):
    """Install a lower-level provider for one execution context."""
    token = _provider.set(provider)
    try:
        yield
    finally:
        _provider.reset(token)


def get_provider():
    if (provider := _provider.get()) is not None:
        return provider
    from residual_assembly.runtime.policy import model_path
    checkpoint = model_path()
    if not checkpoint:
        raise RuntimeError("RULER requires --model or QWEN_MODEL for a live Qwen stage")
    return live_provider(Path(checkpoint).resolve())


def load_tokenizer(checkpoint):
    from transformers import AutoTokenizer
    verify(checkpoint, tokenizer_only=True)
    return AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)


def encode_request(tokenizer, request):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": request["user"]},
         {"role": "assistant", "content": request["prefix"]}],
        tokenize=False, enable_thinking=False, continue_final_message=True)
    if request["kind"] == "native":
        return prompt, tokenizer.encode(prompt, add_special_tokens=False), []
    begin = prompt.index(request["user"].rstrip())
    encoded = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    ranges = []
    for a, b in request["spans"]:
        positions = [j for j, (x, y) in enumerate(encoded.offset_mapping)
                     if x < b + begin and y > a + begin]
        require(bool(positions), "Empty top-eight passage")
        ranges.append([positions[0], positions[-1] + 1])
    return prompt, encoded.input_ids, ranges


def copy_config():
    from residual_assembly.language import expand_functions
    from .posttrained_plan import EXPERIMENT, build_experiment, parse
    lines = [s.strip() for s in Path(__file__).with_name("posttrained-copy.tq").read_text().splitlines()
             if s.strip()]
    ops = lines[:1] + expand_functions(lines[1:])
    require(ops[:2] == ["TARDIS 0.4", "TARGET " + EXPERIMENT], "Wrong copy source target")
    config = parse(ops[:1] + ops[2:]) | {"target": EXPERIMENT}
    build_experiment(config)
    return config


@lru_cache(maxsize=1)
def live_provider(checkpoint):
    return LiveQwen(checkpoint)


class LiveQwen:
    def __init__(self, checkpoint):
        self.checkpoint = Path(checkpoint)
        self.tokenizer = load_tokenizer(self.checkpoint)
        self.engine = None
        self.machine = None
        self.lock = RLock()

    def tokens(self, request, prompt, ids, ranges):
        import torch
        from .addressed_attention import prefer_passages
        from .generation import Engine, generate
        from .reader import FirstDecision
        if not torch.cuda.is_available():
            raise RuntimeError("Historical RULER native/top-eight sampling requires CUDA")
        with self.lock:
            if self.engine is None:
                verify(self.checkpoint)
                self.engine = Engine(self.checkpoint, "cuda", profile="posttrained")
            model = self.engine.model
            if request["kind"] == "top8":
                model = FirstDecision(model, len(ids), ranges, prefer_passages)
            tokens = generate(SimpleNamespace(tok=self.tokenizer, model=model), ids, request["seed"], request["eos_ids"])
            if request["kind"] == "top8":
                require(model.fires == 1, "Top-eight first decision hook count")
            return tokens

    def observe_copy(self, ticket, spec):
        from .machine import load_machine
        from .physical import measure
        with self.lock:
            if self.machine is None:
                self.machine = load_machine(copy_config(), self.checkpoint)
            return measure(self.machine, spec, ticket["anchor"])

    def disk_row(self, token):
        from .physical import disk_row
        return disk_row(self.checkpoint, token)


def supplied_raw(request, tape):
    # This optional interface consumes caller-provided output from a single generation stage.
    # It is distinct from authenticated historical token replay.
    require(set(tape) == {"request_sha256", "raw_generation", "stop", "terminal_id"}
            and isinstance(tape["raw_generation"], str), "Invalid raw generation record")
    operand = {k: v for k, v in request.items() if k != "sample"}
    require(tape["request_sha256"] == digest(canonical(operand)), "Foreign raw generation record")
    text, terminal = tape["raw_generation"], tape["terminal_id"]
    if tape["stop"] == "length" and terminal is None:
        return text
    require(tape["stop"] == "eos" and type(terminal) is int and terminal in request["eos_ids"],
            "Invalid raw generation terminal")
    suffix = {248044: "<|endoftext|>", 248046: "<|im_end|>"}[terminal]
    require(text.endswith(suffix), "Raw generation is missing its terminal spelling")
    return text[:-len(suffix)]


def sample(request):
    tape = request.get("sample")
    if isinstance(tape, dict) and "raw_generation" in tape:
        return supplied_raw(request, tape)
    provider = get_provider()
    tok = provider.tokenizer
    prompt, ids, ranges = encode_request(tok, request)
    if "sample" in request:
        tape = request["sample"]
        binding = dict(stage=request["kind"], row_sha256=request["row_sha256"],
                       prompt_sha256=digest(prompt), input_ids_sha256=digest(canonical(ids)),
                       seed=request["seed"], ranges=ranges)
        if not isinstance(tape, dict) or set(tape) != binding.keys() | {"token_ids"} or any(
                tape[k] != value for k, value in binding.items()):
            raise ValueError("Explicit generation tape does not bind this row, seed and model input")
        tokens = tape["token_ids"]
    else:
        tokens = provider.tokens(request, prompt, ids, ranges)
    # Deployed score-panel.py includes both the model EOS and tokenizer EOS.
    eos = request["eos_ids"]
    require(type(tokens) is list and 1 <= len(tokens) <= 512
            and all(type(t) is int and 0 <= t < 248320 for t in tokens)
            and not any(t in eos for t in tokens[:-1])
            and (tokens[-1] in eos or len(tokens) == 512), "Invalid generated token tape")
    return tok.decode(tokens[:-1] if tokens[-1] in eos else tokens, skip_special_tokens=False)


def copy_observation(ticket):
    from .layout import board_layout, source_register
    provider = get_provider()
    from .physical import replay
    tok = provider.tokenizer.backend_tokenizer
    board = board_layout(ticket["case"], tok)
    register = source_register(ticket["case"], ticket["source"].encode(), board, ticket["card"], tok)
    start, end = register["table_tokens"]
    spec = dict(board=board["table"], input=board["input_ids"], span=[start, end],
                ordinal=ticket["ordinal"], ids=board["input_ids"][start:end] + [board["newline_id"]],
                text=" " + ticket["card"]["word"] + "\n")
    require(spec["board"] == ticket["board"] and board["anchor"] == ticket["anchor"],
            "Detached copy table")
    observed = provider.observe_copy(ticket, spec)
    endpoint = replay(spec, observed, tok, provider.disk_row, ticket["anchor"])
    return dict(text=endpoint["text"], passed=endpoint["passed"], ids=endpoint["ids"],
                stop=endpoint["stop"], ordinal=ticket["ordinal"], input_sha256=observed["board_sha256"],
                projections=[step["projection_bf16_sha256"] for step in endpoint["steps"]])


def read_stage(request):
    if request["kind"] == "copy":
        return copy_observation(request)
    return {"text": sample(request)}
