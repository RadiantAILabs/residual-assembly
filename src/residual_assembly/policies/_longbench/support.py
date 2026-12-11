"""Pinned offline assets and execution-scoped lower-level observations."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from residual_assembly.runtime.policy import model_path
from .checkpoint import FILES, REVISION

PROGRAMS = Path(__file__).with_name("programs")
observations = ContextVar("longbench_observations", default=None)


@contextmanager
def using_observations(provider):
    token = observations.set(provider)
    try:
        yield
    finally:
        observations.reset(token)


def need(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint():
    path = model_path()
    if not path:
        raise RuntimeError("LongBench requires the pinned posttrained checkpoint via --model or QWEN_MODEL")
    return Path(path).resolve()


@lru_cache(maxsize=4)
def verify_assets(path, weights):
    need((path / "REVISION").read_text().strip() == REVISION, "LongBench checkpoint revision mismatch")
    for name, digest in FILES.items():
        if weights or not name.endswith(".safetensors"):
            need(file_hash(path / name) == digest, f"LongBench checkpoint hash mismatch for {name}")


@lru_cache(maxsize=2)
def _tokenizer(path):
    from transformers import AutoTokenizer
    verify_assets(path, False)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    need(tok.is_fast, "exact offset tokenizer required")
    return tok


def tokenizer():
    return _tokenizer(checkpoint())


def label_ids(raw, ids):
    from residual_assembly.backends.qwen35.search_prompts import label_token
    class Codec:
        tok = tokenizer()
        def encode(self, text):
            return self.tok.encode(text, add_special_tokens=False)
    labels = [label_token(Codec(), raw, ids, k) for k in "ABCD"]
    need(labels == [32, 33, 34, 35], "wrong A-D writer token boundary")
    return labels


@lru_cache(maxsize=None)
def plan(name):
    from residual_assembly.compiler import compile_program
    return compile_program(PROGRAMS / (name + ".ra"))


def steps():
    return plan("writer")["search_steps"]


def stage(name, **inputs):
    from residual_assembly.runtime.policy import execute
    return execute(plan(name), inputs, model_path())["value"]
