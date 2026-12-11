"""Frozen semantic_v5 role readout. All reductions use the original checkpoint rows."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from .ground import SKIP, tokenize
from .scope import PAREN

PROTOTYPES = {
    "status": ("authorization", "approval", "license", "permission", "consent",
               "clearance", "permit", "decision", "authorized", "unresolved",
               "signed", "final signoff", "conditional approval", "awaiting a decision",
               "permission issued", "authorisation status", "whether cleared", "go ahead"),
    "weekday": ("weekday", "day", "week", "calendar", "next hearing", "review date",
                "meeting date", "which day", "appointment", "scheduled", "when reconvening",
                "meeting schedule", "return date", "follow-up meeting", "Monday", "review session"),
}
ROLES = tuple(PROTOTYPES)
@lru_cache(maxsize=1)
def model_dir():
    return Path(os.environ["QWEN_MODEL"])


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(model_dir() / "tokenizer.json"))


@lru_cache(maxsize=1)
def embedding():
    name = "model.language_model.embed_tokens.weight"
    index = json.loads((model_dir() / "model.safetensors.index.json").read_bytes())
    file = safe_open(model_dir() / index["weight_map"][name], framework="pt", device="cpu")
    return file, file.get_slice(name)


@lru_cache(maxsize=8192)
def row(index):
    return embedding()[1][index:index+1][0].float()


@lru_cache(maxsize=8192)
def word_vector(word):
    ids = tokenizer().encode(" " + word, add_special_tokens=False).ids
    return torch.nn.functional.normalize(torch.stack([row(i) for i in ids]).mean(0), dim=0).numpy()


def unit(vec):
    return vec / max(np.linalg.norm(vec), 1e-8)


@lru_cache(maxsize=8192)
def vector(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return unit(np.mean([word_vector(w) for w in words], axis=0))


@lru_cache(maxsize=1)
def basis():
    return {r: np.stack([vector(w) for w in words]) for r, words in PROTOTYPES.items()}


@lru_cache(maxsize=8192)
def scores(words):
    pooled = unit(np.mean([vector(w) for w in words], axis=0))
    raw = {role: float(np.max(table @ pooled)) for role, table in basis().items()}
    return {r: raw[r] - .68 * raw[ROLES[1-i]] for i,r in enumerate(ROLES)}


def argument_sites(question, span, block, subject_spans):
    """Score only windows wholly inside one licensed argument."""
    ignored = [*subject_spans, *(m.span() for m in PAREN.finditer(question, *span))]
    # A bare 'when' can itself be the head of an interrogative argument.
    skip = SKIP - {"when"}
    sites = []
    tokens = tokenize(question, [span])
    for i, (word, start, end, _) in enumerate(tokens):
        if word in skip:
            continue
        words = []
        for other, a, b, _ in tokens[i:i+4]:
            if any(a < hi and lo < b for lo,hi in ignored):
                break
            if other in skip:
                continue
            words.append(other)
            sites.append(dict(chars=[start,b], text=question[start:b], block=block,
                              scores=scores(tuple(words))))
    return sites


def label_arguments(question, layout, active, subject_spans):
    slots = []
    for a,b in layout["arguments"]:
        block = next(i for i,(lo,hi) in enumerate(active) if lo <= a and b <= hi)
        sites = argument_sites(question, (a,b), block, subject_spans)
        if not sites:
            return [], []
        slots.append(sites)
    # An initial temporal interrogative explicitly asks for a time value.
    # When both slots have the same type evidence it cannot resolve their order.
    time_questions = [bool(re.match(r"(?:(?:and|then|tell (?:me|us)|say)\s+)*when\b",
                                    question[a:b].strip(), re.I)) for a,b in layout["arguments"]]
    orders = []
    for roles in (ROLES, ROLES[::-1]):
        phrases = [max(sites, key=lambda s: s["scores"][role])
                   for role,sites in zip(roles,slots,strict=True)]
        score = sum(p["scores"][role] for role,p in zip(roles,phrases,strict=True))
        time_match = int(time_questions[roles.index("weekday")])
        orders.append(dict(roles=list(roles), score=score, temporal_interrogative=time_match,
                           original_phrases=phrases))
    orders.sort(key=lambda o: (o["temporal_interrogative"], o["score"]), reverse=True)
    if (orders[0]["temporal_interrogative"],orders[0]["score"]) == (orders[1]["temporal_interrogative"],orders[1]["score"]):
        return [], []
    return slots[0] + slots[1], orders
