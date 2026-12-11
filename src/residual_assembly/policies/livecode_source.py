"""Exact issuer-format handoffs and source addresses. Pure tokenizer operations."""
from dataclasses import dataclass
from itertools import groupby
import math

import hashlib
import itertools
import json

CUT, LIMIT = 30720, 32768

def need(ok, message):
    if not ok:
        raise ValueError(message)


def replay(token_ids, tok):
    prefix = token_ids[:CUT]
    partial = tok.decode(prefix, skip_special_tokens=False)
    trigger = len(prefix)==CUT and all(mark not in partial for mark in ('</think>', '<|im_end|>', '<|endoftext|>'))
    audit = dict(trigger=trigger, prefix_length=len(prefix),
                 prefix_sha256=hashlib.sha256(json.dumps(prefix).encode()).hexdigest())
    if not trigger:
        return audit, None
    reduced = []
    for token, group in itertools.groupby(prefix):
        reduced.extend([token]*min(8, sum(1 for _ in group)))
    draft = tok.decode(reduced[:384],skip_special_tokens=True)+"\n[...]\n"+tok.decode(reduced[-1408:],skip_special_tokens=True)
    return audit, draft

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


WIDTH = 512
STRIDE = 256
CUE = "\n\nWhich earlier reasoning connects the permitted operation to the required result? Recall the governing constraint"
LABEL = "\n\nDraft working notes (may be incomplete):\n"
FINISH = "\n\nFinish the solution now. Return a complete Python program in one fenced code block."
OPEN = "```python\n"
GAP = "\n[...]\n"


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


@dataclass
class Layout:
    ids: list
    ranges: list
    draft_count: int
    offset: int
    spans: list


def layout(tok, prompt, draft):
    user = prompt + LABEL + draft + FINISH
    chat = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)
    start = chat.index(user)
    offset = start + len(prompt) + len(LABEL)
    enc = tok(chat + OPEN, add_special_tokens=False, return_offsets_mapping=True)
    need(enc.input_ids == encode(tok, chat) + encode(tok, OPEN) and len(encode(tok, OPEN)) == 3,
         "historical field opener debit")
    ranges = []
    for a, b in [(start, start + len(prompt)), (offset, offset + len(draft))]:
        indices = [i for i, (l, r) in enumerate(enc.offset_mapping) if l < b and r > a]
        ranges.append([indices[0], indices[-1] + 1])
    return Layout(enc.input_ids, ranges, len(encode(tok, draft)), offset, enc.offset_mapping)


def candidate_layouts(tok, prompt, prefix):
    """Return starts of rankable raw windows; never select by model outputs here."""
    audit, old = replay(prefix, tok)
    need(audit["trigger"] and len(prefix) == CUT, "stalled origin required")
    origin = []
    base = 0
    for _, group in groupby(prefix):
        count = sum(1 for _ in group)
        origin.extend(range(base, base + min(8, count)))
        base += count
    head = tok.decode([prefix[i] for i in origin[:384]], skip_special_tokens=True)
    tail = tok.decode([prefix[i] for i in origin[-1408:]], skip_special_tokens=True)
    need(old == head + GAP + tail, "historical field layout drift")
    control = layout(tok, prompt, old)
    tail_at = control.offset + len(head + GAP)
    interior = [i for i, (l, r) in enumerate(control.spans) if
                l >= tail_at and r <= control.offset + len(old) and r > l]
    eligible = []
    if len(origin) < 1792 or len(interior) < WIDTH:
        return control, None, eligible
    pos = interior[0]
    need(interior[:WIDTH] == list(range(pos, pos + WIDTH)), "noncontiguous draft slot")
    left = control.spans[pos][0] - control.offset
    right = control.spans[pos + WIDTH - 1][1] - control.offset
    first, end = origin[383] + 1, origin[-1408]
    starts = list(range(first, end - WIDTH + 1, STRIDE))
    if starts and starts[-1] != end - WIDTH:
        starts.append(end - WIDTH)
    special = set(tok.all_special_ids)
    for start in starts:
        raw = prefix[start:start + WIDTH]
        if special.intersection(raw):
            continue
        chunk = tok.decode(raw, skip_special_tokens=False)
        if "\ufffd" in chunk or chunk == old[left:right]:
            continue
        replaced = old[:left] + chunk + old[right:]
        new = layout(tok, prompt, replaced)
        if (new.ranges == control.ranges and new.draft_count == control.draft_count
                and len(new.ids) == len(control.ids) and new.ids[:pos] == control.ids[:pos]
                and new.ids[pos + WIDTH:] == control.ids[pos + WIDTH:]
                and new.ids[pos:pos + WIDTH] == raw and new.ids != control.ids):
            eligible.append(start)
    return control, pos, eligible


def choose(starts, masses):
    need(len(starts) == len(masses) and all(math.isfinite(v) and 0 <= v <= 1 for v in masses),
         "invalid measured masses")
    return max(zip(starts, masses), key=lambda m: (m[1], -m[0]))[0] if starts else None


def matched_cap(tok):
    return LIMIT - CUT - len(encode(tok, CUE)) - 1 - 3


def receipt_layout(layout):
    a, b = layout.ranges[1]
    return dict(input_sha256=digest(layout.ids), input_tokens=len(layout.ids), ranges=layout.ranges,
                draft_ids_sha256=digest(layout.ids[a:b]), draft_context_tokens=b-a,
                standalone_draft_tokens=layout.draft_count)


def final_text(decoded, thinking):
    if not thinking:
        return decoded, "final"
    if "</think>" not in decoded:
        return "", "reasoning_incomplete"
    return decoded.split("</think>",1)[1].lstrip(), "final"
