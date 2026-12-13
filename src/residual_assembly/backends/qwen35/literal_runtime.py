"""Generate a line from ordered source spans using the frozen two-layer writer."""

import hashlib
import json
import re
from contextlib import ExitStack, nullcontext
from importlib.resources import files
from unittest.mock import patch

from ...compiler import literal_plan
from .transfer_runtime import run_request

# Each fixed demonstration belongs to the prompt, before the caller's data.
PROMPTS = {
    "pair_swap": (
        "Group the input words into adjacent pairs from left to right. Swap the two words in each pair. "
        "Keep the pairs in their original order. Give only the resulting words on one line, separated by spaces.",
        ("map box mud pig bed toy sun hen", "box map pig mud toy bed hen sun"),
        ("log cat fan cow pen log hat car", "cat log cow fan log pen car hat"),
    ),
    "deinterleave": (
        "The input alternates words from two lists. Write the words in odd positions first, "
        "then the words in even positions. Count from 1 and keep the original order within each list. "
        "Give only the resulting words on one line, separated by spaces.",
        ("cat log bag pig cup fan", "cat bag cup log pig fan"),
        ("pen bus fox toy cow sun bat hat", "pen fox cow bat bus toy sun hat"),
    ),
    "mixed_reversal": (
        "Write all the words in reverse order. Skip the numbers. Give only the answer.",
        ("red 9 fig 8 sky", "sky fig red"),
        ("blue 14 6 tan 27", "tan blue"),
    ),
}


def bind(tokenizer, order, data):
    """Map data-relative word intervals to absolute positions in the actual model input."""
    if not re.fullmatch(r"(?:[a-z]+|[0-9]+)(?: (?:[a-z]+|[0-9]+))*", data):
        raise ValueError("Expected lowercase ASCII words or unsigned digits separated by single spaces")
    if order != "mixed_reversal" and any(c.isdigit() for c in data):
        raise ValueError("Digit records are supported only in mixed reversal")
    spans = [m.span() for m in re.finditer("[a-z]+", data)]
    if not spans:
        raise ValueError("Expected at least one word")
    n = len(spans)
    if order == "pair_swap":
        if n % 2:
            raise ValueError("Pair swap requires an even number of words")
        indices = [i ^ 1 for i in range(n)]
    elif order == "deinterleave":
        indices = [*range(0, n, 2), *range(1, n, 2)]
    elif order == "mixed_reversal":
        indices = reversed(range(n))
    else:
        raise ValueError(f"Unknown literal order: {order}")

    instruction, *demos = PROMPTS[order]
    stem = "\n\n".join([instruction, *(f"Input: {x}\nOutput: {y}" for x, y in demos), "Input:"])
    prefix = stem + " "
    prompt = prefix + data + "\nOutput:"
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    words = []
    for a, b in spans:
        positions = [i for i, (s, e) in enumerate(encoded.offset_mapping)
                     if e > len(prefix) + a and s < len(prefix) + b]
        if not positions or positions != list(range(positions[0], positions[-1] + 1)):
            raise ValueError("Word does not map to a contiguous token span")
        words.append({"chars": [a, b], "positions": positions})
    schedule = [p for i in indices for p in words[i]["positions"]]
    stem_ids = tokenizer.encode(stem, add_special_tokens=False)
    if encoded.input_ids[:len(stem_ids)] != stem_ids or min(schedule) < len(stem_ids):
        raise ValueError("Prompt stem and data do not tokenize independently")
    return dict(prompt=prompt, input_ids=encoded.input_ids, data_start=len(prefix),
                stem_length=len(stem_ids), words=words, source_schedule=schedule)


def generate(engine, writer, bound, *, sites=None):
    """Use an already bound source map as the caller's request."""
    return run_request("qwen.generate", engine, {}, bound,
                       lambda value, stages: _generate(engine, writer, value, stages), sites=sites)


class _FittedRead:
    """Send each actual fitted head mixture before Qwen gates and projects it."""

    def __init__(self, engine, writer, stages, step, position):
        self.engine = engine
        self.writer = writer
        self.stages = stages
        self.step = step
        self.position = position
        self.sites = writer.sites
        modules = [engine.body.layers[i].self_attn for i in self.sites]
        self.original_configs = [(module, module.config) for module in modules]

    def gates(self, engine, hooks, lanes):
        self.gate_hooks = hooks.enter_context(ExitStack())
        self.lanes = lanes
        self.writer.gates(engine, self.gate_hooks, lanes)

    def mix(self, layer, mixture, values, source, groups):
        fitted = self.writer.mix(layer, mixture, values, source, groups)
        # The fitted backend expects a private literal_mix kwarg. A native
        # forward inside the callback uses the original modules and gates.
        self.gate_hooks.close()
        with ExitStack() as native:
            for module, config in self.original_configs:
                native.enter_context(patch.object(module, "config", config))
            fitted = self.stages.tensor("read", self.step, fitted, block=layer, position=self.position,
                                        native=mixture, values=values, source=source)
        self.writer.gates(self.engine, self.gate_hooks, self.lanes)
        return fitted


def _generate(engine, writer, bound, stages):
    """Run the single-list cached prefill and feed back each full-vocabulary greedy decision."""
    import torch
    from .literal_attention import addressed

    eos = set()
    for config in (engine.tok, engine.model.config, engine.model.generation_config):
        ids = getattr(config, "eos_token_id", None)
        if ids is not None:
            eos.update([ids] if isinstance(ids, int) else ids)

    schedule = bound["source_schedule"]
    if stages:
        stages.artifacts.update(bound=bound, writer=writer)
        eligible = set(schedule)
        schedule = stages.send("source_schedule", -1, schedule, accepts=lambda s: isinstance(s, list)
                               and all(type(p) is int and p in eligible for p in s))
        bound = dict(bound, source_schedule=schedule)
        stages.artifacts["source_schedule"] = schedule
    cap = max(literal_plan.MIN_CAP, len(schedule) + literal_plan.SLACK)
    tokens, steps = [], []
    if stages:
        stages.artifacts["emitted"] = tokens
    stem_length = bound["stem_length"]
    prompt_ids = torch.tensor([bound["input_ids"]])
    # The frozen single-list runner prefills the fixed stem separately, before any edit.
    cache = engine.body(input_ids=prompt_ids[:, :stem_length], use_cache=True).past_key_values
    ids = prompt_ids[:, stem_length:]
    for step in range(cap):
        position = schedule[step] if step < len(schedule) else None
        if stages:
            if position is None:
                stages.send("release", step, None, cache=cache)
            else:
                position = stages.send("address", step, position, accepts=lambda p: type(p) is int and p in eligible,
                                       cache=cache)
        read_sites = []
        if position is None:
            read = nullcontext({})
        else:
            fitted = _FittedRead(engine, writer, stages, step, position) if stages else writer
            read = addressed(engine, fitted, position, observations=read_sites)
        with read as controls:
            out = engine.body(input_ids=ids, past_key_values=cache, use_cache=True, **controls)
        cache = out.past_key_values
        state = out.last_hidden_state[:, -1]
        if stages:
            state = stages.tensor("writer", step, state, position=position, cache=cache)
        logits = engine.head(state).float()
        winner = logits.argmax(-1)
        model_winner = int(winner.item())
        token = model_winner
        if stages:
            effective = stages.emit(step, token, logits, input_ids=ids, position=position, cache=cache)
            if effective != token:
                winner = winner.new_tensor([effective])
                token = effective
        tokens.append(token)
        # Observe the addressed token and its scores only after decoding.
        best = logits[0].topk(2).values
        trace = dict(source_token_position=position, read_sites=read_sites, model_winner=model_winner,
                     emitted=token, top_margin=float(best[0] - best[1]))
        if step:
            trace["input_feedback"] = ids[0].tolist()
        if position is not None:
            source = bound["input_ids"][position]
            trace.update(source_token=source, source_rank=1 + int((logits[0] > logits[0, source]).sum()),
                         source_minus_winner=float(logits[0, source] - logits[0, token]))
        steps.append(trace)
        text = engine.tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if token in eos:
            stop = "EOS"
            line = engine.tok.decode(tokens[:-1], clean_up_tokenization_spaces=False)
            break
        if "\n" in text:
            stop = "LF"
            line = text.partition("\n")[0]
            break
        ids = winner[:, None]
    else:
        stop = "cap"
        line = text
    return dict(**bound, tokens=tokens, steps=steps, text=text, line=line, stop=stop,
                cap=cap, body_forwards=1 + len(tokens))


def live_literal(config, model, data, *, sites=None):
    import torch
    from .engine import Engine
    from .operators.writes import GatedWriter

    payload = (files("residual_assembly") / "assets" / literal_plan.BANK).read_bytes()
    if hashlib.sha256(payload).hexdigest() != literal_plan.BANK_SHA256:
        raise ValueError("SHA-256 mismatch for fitted literal writer")
    with torch.inference_mode():
        writer = GatedWriter(json.loads(payload)["controls"]).eval().requires_grad_(False)
        engine = Engine(model)

        def run(text, stages):
            bound = bind(engine.tok, config["literal_order"], text)
            return _generate(engine, writer, bound, stages)

        return run_request("qwen.generate", engine, config, data, run,
                           accepts=lambda v: isinstance(v, str), sites=sites)
