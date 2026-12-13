"""Run a compiled reversal plan."""
from collections import Counter
import json
from importlib.resources import files

from ..backends.qwen35.transfer_runtime import run_request


def live(config, model, words, *, sites=None):
    import torch
    from ..backends.qwen35.engine import Engine

    def valid(value):
        return (isinstance(value, (tuple, list)) and bool(value)
                and all(isinstance(w, str) and w.isalpha() for w in value))

    if not valid(words):
        raise ValueError("Expected one or more single-token alphabetic words")
    bias = json.loads(files("residual_assembly").joinpath("assets/reversal_bias.json").read_text())
    with torch.inference_mode():
        e = Engine(model)
        return run_request("qwen.reversal", e, config, words,
                           lambda value, stages: _generate(config, e, value, bias, stages),
                           accepts=valid, sites=sites)


def _generate(config, e, words, bias, stages):
    from ..backends.qwen35.reversal import Native, choose, padded

    header = "Reverse: red fig sky -> sky fig red\nReverse: one two -> two one\nReverse:"
    start = len(e.encode(header))
    ids = e.encode(header + " " + " ".join(words) + " ->")
    encoded = [e.encode(" " + word) for word in words]
    for word, pieces in zip(words, encoded):
        if len(pieces) != 1:
            raise ValueError(f"Expected a single source token for {word!r}, got {len(pieces)}")
    tokens = [pieces[0] for pieces in encoded]
    if ids[start:start + len(words)] != tokens:
        raise ValueError("Word boundaries must match source tokens")
    emitted = []
    if stages:
        stages.artifacts.update(prompt_ids=ids.copy(), source_ids=tokens, emitted=emitted)
    used = False
    for step in range(len(words) + 1):
        state = Native(e, padded([ids]), Counter())
        logits = state.z[0]
        slot = None
        mute = False
        if step < len(words):
            probabilities = state.probs[0, start:start + len(words)]
            decision = choose(words, probabilities, logits, tokens, e.tok.decode, bias)
            if config["address"] == "external":
                slot = len(words) - 1 - step
            elif config["address"] == "model" and len(decision["peak"]) == 1:
                slot = decision["peak"][0]
            mute = config["suppress"] and not used and decision["suppress"]
            if stages and config["address"] in ("model", "external"):
                slot = stages.send("address", step, slot, accepts=lambda s: s is None or
                                   (type(s) is int and 0 <= s < len(words)),
                                   probabilities=probabilities, decision=decision, logits=logits)
            if stages and config["suppress"] and not used:
                mute = stages.send("suppress", step, mute, accepts=lambda v: type(v) is bool, decision=decision)
        if stages:
            if slot is None:
                if mute:
                    stages.send("release", step, None, logits=logits, mute=True)
                else:
                    logits = stages.tensor("release", step, logits, mute=False)
            else:
                position = start + slot
                value = state.values[0, position]
                effective = stages.tensor("read", step, value, slot=slot, position=position, gate=state.gate[0])
                if effective is not value:
                    state.values = state.values.clone()
                    state.values[0, position] = effective
        if slot is not None or mute:
            position = None if slot is None else start + slot
            edited, norms = state.tail(padded([(0, position, config["scale"], mute)]))
            logits = edited[0]
            if stages:
                logits = stages.tensor("writer", step, logits, slot=slot, mute=mute, norms=norms[0])
        used |= mute
        token = int(logits.argmax())
        if stages:
            token = stages.emit(step, token, logits, slot=slot, mute=mute)
        emitted.append(token)
        ids.append(token)
    return {"tokens": emitted, "text": e.tok.decode(emitted)}
