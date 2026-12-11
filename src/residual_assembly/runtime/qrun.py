"""Run a compiled reversal plan."""
from collections import Counter
import json
from importlib.resources import files


def live(config, model, words):
    import torch
    from ..backends.qwen35.engine import Engine
    from ..backends.qwen35.reversal import B, Native, choose, padded
    if not words or any(not w.isalpha() for w in words):
        raise ValueError("Expected one or more single-token alphabetic words")
    bias = json.loads(files("residual_assembly").joinpath("assets/reversal_bias.json").read_text())
    with torch.inference_mode():
        e = Engine(model)
        header = "Reverse: red fig sky -> sky fig red\nReverse: one two -> two one\nReverse:"
        start = len(e.encode(header))
        ids = e.encode(header + " " + " ".join(words) + " ->")
        encoded = [e.encode(" " + word) for word in words]
        for word, pieces in zip(words, encoded):
            if len(pieces) != 1:
                raise ValueError(f"Expected a single source token for {word!r}, got {len(pieces)}")
        tokens = [pieces[0] for pieces in encoded]
        if ids[start:start+len(words)] != tokens:
            raise ValueError("Word boundaries must match source tokens")
        emitted = []
        used = False
        for step in range(len(words)+1):
            state = Native(e, padded([ids]), Counter())
            logits = state.z[0]
            slot = None
            mute = False
            if step < len(words):
                probabilities = state.probs[0, start:start+len(words)]
                decision = choose(words, probabilities, logits, tokens, e.tok.decode, bias)
                if config["address"] == "external":
                    slot = len(words)-1-step
                elif config["address"] == "model" and len(decision["peak"]) == 1:
                    slot = decision["peak"][0]
                mute = config["suppress"] and not used and decision["suppress"]
            if slot is not None or mute:
                position = None if slot is None else start+slot
                edited, _ = state.tail(padded([(0, position, config["scale"], mute)]))
                logits = edited[0]
            used |= mute
            token = int(logits.argmax())
            emitted.append(token)
            ids.append(token)
        return {"tokens": emitted, "text": e.tok.decode(emitted)}
