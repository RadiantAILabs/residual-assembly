"""Versioned, single-list binding for the fitted literal writer."""

TARGET = "Qwen3.5-4B-Base/literal-delivery-bf16-v1"
ORDERS = ("pair_swap", "deinterleave", "mixed_reversal")
BANK = "literal-writer.json"
BANK_SHA256 = "8f18374d2d3e7f473a7ab5f27c7efe6f836405b2dfa4e01edfec6383957e47f6"
MIN_CAP = 12
SLACK = 4


def build(config):
    if (not isinstance(config, dict) or config.keys() != {"literal_order"}
            or config["literal_order"] not in ORDERS):
        raise ValueError("Expected a literal word order: " + ", ".join(ORDERS))
    return {
        "format": "ra.generation/1",
        "target": TARGET,
        "operands": config,
        "prompt": "aligned worked examples, verbatim caller data, Output: cue",
        "cursor": "host orders word spans, ascending token positions within each span",
        "coordinates": "zero-based positions in the complete tokenized prompt",
        "read": {
            "blocks": [27, 31],
            "mixture": "per-head gain toward the addressed contextual V",
            "gate": "per-head offset before native sigmoid",
            "bank": {"path": BANK, "sha256": BANK_SHA256},
        },
        "emit": "model logits, full-vocabulary greedy",
        "boundary": "release both layers on source exhaustion",
        "termination": "first emitted LF or EOS, or decision cap",
        "cap": {"minimum": MIN_CAP, "extra_decisions": SLACK},
    }
