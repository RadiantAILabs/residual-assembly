"""Versioned, single-list binding for the fitted literal writer."""

TARGET = "Qwen3.5-4B-Base/literal-delivery-bf16-v1"
ORDERS = ("pair_swap", "deinterleave", "mixed_reversal")
BANK = "literal-writer.json"
BANK_SHA256 = "8f18374d2d3e7f473a7ab5f27c7efe6f836405b2dfa4e01edfec6383957e47f6"
MIN_CAP = 12
SLACK = 4
READERS = {
    "fitted": "fitted",
    "block[27].head[1] gain 1.5": "single_head",
    "block[27].head[1] gain 1.5 then fitted on mismatch": "retry_fitted",
}


def build(config):
    if (not isinstance(config, dict) or set(config) - {"literal_order", "literal_boundary", "literal_reader"}
            or config.get("literal_order") not in ORDERS):
        raise ValueError("Expected a literal word order: " + ", ".join(ORDERS))
    if "literal_boundary" in config and config["literal_boundary"] != "return_lf":
        raise ValueError("Unknown literal boundary")
    reader = config.get("literal_reader", "fitted")
    if reader not in READERS.values():
        raise ValueError("Unknown literal reader")
    boundary = ("release both layers on source exhaustion" if "literal_boundary" not in config else
                "release both fitted reads; supply the LF embedding once before the final norm and decode greedily")
    plan = {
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
        "boundary": boundary,
        "termination": "first emitted LF or EOS, or decision cap",
        "cap": {"minimum": MIN_CAP, "extra_decisions": SLACK},
    }
    if reader != "fitted":
        primary = {"block": 27, "head": 1, "gated_output_gain": 1.5}
        if reader == "single_head":
            plan["read"] = {"primary": primary}
        else:
            plan["read"] = {"primary": primary, "fallback": plan["read"],
                            "condition": "primary vocabulary winner differs from addressed token",
                            "state": "retry before emission from untouched input and hybrid cache"}
    return plan
