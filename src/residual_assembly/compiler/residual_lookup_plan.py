"""Compile the qualified original-request predecessor and pin its learned readouts."""

import re

TARGET = "Qwen3.5-4B-Base/residual-lookup-bf16-v3"
BANK = "residual-lookup.safetensors"
ASSETS = {
    BANK: "281bd75d7dbb48643760552968adf431c71a986a00f0ce033182b8a262357153",
    "digits.safetensors": "30b36727063aa605c682f8e425c4309e10c650337668af711b4e66cc940606f5",
    "source-selector.json": "5760f3f95b510a793b97c7a97334ee9af487885c348bf639f5a7a553b52e935d",
}
PRELUDE = (
    "target qwen.residual_lookup",
    "request = bind named word and ordinal from question",
    "read identity scores from canonical worked request",
    "select requested occurrence using ordered identity",
    "select preceding word start with relative readout",
    "for each learned word piece at the selected start:",
)
LOOP_END = (
    "    emit greedy from full vocabulary",
    "on source exhausted: release",
)
OPERANDS = dict(residual_lookup="ordered_identity", block=0, gain=0.5, limit=16)
SPACE_RESET = "literal_space_reset"
RESET_INSTRUCTION = "reset on standalone space"
ATTENTION_BLOCKS = (3, 7, 11, 15, 19, 23, 27)


def parse(source):
    lines = [line.partition("#")[0].expandtabs(4).rstrip() for line in source.splitlines()]
    lines = [line for line in lines if line]
    reset = lines[3:4] == [RESET_INSTRUCTION]
    if reset:
        del lines[3]
    if len(lines) != 11 or tuple(lines[:6]) != PRELUDE or tuple(lines[8:10]) != LOOP_END:
        raise ValueError("Expected binding, ordered selection, a greedy piece loop and release")
    read = re.fullmatch(r"    read contextual residual after block (\d+) from original request", lines[6])
    mix = re.fullmatch(r"    mix normalized read into final answer state at gain (\d+(?:\.\d+)?)", lines[7])
    stop = re.fullmatch(r"stop at lf or eos limit (\d+)", lines[10])
    if not (read and mix and stop):
        raise ValueError("Expected a block read, normalized mix gain and bounded LF/EOS stop")
    config = dict(residual_lookup="ordered_identity", block=int(read[1]), gain=float(mix[1]), limit=int(stop[1]))
    if reset:
        config["word_boundary"] = SPACE_RESET
    build(config)
    return config


def build(config):
    if (config not in (OPERANDS, dict(OPERANDS, word_boundary=SPACE_RESET))
            or type(config["block"]) is not int or type(config["limit"]) is not int):
        raise ValueError("Invalid operands for the frozen residual lookup")
    plan = {
        "format": "tardis.qwen-plan/1",
        "target": TARGET,
        "deployment_sha256": "1000e306e12746cee9faef5d641d20c195f06d808850ca3dc2dbc43776e061da",
        "operands": config,
        "input": "complete original worked, direct or paraphrased request",
        "source": {
            "context": "canonical worked request with original document, subject and ordinal",
            "attention_blocks": list(ATTENTION_BLOCKS),
            "identity": "learned operand and two-hop attention with digit and signed ordinal features",
            "occurrence": "ordered identity mass at learned word starts, using the requested ordinal",
            "predecessor": "learned relative pointer over strictly earlier starts",
            "cursor": "start followed by contiguous learned continuations, remapped by document offsets",
        },
        "read": "original-prompt block output at cursor, normalized by the model's final norm",
        "write": "float32 lerp from normalized native answer state, cast back to BF16",
        "emit": "unrestricted vocabulary argmax and feedback, release on source exhaustion",
        "stop": "first decoded LF, tokenizer EOS or decision limit",
        "assets_sha256": ASSETS.copy(),
    }
    if "word_boundary" in config:
        plan["base_deployment_sha256"] = plan.pop("deployment_sha256")
        plan["source"]["word_boundary"] = (
            "exact equality to the checkpoint embedding of ASCII space: mark outside and reset next lexical start"
        )
    return plan
