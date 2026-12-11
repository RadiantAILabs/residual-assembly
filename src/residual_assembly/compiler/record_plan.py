"""Type-check ordered transformations of an ASCII record stream."""

TRANSITIONS = {
    "WORDS": ("records", "words"), "INTEGERS": ("records", "integers"),
    "REVERSE": ("words", "words"), "LAST": ("words", "word"),
    "JOIN SPACE": ("words", "characters"), "FIRST CHARACTER": ("word", "characters"),
    "SUM": ("integers", "integer"), "WRITE CHARACTERS": ("characters", "write"),
    "WRITE DECIMAL": ("integer", "write"),
}


def parse(lines):
    if lines[1:2] != ["INPUT ASCII_RECORDS"] or lines[-1] != "RETURN LF":
        raise ValueError("Expected INPUT ASCII_RECORDS and RETURN LF")
    config = {"record_ops": lines[2:-1]}
    build(config)
    return config


def build(config):
    if not isinstance(config, dict) or set(config) != {"record_ops"} or not isinstance(config["record_ops"], list):
        raise ValueError("Invalid record program")
    kind = "records"
    for op in config["record_ops"]:
        if not isinstance(op, str) or op not in TRANSITIONS or TRANSITIONS[op][0] != kind:
            raise ValueError(f"Invalid operation {op!r} on {kind}")
        kind = TRANSITIONS[op][1]
    if kind != "write":
        raise ValueError("Record program must write a value before RETURN")
    return {"format": "tardis.qwen-plan/1", "target": "Qwen3.5-4B-Base/ascii-records-bf16-v1",
            "kernel": "record_transform", "operands": config}
