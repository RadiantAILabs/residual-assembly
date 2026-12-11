"""Data-only instruction set for the optional TARDIS 0.3 source-span target."""

FORMAT = "tardis.qwen-plan/3"
TASKS = ("copy", "reverse", "first-letter", "addition")
SIGNALS = ("right", "wrong", "shared")
FP32_MAX = float.fromhex("0x1.fffffep+127")
BANKS = {
    "fit": ("operator_banks/fit.safetensors",
            "c87862722883343f4ae2cdecc66b20c3d748316247a6da904571112752123c94"),
    "signal": ("operator_banks/vectors.safetensors",
               "22e688ca68805c1d4bcbbb8744a1a9b227be8cb4ddf9f5a30c4928f524b7c0c6"),
}


def instruction(line):
    match line.split():
        case ["B12", "SUBTRACT", "PCA", fraction]:
            return dict(op="subtract_pca", fraction=float(fraction))
        case ["B12", "REDIRECT", "PCA", fraction]:
            return dict(op="redirect_pca", fraction=float(fraction))
        case ["B12", "ADD", "FORMAT", "GAIN", gain]:
            return dict(op="add_format", gain=float(gain))
        case ["B12" | "POST27", "SCALE", gain]:
            return dict(op="scale", gain=float(gain))
        case ["B12", "ADD", "TASK", task, "SHARED", shared, "SPECIFIC", specific]:
            return dict(op="add_task", task=task.lower(), shared=float(shared), specific=float(specific))
        case ["B12", "ADD", "SHARED", "GAIN", gain]:
            return dict(op="add_shared", gain=float(gain))
        case ["B12", "ADD", "SIGNAL", task, direction, "GAIN", gain]:
            return dict(op="add_signal", task=task.lower(), direction=direction.lower(), gain=float(gain))
        case ["B12" | "POST27", "RESTORE", "RMS"]:
            return dict(op="restore_rms")
        case ["POST27", "H1", "GAIN", gain]:
            return dict(op="h1_gain", gain=float(gain))
    raise ValueError(f"Invalid v0.3 instruction: {line}")


def parse_source(lines, transfer_source):
    # Consume optional instructions only at their physical boundary. Pass the
    # remaining address/read/write/emit program to the unmodified 0.2 parser.
    cache = {}
    if lines[3:4] == ["PREFILL CACHE CLEAN"]:
        cache["prefill_cache"] = "clean"
        lines = lines[:3] + lines[4:]
    start = 3
    while start < len(lines) and lines[start].startswith("B12 "):
        start += 1
    end = start + 3
    while end < len(lines) and lines[end].startswith("POST27 "):
        end += 1
    tail = lines[end:]
    if tail[:1] == ["OBSERVE BOUNDARY"]:
        cache["observe_boundary"] = True
        tail = tail[1:]
    if tail and tail[0].startswith("SUPPRESS BOUNDARY "):
        match tail[0].split():
            case ["SUPPRESS", "BOUNDARY", "UNTIL", "SOURCE_END"]:
                cache["boundary_until"] = "source_end"
            case ["SUPPRESS", "BOUNDARY", "UNTIL", "STEPS", n] if n.isascii() and n.isdecimal():
                cache["boundary_until"] = int(n)
            case _:
                raise ValueError("Expected SUPPRESS BOUNDARY UNTIL SOURCE_END or UNTIL STEPS n")
        tail = tail[1:]
    base = transfer_source(lines[:3] + lines[start:start+3] + tail)
    return dict(**base, **cache, b12=[instruction(s) for s in lines[3:start]],
                post27=[instruction(s) for s in lines[start+3:end]])


def validate_ops(ops, stage):
    fields = {
        "restore_rms": (),
        "subtract_pca": ("fraction",), "redirect_pca": ("fraction",),
        "scale": ("gain",), "add_format": ("gain",),
        "add_task": ("task", "shared", "specific"),
        "add_shared": ("gain",),
        "add_signal": ("task", "direction", "gain"),
        "h1_gain": ("gain",),
    }
    allowed = (("subtract_pca", "redirect_pca", "add_format", "scale", "add_task", "add_shared", "add_signal", "restore_rms")
               if stage == "b12" else ("h1_gain", "scale", "restore_rms"))
    if not isinstance(ops, list):
        raise ValueError(f"Expected an ordered list of {stage} instructions")
    for spec in ops:
        if not isinstance(spec, dict) or spec.get("op") not in allowed:
            raise ValueError(f"Unsupported {stage} operator")
        names = fields[spec["op"]]
        if spec.keys() != {"op", *names}:
            raise ValueError(f"Invalid operands for {spec['op']}")
        for key in names:
            value = spec[key]
            if key in ("task", "direction"):
                if value not in (TASKS if key == "task" else SIGNALS):
                    raise ValueError(f"Unknown {key}: {value}")
            else:
                lo, hi = (0, 1) if key == "fraction" else (-FP32_MAX, FP32_MAX)
                if type(value) not in (int, float) or not lo <= value <= hi:
                    raise ValueError(f"{key} must be a finite number in [{lo}, {hi}]")


def required_banks(b12):
    names = set()
    for spec in b12:
        if spec["op"] in ("subtract_pca", "redirect_pca", "add_format", "add_task", "add_shared"):
            names.add("fit")
        elif spec["op"] == "add_signal":
            names.add("signal")
    return {name: dict(path=BANKS[name][0], sha256=BANKS[name][1]) for name in sorted(names)}


def build(config, target, bindings, stops, addresses):
    required = {"binding", "stop", "address", "b12", "post27"}
    if (not isinstance(config, dict) or config.keys() - {"prefill_cache", "boundary_until", "observe_boundary"} != required
            or ("prefill_cache" in config and config["prefill_cache"] != "clean")
            or config["binding"] not in bindings or config["stop"] not in stops
            or config["address"] not in addresses):
        raise ValueError("Invalid v0.3 source-span operands")
    if "observe_boundary" in config and config["observe_boundary"] is not True:
        raise ValueError("Invalid boundary observation flag")
    if "boundary_until" in config:
        release = config["boundary_until"]
        if release != "source_end" and (type(release) is not int or release < 0):
            raise ValueError("Invalid boundary release step")
        if config["stop"] == "first_symbol":
            raise ValueError("Boundary suppression requires line generation")
    for stage in ("b12", "post27"):
        validate_ops(config[stage], stage)
    return dict(format=FORMAT, target=target, kernel="qwen.source_read.residual_ops",
                schedule=dict(b12="after_block_12.last_query.first_decision",
                              post27="layer_27.post_attention.last_query.every_decision"),
                banks=required_banks(config["b12"]), operands=config)
