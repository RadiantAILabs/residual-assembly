"""Compile TARDIS source to a portable, versioned Qwen execution plan."""

import json

from . import composition_plan, policy_plan
from ..language import expand_functions
from . import evidence_plan, literal_plan, residual_lookup_plan, search_plan
from . import grid_tick_plan, generation_plan, board_plan, occurrence_plan, operator_plan, record_plan, readable, counter_source, memory_plan


TRANSFER_TARGET = "Qwen3.5-4B-Base/source-span-bf16-v1"
OPERATORS_TARGET = "Qwen3.5-4B-Base/source-span-operators-bf16-v1"
BINDINGS = {"QUERIED_WORD": "queried_word", "OPERANDS": "operands", "LIST": "list",
            "DATA_DIGITS": "data_digits", "DATA_WORDS": "data_words", "DATA_LAST_WORD": "data_last_word",
            "MIXED_WORDS": "mixed_words"}
ADDRESSES = {"L27H1": "model", "FORWARD_CURSOR": "forward", "REVERSE_CURSOR": "reverse"}
STOPS = {"FIRST_SYMBOL": "first_symbol", "DECIMAL_LINE": "decimal_line", "COPIED_LINE": "copied_line",
         "DATA_LINE": "data_line"}


def transfer_source(ops):
    if len(ops) != 9 or ops[4:] != ["READ L27H1 AT A", "WRITE L27H1 GAIN 1", "CHOOSE GREEDY", "EMIT", "END"]:
        raise ValueError("Expected a source-bound READ, WRITE, CHOOSE and EMIT loop")
    def operand(line, prefix, choices):
        if not line.startswith(prefix) or line[len(prefix):] not in choices:
            raise ValueError(f"Invalid instruction: {line}")
        return choices[line[len(prefix):]]
    return dict(binding=operand(ops[1], "INPUT ", BINDINGS),
                stop=operand(ops[2], "GENERATE UNTIL ", STOPS),
                address=operand(ops[3], "ADDRESS A FROM ", ADDRESSES))


def compile_program(path):
    source = path.read_text()
    lines = [line.partition("#")[0].strip() for line in source.splitlines()]
    ops = [line for line in lines if line]
    if ops[:1] == ["target qwen.policy"]:
        return policy_plan.parse(ops)
    if ops[:2] == ["target qwen.grid", "on tick:"]:
        return grid_tick_plan.parse(source)
    if ops[:1] == ["target qwen.compose"]:
        return composition_plan.parse(source)
    if ops[:1] == ["target qwen.counters"]:
        return {"counter_ops": counter_source.compile_counter_source(source)}
    if ops[:1] == ["target qwen.generate"]:
        return generation_plan.parse(source)
    if ops[:1] == ["target qwen.residual_lookup"]:
        return residual_lookup_plan.parse(source)
    if ops[:1] == ["target qwen.evidence"]:
        return evidence_plan.parse(source)
    if ops[:1] == ["target qwen.search"]:
        return search_plan.parse(source)
    if ops[:1] == ["target qwen.memory"]:
        ops = memory_plan.lower(source)
    elif ops and ops[0].startswith("target "):
        ops = readable.lower(source)
    if any(line.split()[0] in {"FUNC", "CALL", "END_FUNC"} for line in ops):
        ops = ops[:1] + expand_functions(ops[1:])
    if ops[:1] == ["TARDIS 0.7"]:
        config, _ = memory_plan.parse(ops)
        return config
    if ops[:1] == ["TARDIS 0.6"]:
        return record_plan.parse(ops)
    if ops[:1] == ["TARDIS 0.5"]:
        return board_plan.parse(ops)
    if ops[:1] == ["TARDIS 0.4"]:
        return occurrence_plan.parse(ops)
    if ops[:1] == ["TARDIS 0.3"]:
        config = operator_plan.parse_source(ops, transfer_source)
        build_plan(config)
        return config
    if ops[:1] == ["TARDIS 0.2"]:
        return transfer_source(ops)
    if ops[:2] != ["TARDIS 0.1", "FOR EACH SOURCE"] or ops[-4:] != ["CHOOSE GREEDY", "EMIT", "END", "EMIT NATIVE"]:
        raise ValueError("Expected v0.1 source loop, CHOOSE GREEDY, EMIT, END and EMIT NATIVE")
    body = ops[2:-4]
    mute = body[-1:] == ["SUPPRESS L27H5 IF LEXICAL_CONFLICT ONCE"]
    if mute:
        body = body[:-1]
    if not body:
        return dict(address="none", scale=1, suppress=mute)
    if len(body) != 3 or body[1] != "READ L27H1 AT A":
        raise ValueError("An addressed read requires ADDRESS, READ and WRITE in order")
    sources = {"ADDRESS A FROM L27H1": "model", "ADDRESS A FROM REVERSE_CURSOR": "external"}
    gains = {"WRITE L27H1 GAIN 1": 1, "WRITE L27H1 GAIN 1.5": 1.5}
    if body[0] not in sources or body[2] not in gains:
        raise ValueError("Unknown address source, write head or gain")
    return dict(address=sources[body[0]], scale=gains[body[2]], suppress=mute)


FORMAT = "tardis.qwen-plan/1"
TARGET = "Qwen3.5-4B-Base/reversal-bf16-v1"


def build_plan(config):
    """Fuse the fixed READ/WRITE chain into one address-and-write kernel."""
    if "policy" in config:
        return policy_plan.build(config)
    if "search_steps" in config:
        return search_plan.build(config)
    if "evidence_program" in config:
        return evidence_plan.build(config)
    if "grid_tick_source" in config:
        return grid_tick_plan.build(config)
    if "memory_source" in config:
        return memory_plan.build(config)
    if "counter_ops" in config:
        return counter_source.build(config)
    if "read_site" in config:
        return generation_plan.build(config)
    if "residual_lookup" in config:
        return residual_lookup_plan.build(config)
    if "generations" in config or "native_program" in config or "graph" in config:
        return composition_plan.build(config)
    if "literal_order" in config:
        return literal_plan.build(config)
    if "record_ops" in config:
        return record_plan.build(config)
    if "board_ops" in config:
        return board_plan.build(config)
    if "occurrence" in config:
        return occurrence_plan.build(config)
    if "b12" in config or "post27" in config:
        return operator_plan.build(config, OPERATORS_TARGET, BINDINGS.values(), STOPS.values(), ADDRESSES.values())
    if "binding" in config:
        return {"format": FORMAT, "target": TRANSFER_TARGET, "kernel": "qwen.layer27.source_read", "operands": config}
    return {
        "format": FORMAT,
        "target": TARGET,
        "loop": {
            "count": "source_tokens",
            "kernel": "qwen.layer27",
            "operands": config,
            "emit": "greedy",
        },
        "boundary": "emit_native_greedy_once",
    }


def load_plan(path):
    plan = json.loads(path.read_text())
    if isinstance(plan, dict) and plan.get("target") == policy_plan.TARGET:
        config = plan.get("operands")
        if plan != policy_plan.build(config):
            raise ValueError("Invalid compiled policy plan")
        return config
    if isinstance(plan, dict) and plan.get("target") == search_plan.TARGET:
        config = plan.get("operands")
        if plan != search_plan.build(config):
            raise ValueError("Invalid compiled search plan")
        return config
    if isinstance(plan, dict) and plan.get("target") == evidence_plan.TARGET:
        config = plan.get("operands")
        if plan != evidence_plan.build(config):
            raise ValueError("Invalid compiled evidence plan")
        return config
    if isinstance(plan, dict) and plan.get("target") == residual_lookup_plan.TARGET:
        config = plan.get("operands")
        if plan != residual_lookup_plan.build(config):
            raise ValueError("Invalid compiled residual lookup plan")
        return config
    if isinstance(plan, dict) and plan.get("target") == literal_plan.TARGET:
        config = plan.get("operands")
        if plan != literal_plan.build(config):
            raise ValueError("Invalid literal generation plan")
        return config
    if isinstance(plan, dict) and plan.get("target") == grid_tick_plan.TARGET:
        config = plan.get("operands")
        if plan != grid_tick_plan.build(config):
            raise ValueError("Invalid compiled arcade program")
        return config
    if isinstance(plan, dict) and plan.get("target") == memory_plan.TARGET:
        config = plan.get("operands")
        if plan != memory_plan.build(config):
            raise ValueError("Invalid compiled memory program")
        return config
    if isinstance(plan, dict) and plan.get("target") == composition_plan.TARGET:
        config = plan.get("operands")
        expected = composition_plan.build(config)
        if expected["format"] == "ra.composition/2" and plan.get("format") == "ra.composition/1":
            schedule = expected.pop("schedule")
            expected.pop("precision_bindings")
            if not any(node["requires"] for node in schedule["nodes"]):
                raise ValueError("Expected a handoff in a v1 generation composition")
            expected["format"] = "ra.composition/1"
        elif (expected["format"] == plan.get("format") == "ra.composition/2" and isinstance(plan.get("schedule"), dict)
              and "proper_prefix_forks" not in plan["schedule"]):
            # R2 v2 files lack this derived hint. Compare every original field.
            expected["schedule"].pop("proper_prefix_forks", None)
        # Python dict equality considers a Boolean equal to an integer. In a
        # compiled schedule, wave indices and artifact coordinates are integers.
        if json.dumps(plan, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("Invalid compiled generation composition")
        return config
    if isinstance(plan, dict) and plan.get("target") == counter_source.TARGET:
        config = plan.get("operands")
        if plan != counter_source.build(config):
            raise ValueError("Invalid counter plan")
        return config
    if isinstance(plan, dict) and plan.get("target") == generation_plan.TARGET:
        config = plan.get("operands")
        if plan != generation_plan.build(config):
            raise ValueError("Invalid generation plan")
        return config
    if isinstance(plan, dict) and plan.get("kernel") == "record_transform":
        config = plan.get("operands")
        if plan != record_plan.build(config):
            raise ValueError("Invalid compiled record program")
        return config
    if isinstance(plan, dict) and plan.get("kernel") == "reverse_grid_scan":
        config = plan.get("operands")
        if plan != board_plan.build(config):
            raise ValueError("Invalid compiled grid program")
        return config
    if isinstance(plan, dict) and plan.get("target") == occurrence_plan.TARGET:
        config = plan.get("operands")
        if not isinstance(config, dict) or plan != occurrence_plan.build(config):
            raise ValueError("Invalid compiled occurrence program")
        return config
    if isinstance(plan, dict) and plan.get("target") == OPERATORS_TARGET:
        cfg = plan.get("operands")
        if not isinstance(cfg, dict) or "b12" not in cfg or plan != build_plan(cfg):
            raise ValueError("Invalid v0.3 format, kernel, schedule or artifact manifest")
        return cfg
    if isinstance(plan, dict) and plan.get("target") == TRANSFER_TARGET:
        cfg = plan.get("operands")
        if (not isinstance(cfg, dict) or cfg.keys() != {"binding", "stop", "address"}
                or cfg["binding"] not in BINDINGS.values() or cfg["stop"] not in STOPS.values()
                or cfg["address"] not in ADDRESSES.values() or plan != build_plan(cfg)):
            raise ValueError("Invalid source-span execution plan")
        return cfg
    if not isinstance(plan, dict) or not isinstance(plan.get("loop"), dict):
        raise ValueError("Expected a compiled TARDIS execution plan")
    operands = plan["loop"].get("operands")
    if not isinstance(operands, dict) or operands.keys() != {"address", "scale", "suppress"}:
        raise ValueError("Invalid qwen.layer27 operands")
    if operands["address"] not in ("none", "model", "external"):
        raise ValueError("Unsupported address mode")
    if type(operands["scale"]) not in (int, float) or operands["scale"] not in (1, 1.5):
        raise ValueError("Unsupported write gain")
    if operands["address"] == "none" and operands["scale"] != 1:
        raise ValueError("Amplification needs an addressed write")
    if type(operands["suppress"]) is not bool:
        raise ValueError("Expected a Boolean suppression operand")
    if plan != build_plan(operands):
        raise ValueError("Unsupported plan version, target, loop or boundary")
    return operands
