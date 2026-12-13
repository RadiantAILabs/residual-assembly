"""Source-ordered native, host projection and RA operations for qwen.compose."""

import json
import re

from . import composition_plan as compose
from .generation_plan import IDENT


INPUTS = {"input.native": "native_inputs", "input.request": "request", "input.tokens": "tokens"}
NATIVE_KINDS = {"tokens": "tokens", "output": "native_output", "cache": "cache"}
FORWARD_KINDS = {"output": "forward_output", "cache": "cache"}
GENERATION_ONLY_OPTIONS = {
    "generation_config", "max_new_tokens", "max_length", "min_new_tokens", "min_length", "do_sample",
    "num_beams", "num_return_sequences", "return_dict_in_generate", "logits_processor", "stopping_criteria",
    "output_scores", "output_logits", "temperature", "top_k", "top_p", "cache_implementation",
}


def parse_operation(line):
    header = re.fullmatch(rf"native generate ({IDENT}) from (.+) for (native|\d+):", line)
    if header:
        name, prompt, limit = header.groups()
        return dict(op="native", name=name, prompt=compose.prompt_terms(prompt),
                    limit=None if limit == "native" else int(limit), exports={}, options={}, sites=None)
    header = re.fullmatch(rf"native forward ({IDENT}) from (.+):", line)
    if header:
        return dict(op="forward", name=header[1], prompt=compose.prompt_terms(header[2]),
                    exports={}, options={}, sites=None)
    resume = re.fullmatch(rf"resume ({IDENT}) from (\S+) after (\S+)", line)
    if resume:
        return dict(op="resume", name=resume[1], source=resume[2], output=resume[3])
    projection = re.fullmatch(rf"project ({IDENT}) = ({IDENT})\(([^()]*)\) as ({IDENT})", line)
    if projection:
        name, handler, arguments, kind = projection.groups()
        return dict(op="project", name=name, handler=handler, inputs=[s.strip() for s in arguments.split(",")],
                    kind=kind)


def parse_binding(call, line):
    if call["op"] not in ("native", "forward"):
        raise ValueError(f'{call["op"]} takes its operands on one line')
    export = re.fullmatch(rf"    emit (tokens|output|cache) as ({IDENT})", line)
    sites = re.fullmatch(rf"    with sites ({IDENT})\(([^()]*)\)", line)
    option = re.fullmatch(rf"    option ({IDENT}) = (.+)", line)
    if export and export[1] not in call["exports"]:
        call["exports"][export[1]] = export[2]
    elif sites and call["sites"] is None:
        args = [s.strip() for s in sites[2].split(",")] if sites[2].strip() else []
        call["sites"] = dict(handler=sites[1], inputs=args)
    elif option and option[1] not in call["options"]:
        value, end = json.JSONDecoder().raw_decode(option[2])
        tail = option[2][end:].lstrip()
        if tail and not tail.startswith("#"):
            raise ValueError("Expected one JSON value for a native option")
        call["options"][option[1]] = value
    else:
        raise ValueError(f"Unknown or duplicate native binding: {line.strip()}")


def _new_name(name, types):
    compose._name(name)
    if name in types:
        raise ValueError(f"Duplicate name: {name}")


def _kind(name, types):
    if not isinstance(name, str) or name not in types:
        raise ValueError(f"Undefined or forward reference: {name}")
    return types[name]


def _host_inputs(refs, types):
    if not isinstance(refs, list):
        raise ValueError("Expected a list of host inputs")
    for ref in refs:
        if _kind(ref, types) == "generation":
            raise ValueError("Select a named artifact of the model call")


def uses_native_inputs(prompt, types):
    return (len(prompt) == 1 and isinstance(prompt[0], str)
            and types.get(prompt[0]) in ("native_inputs", "resumed_inputs"))


def _validate_native(call, types):
    forward = call["op"] == "forward"
    keys = {"op", "name", "prompt", "exports", "options", "sites"}
    if call.keys() != (keys if forward else keys | {"limit"}):
        raise ValueError("Invalid native call operands")
    name, limit = call["name"], call.get("limit")
    _new_name(name, types)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Expected a positive generation budget or 'for native'")
    if not isinstance(call["prompt"], list) or not call["prompt"]:
        raise ValueError("Expected native call inputs")
    if uses_native_inputs(call["prompt"], types):
        if forward and types[call["prompt"][0]] == "resumed_inputs":
            raise ValueError("A resumed full prefix requires native generate to slice the uncached input")
    else:
        compose.validate_token_prompt(call["prompt"], types)
    scope = call["sites"]
    if scope is not None:
        if not isinstance(scope, dict) or scope.keys() != {"handler", "inputs"}:
            raise ValueError("Expected a named native site scope")
        compose._name(scope["handler"])
        _host_inputs(scope["inputs"], types)
    options = call["options"]
    if not isinstance(options, dict):
        raise ValueError("Expected named native options")
    for key in options:
        compose._name(key)
    # Options are portable JSON. A GenerationConfig itself stays in process.
    json.dumps(options, allow_nan=False)
    if forward and options.keys() & GENERATION_ONLY_OPTIONS:
        raise ValueError("Generation settings require native generate")
    if "generation_config" in options:
        raise ValueError("Pass generation_config in process")
    if limit is not None and {"max_new_tokens", "max_length"} & options.keys():
        raise ValueError("The call budget already owns the length option")
    exports = call["exports"]
    kinds = FORWARD_KINDS if forward else NATIVE_KINDS
    if not isinstance(exports, dict) or not exports or exports.keys() - kinds.keys():
        raise ValueError("Expected a native export of " + " or ".join(kinds))
    types[name] = "generation"
    for field, artifact in exports.items():
        _new_name(artifact, types)
        types[artifact] = kinds[field]


def build(config):
    if not isinstance(config, dict) or config.keys() != {"native_program"}:
        raise ValueError("Invalid native composition operands")
    calls = config["native_program"]
    if not isinstance(calls, list) or not any(isinstance(c, dict) and c.get("op") in ("native", "forward")
                                             for c in calls):
        raise ValueError("Expected at least one native generate or forward call")
    types = dict(INPUTS)
    generation_sources = {}
    schedule = []
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError("Invalid native composition operation")
        if "op" not in call:
            compose.validate_generation(call, types)
            owner = "ra"
        elif call["op"] in ("native", "forward"):
            _validate_native(call, types)
            owner = "model.__call__" if call["op"] == "forward" else "model.generate"
            if call["op"] == "native" and "output" in call["exports"]:
                generation_sources[call["exports"]["output"]] = call["prompt"]
        elif call["op"] == "resume":
            if call.keys() != {"op", "name", "source", "output"}:
                raise ValueError("Invalid resume operands")
            _new_name(call["name"], types)
            source, output = call["source"], call["output"]
            if _kind(source, types) not in ("native_inputs", "resumed_inputs"):
                raise ValueError("resume needs a native input mapping")
            compose._require(types, output, "native_output")
            if generation_sources[output] != [source]:
                raise ValueError("resume requires the input mapping used to generate its output")
            types[call["name"]] = "resumed_inputs"
            owner = "host.resume"
        elif call["op"] == "project":
            if call.keys() != {"op", "name", "handler", "inputs", "kind"}:
                raise ValueError("Invalid host projection operands")
            _new_name(call["name"], types)
            compose._name(call["handler"])
            if not isinstance(call["inputs"], list) or not call["inputs"]:
                raise ValueError("Expected one or more host projection inputs")
            _host_inputs(call["inputs"], types)
            if call["kind"] not in ("tokens", "native_inputs", "artifact"):
                raise ValueError("A host projection must return tokens, native_inputs or artifact")
            types[call["name"]] = call["kind"]
            owner = "host"
        else:
            raise ValueError("Unknown native composition operation")
        schedule.append({"name": call["name"], "owner": owner})
    return dict(format="ra.composition/3", target=compose.TARGET, operands=config, schedule=schedule,
                artifact_types={k: v for k, v in types.items() if v != "generation"})
