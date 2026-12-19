"""Compile typed handoffs and dependency-ready waves of frozen Qwen generations."""

import re
from collections import defaultdict
from textwrap import dedent

from .generation_plan import IDENT, SITE as HEAD_SITE, check_site


TARGET = "Qwen3.5-4B-Base/generation-composition-v1"
SITE = "final_norm"
INPUT = "input.tokens"
V1_FINAL_NORM = "BF16[2560] after 32 blocks and final RMSNorm, before vocabulary projection"


def _prompt_source(term):
    read = re.fullmatch(rf"prompt_argmax\(({IDENT}|{re.escape(INPUT)})\)", term)
    return {"op": "prompt_argmax", "name": read[1]} if read else term


def prompt_terms(source):
    return [_prompt_source(t) for t in re.split(r"\s*\+\s*", source)]


def parse(source):
    from . import native_plan

    lines = dedent(source).expandtabs(4).splitlines()
    # Native options contain JSON strings. Their parser consumes trailing comments.
    lines = [(line if line.startswith("    option ") else line.partition("#")[0]).rstrip() for line in lines]
    lines = [line for line in lines if line]
    if lines[:1] != ["target qwen.compose"]:
        raise ValueError("Expected target qwen.compose")
    if len(lines) > 1 and lines[1].startswith("input "):
        config = {"graph": lines[1:]}
        build(config)
        return config
    calls = []
    for line in lines[1:]:
        native = native_plan.parse_operation(line)
        if native is not None:
            calls.append(native)
            continue
        header = re.fullmatch(rf"generate ({IDENT}) from (.+) for (\d+):", line)
        if header:
            name, prompt, limit = header.groups()
            calls.append(dict(name=name, prompt=prompt_terms(prompt),
                              limit=int(limit), bindings=[]))
            continue
        if not calls:
            raise ValueError("Expected a named generate call")
        if "op" in calls[-1]:
            native_plan.parse_binding(calls[-1], line)
            continue
        emit = re.fullmatch(rf"    emit tokens as ({IDENT})", line)
        vector = re.fullmatch(rf"    (capture|replace) ({IDENT}) at decision (\d+) (as|from) ({IDENT})", line)
        attention = re.fullmatch(rf"    capture attention {HEAD_SITE} at decision (\d+) as ({IDENT})", line)
        if emit:
            binding = dict(op="emit", name=emit[1])
        elif vector and (vector[1], vector[4]) in (("capture", "as"), ("replace", "from")):
            binding = dict(op=vector[1], site=vector[2], decision=int(vector[3]), name=vector[5])
        elif attention:
            block, head, step, name = attention.groups()
            binding = dict(op="capture_attention", block=int(block), head=int(head), decision=int(step), name=name)
        else:
            raise ValueError(f"Unknown composition instruction: {line.strip()}")
        calls[-1]["bindings"].append(binding)
    key = "native_program" if any("op" in call for call in calls) else "generations"
    config = {key: calls}
    build(config)
    return config


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(IDENT, value):
        raise ValueError("Expected an artifact or generation identifier")
    return value


def _require(available, name, kind):
    if name not in (INPUT, "input.native", "input.request"):
        _name(name)
    if name not in available:
        raise ValueError(f"Undefined or forward reference: {name}")
    if available[name] != kind:
        raise ValueError(f"{name} has type {available[name]}, expected {kind}")


def validate_token_prompt(prompt, available):
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Expected one or more token streams in the prompt")
    for ref in prompt:
        if isinstance(ref, dict):
            if ref.keys() != {"op", "name"} or ref["op"] != "prompt_argmax":
                raise ValueError("Expected a prompt_argmax attention read")
            _require(available, ref["name"], "attention")
        else:
            _require(available, ref, "tokens")


def validate_generation(call, available):
    """Type-check an RA call and publish its names for later operations."""
    if not isinstance(call, dict) or call.keys() != {"name", "prompt", "limit", "bindings"}:
        raise ValueError("Invalid generation operands")
    name = _name(call["name"])
    if name in available:
        raise ValueError(f"Duplicate name: {name}")
    limit = call["limit"]
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive generation budget")
    validate_token_prompt(call["prompt"], available)
    if not isinstance(call["bindings"], list):
        raise ValueError("Expected a list of generation bindings")
    exports = {name: "generation"}
    sites = set()
    for binding in call["bindings"]:
        if not isinstance(binding, dict):
            raise ValueError("Invalid generation binding")
        op = binding.get("op")
        if op == "emit" and binding.keys() == {"op", "name"}:
            kind = "tokens"
        elif op == "capture_attention" and binding.keys() == {"op", "block", "head", "decision", "name"}:
            block, head, step = binding["block"], binding["head"], binding["decision"]
            check_site(block, head)
            if type(step) is not int or not 0 <= step < limit:
                raise ValueError("Expected attention capture within the generation budget")
            if (op, block, head, step) in sites:
                raise ValueError("Duplicate attention capture at the same head and decision")
            sites.add((op, block, head, step))
            kind = "attention"
        elif op in ("capture", "replace") and binding.keys() == {"op", "site", "decision", "name"}:
            step = binding["decision"]
            if binding["site"] != SITE or type(step) is not int or not 0 <= step < limit:
                raise ValueError("Expected final_norm at a decision within the generation budget")
            if (op, step) in sites:
                raise ValueError(f"Duplicate {op} at decision {step}")
            sites.add((op, step))
            if op == "replace":
                _require(available, binding["name"], SITE)
                continue
            kind = SITE
        else:
            raise ValueError("Invalid generation binding")
        artifact = _name(binding["name"])
        if artifact in available or artifact in exports:
            raise ValueError(f"Duplicate name: {artifact}")
        exports[artifact] = kind
    if list(exports.values()).count("tokens") != 1:
        raise ValueError("Each generation must emit tokens under one name")
    available.update(exports)


def build(config):
    if isinstance(config, dict) and "graph" in config:
        from . import graph_plan

        return graph_plan.build(config)
    if isinstance(config, dict) and "native_program" in config:
        from . import native_plan

        return native_plan.build(config)
    if not isinstance(config, dict) or config.keys() != {"generations"}:
        raise ValueError("Invalid composition operands")
    calls = config["generations"]
    if not isinstance(calls, list) or len(calls) < 2:
        raise ValueError("Composition requires at least two generations")

    available = {INPUT: "tokens"}
    for call in calls:
        validate_generation(call, available)
    return {"format": "ra.composition/2", "target": TARGET, "operands": config,
            "schedule": _schedule(calls),
            "emit": "full-vocabulary greedy until EOS or the call budget",
            "final_norm": V1_FINAL_NORM,
            "precision_bindings": {"default": "bf16", "fp16": "explicit CUDA token and final_norm binding"}}


def proper_prefixes(prompts):
    """Yield (term count, indices) at each branch with two different next terms."""
    pending = [(0, list(range(len(prompts))))]
    while pending:
        depth, indices = pending.pop()
        children = defaultdict(list)
        continuing = []
        for index in indices:
            prompt = prompts[index]
            if len(prompt) > depth:
                ref = prompt[depth]
                # Artifact names are unique and typed across the entire plan.
                children[ref["name"] if isinstance(ref, dict) else ref].append(index)
                continuing.append(index)
        if depth and len(children) > 1:
            yield depth, continuing
        pending.extend((depth + 1, group) for group in reversed(children.values()) if len(group) > 1)


def _schedule(calls):
    # Artifact names have one definition for the entire invocation. Equal token
    # values from unrelated producers do not establish prompt identity.
    artifacts = {INPUT: dict(kind="tokens", producer=None, consumers=[])}
    nodes, waves, dispatch_groups = [], [], []
    prompts = defaultdict(list)
    for index, call in enumerate(calls):
        reads, writes = [], []
        for term_index, ref in enumerate(call["prompt"]):
            if isinstance(ref, dict):
                name, op = ref["name"], ref["op"]
            else:
                name, op = ref, "tokens"
            reads.append(dict(artifact=name, op=op, prompt_term=term_index))
        for binding in call["bindings"]:
            op, name = binding["op"], binding["name"]
            if op == "replace":
                reads.append(dict(artifact=name, op=op, site=binding["site"], decision=binding["decision"]))
                continue
            kind = {"emit": "tokens", "capture": SITE, "capture_attention": "attention"}[op]
            location = {key: value for key, value in binding.items() if key not in ("op", "name")}
            artifacts[name] = dict(kind=kind, producer=index, consumers=[], **location)
            writes.append(name)

        producers = set()
        for name in dict.fromkeys(read["artifact"] for read in reads):
            artifact = artifacts[name]
            artifact["consumers"].append(index)
            if artifact["producer"] is not None:
                producers.add(artifact["producer"])
        wave = 1 + max((nodes[p]["wave"] for p in producers), default=-1)
        if wave == len(waves):
            waves.append([])
        waves[wave].append(index)
        # Keep source-contiguous barriers for observable failures. A later root
        # must not jump over a consumer that has to wait for its producer.
        if not dispatch_groups or any(p >= dispatch_groups[-1][0] for p in producers):
            dispatch_groups.append([])
        dispatch_groups[-1].append(index)
        group = len(dispatch_groups) - 1
        nodes.append(dict(name=call["name"], wave=wave, dispatch_group=group, requires=sorted(producers),
                          reads=reads, writes=writes))
        prompt_key = tuple((r["op"], r["artifact"]) for r in reads if "prompt_term" in r)
        prompts[group, prompt_key].append(index)

    for artifact in artifacts.values():
        uses = artifact["consumers"] or [artifact["producer"]]
        artifact["last_use_wave"] = max(nodes[idx]["wave"] for idx in uses)
        artifact["last_use_group"] = max(nodes[idx]["dispatch_group"] for idx in uses)
    forks = [dict(dispatch_group=group, calls=indices, prompt=calls[indices[0]]["prompt"],
                  boundary="after prompt body, before decision 0 vocabulary projection")
             for (group, _), indices in prompts.items() if len(indices) > 1]
    schedule = dict(waves=waves, dispatch_groups=dispatch_groups, nodes=nodes, artifacts=artifacts,
                    same_prompt_forks=forks)
    proper = []
    for group, indices in enumerate(dispatch_groups):
        terms = [calls[i]["prompt"] for i in indices]
        for depth, members in proper_prefixes(terms):
            proper.append(dict(dispatch_group=group, calls=[indices[i] for i in members],
                               prefix_terms=terms[members[0]][:depth],
                               suffix_terms=[terms[i][depth:] for i in members]))
    if proper:
        schedule["proper_prefix_forks"] = proper
    return schedule
