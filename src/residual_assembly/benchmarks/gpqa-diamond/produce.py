#!/usr/bin/env python3
"""Generate fresh local Qwen stage readings for one user-supplied benign case."""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

from prepare import ROOT, JOIN, canonical_sha, d, load_json, native_receipt, parse, prepare

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
VERSIONS = {"torch": "2.10.0+cu126", "transformers": "5.21.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}
PROGRAMS = {"forward": "gpqa-comparison", "reverse": "gpqa-reversed",
            "blind": "gpqa-prediction-long", "match": "gpqa-match"}


def verified_checkpoint(path):
    pin = ROOT / "upstream/rank/posttrained-files.sha256"
    with pin.open("rb") as stream:
        d.require(file_digest(stream, "sha256").hexdigest() == d.MODEL, "Checkpoint manifest changed")
    d.require((path / "REVISION").read_text().strip() == REVISION, "Checkpoint revision differs")
    for line in pin.read_text().splitlines():
        expected, filename = line.split()
        with (path / filename).open("rb") as stream:
            d.require(file_digest(stream, "sha256").hexdigest() == expected, "Checkpoint file differs")


def check_content(text):
    # Raw input is interpolated into the archived Qwen chat/field templates.
    # This boundary is for locally trusted benign prompts, with literal text only.
    d.require(type(text) is str and text.strip() and not re.search(
        r"<\||\|>|</?think>|\{\{|\{%|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
        r"(?i:\b(?:authorization:\s*bearer|api[_-]?key\s*[:=]|password\s*[:=]))", text),
        "Expected a plain benign prompt without control delimiters or credentials")


def public_case(case):
    d.fields(case, "id", "benchmark", "prompt")
    d.require(case["benchmark"] == "gpqa_diamond" and type(case["id"]) is str and case["id"],
              "Expected a GPQA public case")
    check_content(case["prompt"])
    d.require("\n\n" in case["prompt"], "Expected the original GPQA prompt layout")
    parsed = parse("gpqa_diamond", case["prompt"])
    if parsed:
        d.require(len(parsed[1]) == 4, "Expected four displayed options")
    return parsed


def search_programs():
    from residual_assembly.compiler import compile_program
    return {role: compile_program(ROOT / "upstream/programs" / (name + ".ra"))["search_steps"]
            for role, name in PROGRAMS.items()}


def native_stop_ids(model_config, tokenizer, eos_mode="historical-config"):
    eos = getattr(model_config, "eos_token_id", None)
    if eos is None:
        eos = model_config.get_text_config().eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    d.require(stops == {248044} and tokenizer.eos_token_id == 248046,
              "Unexpected pinned model or tokenizer EOS vocabulary")
    if eos_mode == "model-and-tokenizer":
        stops.add(tokenizer.eos_token_id)
    elif eos_mode != "historical-config":
        raise ValueError("Unknown native EOS mode")
    return stops


def native_draw(model, tokenizer, case, seed, eos_mode="historical-config"):
    import torch
    from transformers import TopKLogitsWarper, TopPLogitsWarper

    prompt = tokenizer.apply_chat_template([{"role": "user", "content": case["prompt"]}], tokenize=False,
                                           enable_thinking=True, add_generation_prompt=True)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    limit = 32768
    d.require(len(ids) + limit <= model.config.max_position_embeddings, "Native context limit exceeded")
    tok = torch.tensor([ids], device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed)
    cache = None
    for chunk in tok.split(1024, dim=1):
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    seen = torch.zeros_like(out.logits[:, -1], dtype=torch.bool)
    top_k, top_p = TopKLogitsWarper(20), TopPLogitsWarper(0.95)
    stops = native_stop_ids(model.config, tokenizer, eos_mode)
    tokens = []
    for i in range(limit):
        logits = out.logits[:, -1].float() - 1.5 * seen
        sample = torch.multinomial(top_p(tok, top_k(tok, logits)).softmax(-1), 1, generator=rng)
        value = sample.item()
        tokens.append(value)
        if value in stops or i + 1 == limit:
            break
        seen[0, value] = True
        out = model(input_ids=sample, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    decoded = tokenizer.decode(tokens[:-1] if tokens[-1] in stops else tokens, skip_special_tokens=False)
    _, boundary, answer = decoded.partition("</think>")
    return dict(id=case["id"], benchmark="gpqa_diamond", arm="ordinary", hook=None, model_manifest=d.MODEL,
                case_sha256=canonical_sha(case), prompt_sha256=d.text_sha(prompt), input_ids_sha256=canonical_sha(ids),
                token_ids=tokens, raw_generation=raw, prediction=answer.lstrip() if boundary else "",
                reasoning_enabled=True, stop="eos" if tokens[-1] in stops else "length",
                native_stop_ids=sorted(stops),
                settings=dict(seed=seed, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
                              max_new_tokens=limit))


def rotation_views(model, tokenizer, parsed, device):
    import torch
    from upstream.rank.addressed_attention import prefer_passages
    from upstream.rank.first_decision import FirstDecision

    if parsed is None:
        return []
    q, choices, _ = parsed
    head, question, sep = "Select the single best answer.\n\n", "Question:\n" + q, "\n\nOptions:\n"
    views = []
    for order in d.ORDERS:
        options = "\n".join(f"{d.LETTERS[j]}. {choices[k]}" for j, k in enumerate(order))
        user = head + question + sep + options + "\n\nGive only the letter."
        prompt = tokenizer.apply_chat_template([dict(role="user", content=user), dict(role="assistant", content="Answer:")],
                                               tokenize=False, enable_thinking=False, continue_final_message=True)
        start = prompt.index(user) + len(head)
        enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ranges = []
        option_start = start + len(question + sep)
        for a, b in [(start, start + len(question)), (option_start, option_start + len(options))]:
            which = [j for j, (x, y) in enumerate(enc.offset_mapping) if a < y and b > x]
            ranges.append([which[0], which[-1] + 1])
        wrapped = FirstDecision(model, len(enc.input_ids), ranges, prefer_passages)
        cache = None
        for chunk in torch.tensor([enc.input_ids], device=device).split(1024, dim=1):
            out = wrapped(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        d.require(wrapped.fires == 1, "Addressed reader did not fire exactly once")
        logits = out.logits[0, -1].float()
        values = []
        for letter in d.LETTERS:
            ids = [tokenizer.encode(form, add_special_tokens=False) for form in (letter, " " + letter)]
            aliases = sorted({item[0] for item in ids if len(item) == 1})
            values.append(float(torch.logsumexp(logits[aliases], 0)))
        views.append(dict(order=order, logits=values, prompt_sha256=d.text_sha(prompt),
                          input_tokens=len(enc.input_ids), ranges=ranges))
    return views


def capture_search(uid, parsed, native, call):
    projected = {"layout": "four_options" if parsed else "unparsed", "native": native_receipt(native)}
    letters = d.candidate_pair(projected, d.native_letter(projected))
    if not letters:
        return None
    q, options, _ = parsed
    notes = {a: f"Proposed option {letter}. {options[d.LETTERS.index(letter)]}"
             for a, letter in zip(("B", "C"), letters, strict=True)}
    packet = dict(id=uid, question=q, notes=notes)
    search = {}
    for role in ("forward", "reverse", "blind"):
        pkt = dict(packet, notes={"A": q}) if role == "blind" else packet
        search[role] = dict(packet=pkt, receipt=call(role, pkt))
    blind = search["blind"]["receipt"]
    search["match"] = None
    if blind["status"] == "returned" and blind["value"].strip():
        check_content(blind["value"])
        pkt = dict(packet, question=q + JOIN + blind["value"])
        search["match"] = dict(packet=pkt, receipt=call("match", pkt))
    return search


def generate(args, case, parsed, plans):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from residual_assembly.backends.qwen35.engine import Engine
    from residual_assembly.backends.qwen35.search import _execute
    from residual_assembly.backends.qwen35.search_native import NativeSearch

    verified_checkpoint(args.checkpoint)
    d.require({k: version(k) for k in VERSIONS} == VERSIONS, "Historical runtime versions differ")
    d.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Native sampling requires BF16 CUDA")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model, info = Qwen3_5ForCausalLM.from_pretrained(args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                      local_files_only=True, output_loading_info=True)
    d.require(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")), "Incomplete checkpoint")
    model.eval().requires_grad_(False).to("cuda")
    with torch.inference_mode():
        native = native_draw(model, tok, case, args.seed, args.eos_mode)
        views = rotation_views(model.to(args.rank_device), tok, parsed, args.rank_device)
        rotations = dict(id=case["id"], source_sha256=d.text_sha(case["prompt"]), model_manifest=d.MODEL, views=views)
        rotation_sha256 = canonical_sha(rotations)
        del model
        search_engine = None

        def call(role, pkt):
            nonlocal search_engine
            if search_engine is None:
                search_engine = NativeSearch(Engine(args.checkpoint))
            return _execute(plans[role], pkt, search_engine)

        search = capture_search(case["id"], parsed, native, call)
    return dict(case=case, native=native, search=search, rotations=rotations), rotation_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--check", action="store_true", help="parse case and compile four programs only")
    parser.add_argument("--checkpoint", type=Path, help="local pinned Qwen3.5-4B directory")
    parser.add_argument("--seed", type=int, help="explicit native sampling seed, independent of the case identifier")
    parser.add_argument("--rank-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eos-mode", choices=("historical-config", "model-and-tokenizer"),
                        default="historical-config", help="native stopping convention; default matches the archived sampler")
    args = parser.parse_args()
    case = load_json(args.case)
    parsed = public_case(case)
    plans = search_programs()
    if args.check:
        print(json.dumps(dict(steps={k: len(v) for k, v in plans.items()}, parsed=bool(parsed), model_calls=0)))
        return
    if args.checkpoint is None or args.seed is None or not 0 <= args.seed < 2**32:
        parser.error("generation requires --checkpoint and a 32-bit unsigned --seed")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="2")
    bundle, seal = generate(args, case, parsed, plans)
    print(json.dumps(prepare(bundle, rotation_sha256=seal), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
