#!/usr/bin/env python3
"""Run pinned Qwen on one newly authored, reviewed benign textbook-physics question."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import shutil
import subprocess

PACKAGE = Path(__file__).resolve().parent
HEADER = ("Answer the following multiple choice question. The last line of your response should be "
          "in the following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').")


def raw_case(item):
    from prepare import d, parse
    d.fields(item, "id", "question", "choices")
    uid, question, choices = item["id"], item["question"], item["choices"]
    if not (isinstance(uid, str) and uid.strip() and isinstance(question, str) and question.strip()
            and isinstance(choices, list) and len(choices) == 4
            and all(isinstance(c, str) and c.strip() for c in choices)):
        raise ValueError("Expected a nonempty id, physics question and four ordered choice strings")
    options = "\n".join(f"{letter}: {choice}" for letter, choice in zip("ABCD", choices, strict=True))
    prompt = f"{HEADER}\n\n{question}\n{options}"
    parsed = parse("gpqa_diamond", prompt)
    if parsed and (parsed[0] != question.strip() or parsed[1] != [c.strip() for c in choices]):
        raise ValueError("Option delimiters conflict with supplied choice order")
    return dict(id=uid, benchmark="gpqa_diamond", prompt=prompt)


def at_tokenizer_eos_budget(native):
    # The executed GPQA sampler can exhaust its budget exactly on the distinct chat terminator.
    return native["stop"] == "length" and native["token_ids"][-1:] == [248046]


def native_reading(native):
    from prepare import MENTION, d, native_receipt
    if not at_tokenizer_eos_budget(native):
        return native_receipt(native, opaque=False)
    # The original projector treats this particular last token as an EOS for both transports.
    # This path is for direct observations from our config-EOS-only sampler.
    tokens = native["token_ids"]
    d.require(len(tokens) == 32768 and 248044 not in tokens and
              native["raw_generation"].endswith("<|im_end|>"), "Invalid native budget boundary")
    thought, boundary, answer = native["raw_generation"].partition("</think>")
    text = native["prediction"]
    d.require(text == (answer.lstrip() if boundary else ""), "Native answer channel differs")
    return dict(markers=d.answer_markers(text), mentions=[m for m in MENTION.findall(thought) if m in d.LETTERS],
                thinking_closed=bool(boundary), sha256=d.text_sha(text), text=text)


def routing(case, native):
    from prepare import d, parse
    parsed = parse("gpqa_diamond", case["prompt"])
    pre = dict(layout="four_options" if parsed else "unparsed", native=native_reading(native))
    pair = d.candidate_pair(pre, d.native_letter(pre))
    if not pair:
        return pre, None
    question, choices, _ = parsed
    notes = {addr: f"Proposed option {label}. {choices[d.LETTERS.index(label)]}"
             for addr, label in zip("BC", pair, strict=True)}
    return pre, dict(id=case["id"], question=question, notes=notes)


def collect(case, backend):
    from prepare import JOIN, canonical_sha
    native = backend.native(case)
    _, packet = routing(case, native)
    search = None
    if packet:
        question = packet["question"]

        def capture(program, request):
            return dict(packet=request, receipt=backend.call(program, request))

        forward = capture("gpqa-comparison", packet)
        reverse = capture("gpqa-reversed", packet)
        blind = capture("gpqa-prediction-long", dict(packet, notes={"A": question}))
        prediction = blind["receipt"]
        match = None
        if prediction["status"] == "returned" and prediction["value"].strip():
            match = capture("gpqa-match", dict(packet, question=question + JOIN + prediction["value"]))
        search = dict(forward=forward, reverse=reverse, blind=blind, match=match)
    rotations = backend.rotations(case)
    rotation_sha = canonical_sha(rotations)
    return dict(case=case, native=native, search=search, rotations=rotations), rotation_sha


def write_json(path, value):
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staging = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def project_live(bundle, rotation_sha):
    from inspect import signature
    from prepare import canonical_sha, d, guard_receipts, prepare, view_receipt
    d.require(canonical_sha(bundle["rotations"]) == rotation_sha, "Detached rotation receipt differs")
    if not at_tokenizer_eos_budget(bundle["native"]):
        if "rotation_sha256" in signature(prepare).parameters:
            return prepare(bundle, rotation_sha256=rotation_sha)
        return prepare(bundle)
    # Use the same guard and view projectors for the legitimate config-EOS budget edge.
    case, ranks = bundle["case"], bundle["rotations"]
    pre, packet = routing(case, bundle["native"])
    row = dict(**pre, schema=d.SCHEMA, model_manifest=d.MODEL, source_sha256=d.text_sha(case["prompt"]),
               guard=guard_receipts(packet, bundle["search"]) if packet else None, views=view_receipt(ranks))
    return {"row": d.readings(row)}


def finish(bundle, rotation_sha, directory, model, policy, runner):
    write_json(directory / "rotation-seal.json", {"rotation_sha256": rotation_sha})
    write_json(directory / "capture.json", bundle)
    prompt_file = directory / "row.json"
    write_json(prompt_file, project_live(bundle, rotation_sha))
    command = [runner, str(policy), "--model", str(model), "--prompt-file", str(prompt_file)]
    response = json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))
    write_json(directory / "policy-result.json", response)
    return dict(id=bundle["case"]["id"], native=bundle["native"]["prediction"], ra=response["value"],
                observations=str(prompt_file))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("item", type=Path, help="local JSON containing id, question, choices (A-D order)")
    p.add_argument("--model", type=Path, required=True, help="offline pinned Qwen3.5-4B checkpoint directory")
    p.add_argument("--out", type=Path, required=True, help="new local directory for observations and CLI output")
    args = p.parse_args()
    from prepare import load_json
    from live_support.checkpoint import Backend, Checkpoint
    case = raw_case(load_json(args.item))
    policy = (PACKAGE / "policy.tqc").resolve(strict=True)
    runner = shutil.which("ra-run")
    if not runner:
        p.error("Install the policy-enabled core and put ra-run on PATH")
    from residual_assembly.compiler import load_plan
    plan = load_plan(policy)
    if plan.get("policy") != "gpqa" or plan.get("inputs") != {"row": "json"}:
        p.error("Expected the installed GPQA row policy")
    out = args.out.resolve()
    if out.exists():
        p.error("--out must be a new directory")
    with Checkpoint(args.model, PACKAGE) as warm:
        out.mkdir(mode=0o700, parents=True)
        write_json(out / "warm.json", warm.info)
        bundle, rotation_sha = collect(case, Backend(warm))
        result = finish(bundle, rotation_sha, out, warm.model, policy, runner)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
