#!/usr/bin/env python3
"""Project captured Qwen calls on a benign four-option case to the policy entrypoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from upstream.guard.options import parse
from upstream.guard.search_prompts import scorer_prompts, stage_prompt

ROOT = Path(__file__).resolve().parent
try:
    from residual_assembly.policies import gpqa_decision as d
except ModuleNotFoundError as error:
    # The unpacked two-subtree delivery also supports a stdlib-only replay.
    if error.name != "residual_assembly" or not (ROOT.parent / "core/src").is_dir():
        raise
    sys.path.insert(0, str(ROOT.parent / "core/src"))
    from residual_assembly.policies import gpqa_decision as d

MENTION = re.compile(r"(?i:\b(?:the (?:correct|best|final) (?:answer|option|choice)|(?:my|the) answer)\s+(?:is|would be|should be|must be)\s+(?:(?:option|choice)\s+)?)\(?([A-J])\)?(?![A-Za-z])")
JOIN = "\n\nIndependent prediction from Qwen before seeing the options: "


def unique(pairs):
    result = {}
    for key, value in pairs:
        d.require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def load_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def native_receipt(n, opaque=True):
    d.require(n["arm"] == "ordinary" and n["benchmark"] == "gpqa_diamond" and n["hook"] is None
              and n["model_manifest"] == d.MODEL and n["reasoning_enabled"] is True,
              "Expected the unhooked posttrained GPQA native")
    settings = n["settings"]
    d.require(type(settings) is dict and type(settings.get("seed")) is int and 0 <= settings["seed"] < 2**32
              and settings == dict(seed=settings["seed"], temperature=1.0, top_p=0.95, top_k=20,
                                   presence_penalty=1.5, max_new_tokens=32768), "Native sampling settings differ")
    tokens = n["token_ids"]
    d.require(type(tokens) is list and 0 < len(tokens) <= 32768 and all(
        type(t) is int and 0 <= t < 248320 for t in tokens), "Invalid native token stream")
    raw = n["raw_generation"]
    stops = {248044: "<|endoftext|>", 248046: "<|im_end|>"}
    if "native_stop_ids" in n:
        declared = n["native_stop_ids"]
        d.require(declared in ([248044], [248044, 248046]), "Unknown native stopping convention")
        stops = {token: stops[token] for token in declared}
        d.require(not any(token in stops for token in tokens[:-1]), "Tokens follow a declared native stop")
    if n["stop"] == "eos":
        suffix = stops.get(tokens[-1])
        d.require(suffix and raw.endswith(suffix), "Native stop token/decoded suffix differ")
        decoded = raw[:-len(suffix)]
    else:
        d.require(n["stop"] == "length" and len(tokens) == 32768 and tokens[-1] not in stops,
                  "Invalid length-limited native")
        decoded = raw
    thinking, boundary, final = decoded.partition("</think>")
    text = n["prediction"]
    d.require((final.lstrip() if boundary else "") == text, "Native channel and prediction bytes differ")
    native = dict(markers=d.answer_markers(text),
                  mentions=[l for l in MENTION.findall(thinking) if l in d.LETTERS],
                  thinking_closed=bool(boundary), sha256=d.text_sha(text))
    if not opaque:
        native["text"] = text
    return native


def source(text):
    return dict(sha256=d.text_sha(text), chars=len(text))


def step(receipt, op, name):
    (value,) = [s for s in receipt["trace"] if s["op"] == op and s.get("name") == name]
    return value


def yes_no(receipt, name, packet):
    read = step(receipt, "read", name)
    facts = [receipt["artifacts"][k] for k in read["using"]]
    labels = {f["name"]: f["value"] for f in facts}
    relation = re.sub(r"\{(\w+)\}", lambda m: labels[m[1]], read["key"])
    prefix, suffixes = scorer_prompts(packet["question"], facts, relation, packet["notes"])
    d.require(read["prompt"] == stage_prompt(packet["question"], read["question"], facts, packet["notes"])
              and read["selection"]["prefix"] == prefix and read["selection"]["suffixes"] == suffixes,
              "Binary relation read disagrees with its packet")
    candidates = read["selection"]["candidates"]
    d.require([c["label"] for c in candidates] == ["B", "C"]
              and [c["index"] for c in candidates] == [0, 1], "Wrong relation candidate order")
    return [[c["yes"], c["no"]] for c in candidates]


def returned(receipt):
    if receipt["status"] == "returned":
        return True
    d.require(receipt["status"] in ("empty", "invalid"),
              "Unknown upstream search status")
    return False


def order_receipt(receipt, packet):
    if not returned(receipt):
        return None
    reads = receipt["artifacts"]
    writer = step(receipt, "write", "answer")
    ground_step = step(receipt, "ground", "condition")
    cond = reads["condition"]
    where = cond["value_span"]
    original = cond["source_text"]
    refs = reads["candidates"]["sources"]
    d.require(writer["sources"] == refs and writer["value"] == receipt["value"],
              "Writer payload or collected notes differ")
    sources = []
    for ref in refs:
        artifact = reads[ref["name"]]
        addr = ref["address"]
        d.require(artifact["address"] == addr and artifact["source_text"] == packet["notes"][addr]
                  and ref["text"] == packet["notes"][addr], "Unbound writer source")
        sources.append(dict(role=ref["name"], source_sha256=d.text_sha(ref["text"]), note_chars=ref["note_chars"]))
    token_ids = writer["answer_token_ids"]
    payload = writer["value"].strip()
    rival = step(receipt, "read", "rival")["selection"]["candidates"]
    d.require([c["label"] for c in rival] == ["B", "C"], "Wrong unread vocabulary")
    return dict(first_yes_no=yes_no(receipt, "first", packet),
                unread_logits=[c["logit"] for c in rival], writer_sources=sources,
                ground=dict(op=ground_step["op"], status=ground_step["status"], address=cond["address"],
                            source_sha256=d.text_sha(original), span=where,
                            slice_fold_sha256=None if where is None else d.text_sha(original[slice(*where)].casefold()),
                            value_fold_sha256=d.text_sha(cond["value"].casefold())),
                writer=dict(letter_bytes=list(payload.encode("ascii")) if payload in d.LETTERS else [],
                            single_token=token_ids[0] if len(token_ids) == 1 else None))


def guard_receipts(packet, search):
    """Validate packets at the actual four call boundaries, then drop their text."""
    d.fields(search, "forward", "reverse", "blind", "match")
    uid, q, notes = packet["id"], packet["question"], packet["notes"]
    d.require(list(notes) == ["B", "C"], "Expected the sorted two-note routing table")

    def capture(name, expected):
        call = search[name]
        d.fields(call, "packet", "receipt")
        d.require(call["packet"] == expected and call["receipt"]["id"] == uid, "Call parent differs")
        return call["receipt"]

    forward = order_receipt(capture("forward", packet), packet)
    reverse = order_receipt(capture("reverse", packet), packet)
    blind_raw = capture("blind", dict(packet, notes={"A": q}))
    blind, match = None, None
    if returned(blind_raw):
        setup = step(blind_raw, "read", "setup")
        d.require(setup["prompt"] == stage_prompt(q, setup["question"], [], {"A": q}),
                  "Independent prediction did not read the question-only packet")
        value = step(blind_raw, "write", "prediction")["value"]
        d.require(value == blind_raw["value"], "Blind generation payload differs")
        blind = dict(question_sha256=d.text_sha(q), prediction_sha256=d.text_sha(value),
                     nonblank_chars=len(value.strip()))
        if value.strip():
            matched = capture("match", dict(packet, question=q + JOIN + value))
            if returned(matched):
                match = dict(prediction_sha256=d.text_sha(value),
                             note_sha256=[d.text_sha(notes[a]) for a in ("B", "C")],
                             yes_no=yes_no(matched, "proposal", search["match"]["packet"]))
        else:
            d.require(search["match"] is None, "Unexpected match for blank prediction")
    else:
        d.require(search["match"] is None, "Unexpected match without a blind prediction")
    return dict(question=source(q), notes=[source(notes[a]) for a in ("B", "C")],
                forward=forward, reverse=reverse, blind=blind, match=match)


def view_receipt(value):
    return [{k: v[k] for k in ("order", "logits", "prompt_sha256", "input_tokens", "ranges")}
            for v in value["views"]]


def prepare(bundle, opaque=False, *, rotation_sha256):
    d.fields(bundle, "case", "native", "rotations", "search")
    case, n, ranks = bundle["case"], bundle["native"], bundle["rotations"]
    d.digest(rotation_sha256)
    d.require(canonical_sha(ranks) == rotation_sha256, "Detached rotation receipt fingerprint differs")
    d.fields(case, "id", "benchmark", "prompt")
    d.require(case["benchmark"] == n["benchmark"] == "gpqa_diamond"
              and case["id"] == n["id"] == ranks["id"] and canonical_sha(case) == n["case_sha256"]
              and ranks["model_manifest"] == n["model_manifest"] and ranks["source_sha256"] == d.text_sha(case["prompt"]),
              "Captured parents disagree")
    parsed = parse("gpqa_diamond", case["prompt"])
    if parsed:
        d.require(len(parsed[1]) == 4, "Four original options required")
    row = dict(schema=d.SCHEMA, model_manifest=d.MODEL, source_sha256=ranks["source_sha256"],
               layout="four_options" if parsed else "unparsed", native=native_receipt(n, opaque),
               guard=None, views=view_receipt(ranks))
    pair = d.candidate_pair(row, d.native_letter(row))
    if pair:
        q, opts, _ = parsed
        notes = {a: f"Proposed option {l}. {opts[d.LETTERS.index(l)]}" for a, l in zip("BC", pair, strict=True)}
        row["guard"] = guard_receipts(dict(id=n["id"], question=q, notes=notes), bundle["search"])
    else:
        d.require(bundle["search"] is None, "Unexpected guard call bundle")
    d.readings(row)
    d.forward_vote(row, pair)
    d.reverse_vote(row, pair)
    return {"row": row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captured_bundle", type=Path)
    p.add_argument("--rotation-sha256", required=True, help="independently held canonical JSON digest from the rotation reader")
    p.add_argument("--sha256", help="expected SHA-256 of the complete capture, supplied by its custodian")
    p.add_argument("--opaque", action="store_true", help="retain only the SHA-256 of native answer bytes")
    args = p.parse_args()
    raw = args.captured_bundle.read_bytes()
    if args.sha256:
        d.require(hashlib.sha256(raw).hexdigest() == args.sha256, "Capture fingerprint differs")
    result = prepare(json.loads(raw, object_pairs_hook=unique), args.opaque, rotation_sha256=args.rotation_sha256)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
