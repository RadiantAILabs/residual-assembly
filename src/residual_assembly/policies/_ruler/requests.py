"""Source-only host operations. Intervals are half-open and ordinals are one-based."""
import hashlib
import json

from . import fwe
from .checkpoint import MANIFEST
from .reader import retrieve

TASKS = tuple(("niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 "
               "niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2").split())


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def check_row(row):
    required = {"task", "input", "answer_prefix"}
    if (not isinstance(row, dict) or not required <= row.keys() <= required | {"seed", "samples", "native_decoder"}
            or row["task"] not in TASKS or not all(isinstance(row[k], str) for k in required)
            or not row["input"]):
        raise ValueError("Expected RULER task, input and answer_prefix")
    if row.get("native_decoder", "both_eos") not in ("model_eos", "both_eos"):
        raise ValueError("Unknown native decoder stop convention")
    if "samples" in row and (not isinstance(row["samples"], dict)
                             or set(row["samples"]) - {"native", "top8"}):
        raise ValueError("Expected named generation token tapes")
    if "seed" in row and (type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32):
        raise ValueError("Expected an unsigned 32-bit sampling seed")


def source_digest(row):
    return digest(canonical({k: v for k, v in row.items() if k != "samples"}))


def generation_request(row, mode):
    check_row(row)
    source = row["input"]
    spans, documents = [], []
    if mode == "top8":
        if row["task"] not in ("qa_1", "qa_2"):
            return None
        selection = retrieve(source)
        if selection is None:
            raise ValueError("Top-eight reader needs RULER document headers and question")
        source, spans, documents = selection
    binding = source_digest(row)
    seed = row.get("seed")
    if seed is None:
        seed = int(binding[:8], 16)
    request = dict(kind=mode, row_sha256=binding, seed=seed, user=source,
                   prefix=row["answer_prefix"].strip(), spans=[list(pair) for pair in spans],
                   documents=documents)
    request["eos_ids"] = ([248044] if mode == "native" and row.get("native_decoder") == "model_eos"
                          else [248044, 248046])
    request["checkpoint_manifest"] = MANIFEST
    request["sampler_sha256"] = ("09bb06729ad804691c9f2634f4f478c36f0fcc5d43200bb2813e4a36eb6c98b2"
                                 if request["eos_ids"] == [248044] else
                                 "f910b16fb567e91d6ce5bd0994aac98df2e639c3765e5c676651350ac8342523")
    if mode in row.get("samples", {}):
        request["sample"] = row["samples"][mode]
    return request


def native_request(row):
    return generation_request(row, "native")


def reader_request(row):
    return generation_request(row, "top8")


def copy_ticket(row, native):
    if row["task"] != "fwe":
        return None
    source, answer = row["input"].encode(), native.encode()
    case = fwe.census(source, answer)
    if not fwe.eligible(case):
        return None
    legal = fwe.unit_cards(case)
    if len(legal) != 1:
        return None
    card, = legal
    board, anchor, _ = fwe.table(case)
    return dict(kind="copy", row_sha256=source_digest(row), native_sha256=digest(answer),
                board=board, anchor=anchor, ordinal=case["cards"].index(card) + 2, case=case,
                card=card, source=row["input"])


def splice_word(row, native, ticket, emitted):
    return fwe.splice(ticket["case"], row["input"].encode(), native.encode(), ticket["card"],
                      emitted.encode()[1:-1]).decode()
