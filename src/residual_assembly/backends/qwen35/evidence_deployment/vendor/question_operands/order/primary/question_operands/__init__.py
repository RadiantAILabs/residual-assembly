"""Four-field request-frame callable, preserving the pinned participant and source adapter."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from . import legacy
from .legacy import canonical_for_source, cite, offsets
from .proposals import choose
import json

STAGES = (
    "bind the participant with the pinned note-grounded reader",
    "retain both pinned inventories of governed argument pairs",
    "propose paragraphs and nested clause layouts from original punctuation and independent role witnesses",
    "rank owners by local discourse structure topic and field-specific support",
    "compare both numerical assignments within each proposed delivery sequence",
    "adjudicate tied layouts by field witnesses attachment and grounded segmentation",
    "emit the original subject coordinates and the selected request evidence",
)


@lru_cache(maxsize=1)
def inspect_plan():
    data = Path(__file__).with_name("frame.ra").read_bytes()
    if data.decode().splitlines() != ["target qwen.question_operands", *STAGES]:
        raise ValueError("unsupported request-frame plan")
    return dict(target="qwen.question_operands", stages=STAGES, plan_sha256=sha256(data).hexdigest(),
                participant_plan=legacy.inspect_plan()["plan_sha256"], roles=["status", "weekday"])


def replace_order(question, op, notes):
    inspect_plan()
    result = dict(op)
    result.update(choose(question, op, notes))
    result["scope"] = "raw question clause proposals and numerical assignment within sequenced arguments"
    return result


def parse(question, notes):
    return replace_order(question, legacy.parse(question, notes), notes)


def bind_operands(*, doc_id, document, question, candidates):
    record = legacy.bind_operands(doc_id=doc_id, document=document, question=question, candidates=candidates)
    bounds = [(s["start"],s["end"]) if isinstance(s,dict) else s for s in candidates]
    op = replace_order(question, record["operands"], [document[a:b] for a,b in bounds])
    record["operands"] = op
    p = record["provenance"]
    p["request_arguments"] = [cite(question,s) for s in (op["request_layout"] or {}).get("arguments",[])]
    frame = op["request_frame"]
    owner = frame["owners"][frame["owner"]] if frame["owner"] is not None else {}
    p["request_owner"] = [cite(question,s) for s in owner.get("regions",[])]
    p["request_paragraphs"] = [cite(question,s) for s in owner.get("paragraphs",[])]
    p["role_question"] = []
    if op["role_order_ranking"]:
        best = op["role_order_ranking"][0]
        p["role_question"] = [dict(role=r, **cite(question, s["chars"]))
                              for r,s in zip(best["roles"], best["original_phrases"],strict=True)]
    record["downstream"] = dict(subject=op["subject"], ordered_roles=op["ordered_roles"],
                                source_question=canonical_for_source(op))
    material = [record["public"],record["downstream"],p,op["request_frame"]]
    encoded = json.dumps(material, sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False)
    record["proposal_sha256"] = sha256(encoded.encode()).hexdigest()
    return record


def propose(**request):
    """Proposal only. No note selection, native generation or writer call."""
    r = bind_operands(**request)
    return dict(doc_id=request["doc_id"], document_sha256=r["document_sha256"],
                question_sha256=r["question_sha256"], **r["downstream"], provenance=r["provenance"],
                frame=r["operands"]["request_frame"], proposal_sha256=r["proposal_sha256"], order_problem=r["operands"]["order_problem"])
