"""Conditional composition of the ordinary four-field readers in the two pinned archives."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .primary import question_operands as primary
from .earlier import question_operands as earlier
from .earlier.question_operands import canonical_for_source, cite, offsets

PRIMARY = "ddada3b16d714bcac439c0ae34118d814dd883332c1584ed17352415c57a761e"
EARLIER = "ebe46cfe69903ec1413f519ac772626657c6070d9834e25995ba4fd1913e633c"
STAGES = (
    "read the original request with the frozen frame proposer",
    "return its ordinary result when its actual order is present",
    "on an empty order read the same input with the frozen request argument reader",
    "emit its actual arguments and witnesses or abstain when its order is empty",
)


@lru_cache(maxsize=1)
def inspect_plan():
    plan = Path(__file__).with_name("route.ra").read_bytes()
    if plan.decode().splitlines() != ["target qwen.question_operands", *STAGES]:
        raise ValueError("unsupported conditional order plan")
    return dict(target="qwen.question_operands", stages=STAGES, plan_sha256=sha256(plan).hexdigest(),
                primary_sha256=PRIMARY, earlier_sha256=EARLIER, primary=primary.inspect_plan(),
                earlier=earlier.inspect_plan())


def _earlier_frame(question, first, op):
    """Index only the earlier reader's returned layout and its two native rankings."""
    layout = op["request_layout"]
    owners = []
    spans = set()
    index = None
    if layout is not None:
        row = dict(layout=layout, rankings=op["role_order_ranking"])
        owners.append(dict(regions=layout["regions"], paragraphs=[], layouts=[row]))
        spans.update(map(tuple, layout["regions"]))
        spans.update(map(tuple, layout["arguments"]))
        for ranking in row["rankings"]:
            spans.update(tuple(site["chars"]) for site in ranking["original_phrases"])
        index = 0

    return dict(owners=owners, owner=index, layout=index, assignment=index, problem=op["order_problem"],
                citations=[cite(question, span) for span in sorted(spans)],
                route=dict(primary_sha256=PRIMARY, fallback_sha256=EARLIER,
                           selected_sha256=EARLIER if op["ordered_roles"] else None,
                           primary_order=first["ordered_roles"], primary_problem=first["order_problem"],
                           primary_frame=first["request_frame"]))


def _route(first_result, retry, question, *, full):
    first = first_result["operands"] if full else first_result
    if first["ordered_roles"] != []:
        return first_result
    result = retry()
    op = result["operands"] if full else result
    frame = op["request_frame"] = _earlier_frame(question, first, op)
    if full:
        p = result["provenance"]
        p["request_owner"] = [cite(question, span) for span in (op["request_layout"] or {}).get("regions", [])]
        p["request_paragraphs"] = []
        material = [result["public"], result["downstream"], p, frame]
        encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        result["proposal_sha256"] = sha256(encoded.encode()).hexdigest()
    return result


def parse(question, notes):
    inspect_plan()
    first = primary.parse(question, notes)
    return _route(first, lambda: earlier.parse(question, notes), question, full=False)


def bind_operands(*, doc_id, document, question, candidates):
    inspect_plan()
    raw = dict(doc_id=doc_id, document=document, question=question, candidates=candidates)
    first = primary.bind_operands(**raw)
    return _route(first, lambda: earlier.bind_operands(**raw), question, full=True)


def propose(*, doc_id, document, question, candidates):
    record = bind_operands(doc_id=doc_id, document=document, question=question, candidates=candidates)
    op = record["operands"]
    return dict(doc_id=doc_id, document_sha256=record["document_sha256"], question_sha256=record["question_sha256"],
                **record["downstream"], provenance=record["provenance"], frame=op["request_frame"],
                proposal_sha256=record["proposal_sha256"], order_problem=op["order_problem"])
