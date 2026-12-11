"""Fixed four-field adapter for the whole-name and conditional order readers."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import subject, readout
from .subject import canonical_for_source, cite, offsets

# The three frozen readout.py files are byte-identical, including their
# tokenizer and prototype definitions. Keep the historical public readout port.
for _branch in ("primary", "earlier"):
    sys.modules[f"{__name__}.order.{_branch}.question_operands.readout"] = readout
from . import order

SUBJECT = "fe2676208c9a32e7b25625d0e96e33c97d67f15d6cd56139a6e8841fd73a60a3"
ORDER = "8497018838959e840e90ce881d4fa7f81b67583c4f10417681a274aee8a844d3"
STAGES = (
    "read doc_id document question candidates from the original request",
    "bind subject and original name witnesses with subject.question_operands",
    "bind requested roles and original field witnesses with order.route",
    "emit both selections and render the canonical source question when both are bound",
)
NAME_FIELDS = ("subject", "subject_chars", "subject_word_spans", "subject_ranking", "subject_problem",
               "subject_in_notes", "subject_construction", "subject_intervals", "grounding")


@lru_cache(maxsize=1)
def inspect_plan():
    plan = Path(__file__).with_name("combined.ra").read_bytes()
    if plan.decode().splitlines() != ["target qwen.question_operands", *STAGES]:
        raise ValueError("unsupported combined operand plan")
    return dict(target="qwen.question_operands", release="combined-operands", stages=STAGES,
                plan_sha256=sha256(plan).hexdigest(), roles=["status", "weekday"],
                coordinates=subject.inspect_plan()["coordinates"],
                subject_archive_sha256=SUBJECT, order_archive_sha256=ORDER,
                subject=subject.inspect_plan(), order=order.inspect_plan())


def combine(names, fields):
    return {**fields, **{key: names[key] for key in NAME_FIELDS}}


def parse(question, notes):
    """Source adapter on the original question and the caller's ordered note slices."""
    inspect_plan()
    notes = list(notes)
    return combine(subject.parse(question, notes), order.parse(question, notes))


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(data.encode()).hexdigest()


def bind_operands(*, doc_id, document, question, candidates):
    inspect_plan()
    raw = dict(doc_id=doc_id, document=document, question=question, candidates=candidates)
    names = subject.bind_operands(**raw)
    fields = order.bind_operands(**raw)
    if names["public"] != raw or fields["public"] != raw:
        raise ValueError("reader did not return the original four fields")
    op = combine(names["operands"], fields["operands"])
    proof = dict(fields["provenance"])
    for key in ("subject_question", "subject_document"):
        proof[key] = names["provenance"][key]
    downstream = dict(subject=op["subject"], ordered_roles=op["ordered_roles"],
                      source_question=canonical_for_source(op))
    frame = op["request_frame"]
    route = frame.get("route")
    original = fingerprint(raw)
    audit = dict(input="four-field original", request_sha256=original,
                 branch="earlier" if route else "primary",
                 selected_sha256=route["selected_sha256"] if route else order.PRIMARY,
                 owner=frame["owner"], layout=frame["layout"], assignment=frame["assignment"],
                 owner_chars=[s["chars"] for s in proof["request_owner"]],
                 argument_chars=[s["chars"] for s in proof["request_arguments"]],
                 role_chars=[s["chars"] for s in proof["role_question"]])
    return dict(public=raw, document_sha256=fields["document_sha256"], question_sha256=fields["question_sha256"],
                request_sha256=original, operands=op, provenance=proof, downstream=downstream, role_audit=audit,
                subject_archive_sha256=SUBJECT, order_archive_sha256=ORDER, order_proposal_sha256=fields["proposal_sha256"],
                proposal_sha256=fingerprint([raw, downstream, proof, frame]))
