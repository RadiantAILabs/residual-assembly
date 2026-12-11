"""Signatures of the host evidence operations and the joint Qwen receiver."""

from dataclasses import dataclass
from types import MappingProxyType

DOCUMENT_COORDINATES = "original document, zero-based half-open Unicode code-point ranges"


@dataclass(frozen=True, slots=True)
class EvidenceOperator:
    name: str
    statement: str
    inputs: tuple[str, ...]
    output: str
    executor: str


SUBJECT = EvidenceOperator("evidence.subject", "bind subject",
                           ("question", "document", "question_spans", "document_span"),
                           "grounded name or null", "host")
STATUS = EvidenceOperator("evidence.status", "select status evidence",
                          ("request", "operand", "observation", "mode", "cutoffs"),
                          "role evidence and native site decisions", "host")
HANDOFF = EvidenceOperator("evidence.handoff", "handoff selected sentences",
                           ("request", "ordered_roles", "selections", "encoding"),
                           "ordered_spans and original-document witnesses", "host")
FIELD = EvidenceOperator("evidence.field", "reconcile fields", ("role", "quotes", "field"),
                         "typed field decision and donor reference", "host")
RECEIVE = EvidenceOperator("evidence.receive", "emit joint answer",
                           ("request", "ordered_spans", "verified role donors"),
                           "free greedy joint stream or abstention", "deployment")

EVIDENCE_OPERATORS = MappingProxyType({
    op.name: op for op in (SUBJECT, STATUS, HANDOFF, FIELD, RECEIVE)
})
