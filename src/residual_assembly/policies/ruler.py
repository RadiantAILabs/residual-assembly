"""Typed RULER host and model ports."""
from residual_assembly.runtime.policy import Port

from ._ruler import adapters, requests
from ._ruler.refusal import refusal


def qa(row):
    return row["task"] in ("qa_1", "qa_2")


PORTS = {
    "native_request": Port(("json",), "json", requests.native_request),
    "sample_completion": Port(("json",), "text", adapters.sample),
    "uses_reader": Port(("json",), "bool", qa),
    "is_qa_two": Port(("json",), "bool", lambda row: row["task"] == "qa_2"),
    "reader_request": Port(("json",), "json", requests.reader_request),
    "singleton_ticket": Port(("json", "text"), "json", requests.copy_ticket),
    "has_ticket": Port(("json",), "bool", lambda ticket: ticket is not None),
    "both": Port(("bool", "bool"), "bool", lambda a, b: a and b),
    "either": Port(("bool", "bool"), "bool", lambda a, b: a or b),
    "qwen_read": Port(("json",), "json", adapters.read_stage),
    "observed_text": Port(("json",), "text", lambda obs: obs["text"]),
    "literal_refusal": Port(("text",), "bool", refusal),
    "copy_verified": Port(("json",), "bool", lambda obs: obs["passed"]),
    "splice_word": Port(("json", "text", "json", "text"), "text", requests.splice_word),
}
