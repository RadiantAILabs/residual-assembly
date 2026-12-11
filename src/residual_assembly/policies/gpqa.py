"""Typed ports for the GPQA residual assembly."""
from residual_assembly.runtime.policy import Port
from . import gpqa_decision as d

PORTS = {
    "readings": Port(("json",), "json", d.readings),
    "prior_readings": Port(("json",), "json", d.prior_readings),
    "native_letter": Port(("json",), "text", d.native_letter),
    "candidate_pair": Port(("json", "text"), "json", d.candidate_pair),
    "forward_vote": Port(("json", "json"), "text", d.forward_vote),
    "reverse_vote": Port(("json", "json"), "text", d.reverse_vote),
    "blind_prediction": Port(("json",), "text", d.blind_prediction),
    "match_prediction": Port(("json", "text", "json"), "text", d.match_prediction),
    "guard_agreement": Port(("text", "text", "text"), "bool", d.guard_agreement),
    "original_output": Port(("json", "text", "text"), "text", d.original_output),
    "rank_rotations": Port(("json",), "json", d.rank_rotations),
    "repeats_incumbent": Port(("json", "text"), "bool", d.repeats_incumbent),
    "common_second": Port(("json",), "text", d.common_second),
    "has_letter": Port(("text",), "bool", d.has_letter),
    "answer_text": Port(("text",), "text", d.answer_text),
}
