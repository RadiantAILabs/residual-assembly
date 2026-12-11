"""Offline livecode policy ports. The shared runtime supplies only the Port type."""
from residual_assembly.runtime.policy import Port

from .livecode_trust import authenticate, materialize
from .livecode_middle import native_answer, stalled_prefix, historical_writer, window_contract, highest_mass, matched_writer
from .livecode_public import (publisher_source, inverse_proposal, inverse_read, inverse_public_pass, index_base,
                              index_options, public_example_survivors, menu_read, first_passing_edit, conflict_safe_union)

PORTS = {
    "authenticate": Port(("json",), "json", authenticate),
    "native_answer": Port(("json",), "json", native_answer),
    "stalled_prefix": Port(("json",), "bool", stalled_prefix),
    "historical_writer": Port(("json","bool","json"), "json", historical_writer),
    "window_contract": Port(("json","bool"), "bool", window_contract),
    "highest_mass": Port(("json","bool"), "int", highest_mass),
    "matched_writer": Port(("json","bool","int","json"), "json", matched_writer),
    "publisher_source": Port(("json","json"), "json", publisher_source),
    "inverse_proposal": Port(("json","json"), "json", inverse_proposal),
    "inverse_read": Port(("json","json"), "bool", inverse_read),
    "inverse_public_pass": Port(("json","json","json","json"), "json", inverse_public_pass),
    "index_base": Port(("json","json","json"), "json", index_base),
    "index_options": Port(("json","json"), "json", index_options),
    "public_example_survivors": Port(("json","json"), "json", public_example_survivors),
    "menu_read": Port(("json","json"), "json", menu_read),
    "first_passing_edit": Port(("json","json","json","json"), "json", first_passing_edit),
    "conflict_safe_union": Port(("json","json","json"), "json", conflict_safe_union),
    "materialize": Port(("json","json"), "text", materialize),
}
