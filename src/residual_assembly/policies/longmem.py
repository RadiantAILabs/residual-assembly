"""Typed LongMemEval policy ports. Model dependencies load on the first reached call."""
from importlib import import_module

from residual_assembly.runtime.policy import Port


def _port(name, inputs, output):
    def run(*args):
        operations = import_module("._longmem.operations", __package__)
        return getattr(operations, name)(*args)
    return Port(inputs, output, run)


PORTS = {
    name: _port(name, inputs, output) for name, inputs, output in (
        ("oracle", ("json",), "json"),
        ("native_generation", ("json", "json"), "text"),
        ("native_final", ("text",), "text"),
        ("prior_evidence", ("json",), "json"),
        ("gated_scalar", ("json",), "json"),
        ("no_field", ("json",), "json"),
        ("historical_measure", ("json",), "bool"),
        ("scalar_read", ("json",), "json"),
        ("scalar_quote", ("json", "json"), "text"),
        ("scalar_admissible", ("json", "json", "text"), "bool"),
        ("stripped_empty", ("text",), "bool"),
        ("user_turns", ("json",), "json"),
        ("present_measure", ("json", "json"), "bool"),
        ("user_read", ("json", "json"), "json"),
        ("sole_witness", ("json", "json", "json"), "json"),
        ("has_citation", ("json",), "bool"),
        ("source_span", ("json", "json"), "text"),
        ("current_value_check", ("json", "json", "json", "text"), "json"),
        ("unique_yes", ("json",), "bool"),
    )
}
