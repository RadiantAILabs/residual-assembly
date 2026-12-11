"""Typed LongBench ports. Compiling a policy imports no checkpoint or tensor libraries."""
from importlib import import_module

from residual_assembly.runtime.policy import Port


def lazy(module, name):
    def call(*args):
        operation = getattr(import_module(f"._longbench.{module}", __package__), name)
        return operation(*args)
    return call


PORTS = {
    "game_scope": Port(("json",), "json", lazy("game", "scope")),
    "game_totals": Port(("json",), "json", lazy("ops", "game_totals")),
    "read_measure": Port(("json",), "text", lazy("game", "read_measure")),
    "player_series": Port(("json", "text"), "json", lazy("game", "operands")),
    "integer_sums": Port(("json",), "json", lazy("game", "totals")),
    "offered_rank": Port(("json", "json"), "text", lazy("game", "rank")),
    "named_windows": Port(("json",), "json", lazy("ops", "named_windows")),
    "calibrated_gate": Port(("json",), "bool", lazy("ops", "calibrated_gate")),
    "signed_grid_scores": Port(("json",), "json", lazy("ops", "signed_grid_scores")),
    "equal_grid_views": Port(("json", "json"), "json", lazy("ops", "equal_grid_views")),
    "unscoped_writer_scores": Port(("json",), "json", lazy("ops", "unscoped_writer_scores")),
    "unique_letter": Port(("json",), "text", lazy("ops", "unique_letter")),
    "boxed": Port(("text",), "text", lazy("ops", "boxed")),
    "has_letter": Port(("text",), "bool", lambda s: s in tuple("ABCD")),
    "native_text": Port(("json",), "text", lazy("ops", "native_text")),
    "native_bypass": Port(("json", "bool"), "text", lazy("ops", "native_bypass")),
    "empty_text": Port((), "text", str),
    "empty_map": Port((), "json", dict),
    "populated": Port(("json",), "bool", bool),
}
