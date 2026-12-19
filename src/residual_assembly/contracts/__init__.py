"""Look up executable RA operation contracts by stable ID without loading Qwen."""
from dataclasses import replace
from types import MappingProxyType

from .bindings import BINDINGS
from .data import COUNTERS, GRID, MEMORY, RECORDS, STRUCTURED_STAGES
from .embedded import QUESTION_OPERANDS
from .flow import COMPOSE, EVIDENCE, RESIDUAL, SEARCH, TICK
from .graph import GRAPH
from .generation import EDITS, GENERATE, GENERATION_STAGES, LITERAL, LOOKUP, REVERSAL, SPANS
from .handoffs import (
    EVIDENCE_EDGES, HANDOFFS, INTERPRETER_STAGES, POLICY_EDGES, PRIVATE_EDGES, PRIVATE_STAGES, SEARCH_EDGES,
)
from .native import NATIVE, NATIVE_ADAPTERS, NATIVE_STAGES, PHYSICAL_SITES
from .policy import PORTS, VM
from .python import MACROS, PYTHON, ROLES
from .schema import Operation


def _catalog():
    operations = {}
    for group in (MACROS, REVERSAL, SPANS, EDITS, LOOKUP, GRID, RECORDS, MEMORY,
                  COUNTERS, TICK, GENERATE, LITERAL, RESIDUAL, COMPOSE, NATIVE, GRAPH, SEARCH,
                  EVIDENCE, QUESTION_OPERANDS, VM, PORTS, PYTHON, ROLES,
                  NATIVE_ADAPTERS, HANDOFFS, SEARCH_EDGES, POLICY_EDGES, EVIDENCE_EDGES, PRIVATE_EDGES):
        for op in group:
            if op.id in operations:
                raise ValueError(f"Duplicate operation contract {op.id}")
            operations[op.id] = op
    for group in (STRUCTURED_STAGES, GENERATION_STAGES, INTERPRETER_STAGES, NATIVE_STAGES, PHYSICAL_SITES, PRIVATE_STAGES):
        for operation_id, stage in group:
            op = operations[operation_id]
            checks = tuple(dict.fromkeys((*op.checks, *stage.checks)))
            operations[operation_id] = replace(op, stages=(*op.stages, stage), checks=checks)
    for name in ("literal.pair_swap", "literal.deinterleave", "literal.mixed_reversal",
                 "literal.read", "literal.emit", "literal.release"):
        op = operations[name]
        operations[name] = replace(op, checks=(*op.checks, "test_trajectory_contracts.LiteralChainTests"))
    op = operations["search.read"]
    operations[op.id] = replace(op, checks=(*op.checks, "test_trajectory_contracts.SearchChainTests",
                                               "test_directed_contract.DirectedContractTests"))
    return MappingProxyType(operations)


OPERATIONS = _catalog()
__all__ = ("BINDINGS", "OPERATIONS", "Operation")
