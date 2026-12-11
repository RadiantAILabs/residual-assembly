"""Contract for reading, writing, and clearing one addressed memory slot."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from ..effects import ResourceEffect
from ..resources import MEMORY, MemoryResource
from ..types import ValueType


class MemoryOperation(str, Enum):
    READ = "read"
    WRITE = "write"
    CLEAR = "clear"


@dataclass(frozen=True, slots=True)
class MemoryOperator:
    """Inputs are ordered. Outputs describe the slot after the operation."""

    name: str
    inputs: tuple[ValueType, ...]
    effect: ResourceEffect
    resource: MemoryResource = MEMORY
    outputs: tuple[ValueType, ValueType] = (MEMORY.payload_type, ValueType.PRESENCE)


MEMORY_OPERATORS: Mapping[MemoryOperation, MemoryOperator] = MappingProxyType({
    MemoryOperation.READ: MemoryOperator("memory.read", (MEMORY.address_type,), ResourceEffect.OBSERVE),
    MemoryOperation.WRITE: MemoryOperator(
        "memory.write", (MEMORY.address_type, MEMORY.payload_type), ResourceEffect.STORE
    ),
    MemoryOperation.CLEAR: MemoryOperator("memory.clear", (MEMORY.address_type,), ResourceEffect.CLEAR),
})
