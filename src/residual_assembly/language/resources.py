"""Typed memory resources available to language operators."""

from dataclasses import dataclass

from .types import ValueType


@dataclass(frozen=True, slots=True)
class MemoryResource:
    name: str
    address_type: ValueType
    payload_type: ValueType


MEMORY = MemoryResource("memory", ValueType.ADDRESS, ValueType.PAYLOAD)
