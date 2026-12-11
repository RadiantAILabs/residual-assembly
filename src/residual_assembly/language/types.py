"""Target-independent types used by memory operator signatures."""

from enum import Enum


class ValueType(str, Enum):
    ADDRESS = "address"
    PAYLOAD = "payload"
    PRESENCE = "presence"  # Boolean indicating whether the addressed slot is occupied.
