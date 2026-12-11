"""Observable effects on a named resource."""
from enum import Enum


class ResourceEffect(str, Enum):
    OBSERVE = "observe"
    STORE = "store"
    CLEAR = "clear"
