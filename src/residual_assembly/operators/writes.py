"""Compatibility import for the Qwen writes implementation."""
import sys

from residual_assembly.backends.qwen35.operators import writes as _implementation

sys.modules[__name__] = _implementation
