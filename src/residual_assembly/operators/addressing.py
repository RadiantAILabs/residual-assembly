"""Compatibility import for the Qwen addressing implementation."""
import sys

from residual_assembly.backends.qwen35.operators import addressing as _implementation

sys.modules[__name__] = _implementation
