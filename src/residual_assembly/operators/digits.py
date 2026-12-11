"""Compatibility import for the Qwen digits implementation."""
import sys

from residual_assembly.backends.qwen35.operators import digits as _implementation

sys.modules[__name__] = _implementation
