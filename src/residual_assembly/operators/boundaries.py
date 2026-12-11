"""Compatibility import for the Qwen boundaries implementation."""
import sys

from residual_assembly.backends.qwen35.operators import boundaries as _implementation

sys.modules[__name__] = _implementation
