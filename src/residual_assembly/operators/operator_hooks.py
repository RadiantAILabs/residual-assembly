"""Compatibility import for the Qwen operator_hooks implementation."""
import sys

from residual_assembly.backends.qwen35.operators import operator_hooks as _implementation

sys.modules[__name__] = _implementation
