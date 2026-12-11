"""Guard the public memory contract and the historical Python import paths."""
import importlib
import importlib.util
import unittest


from residual_assembly.language.effects import ResourceEffect
from residual_assembly.language.operators import MEMORY_OPERATORS, MemoryOperation
from residual_assembly.language.resources import MEMORY
from residual_assembly.language.types import ValueType


class MemoryContractTests(unittest.TestCase):
    def test_signatures_and_resource_effects(self):
        expected = {
            MemoryOperation.READ: ((ValueType.ADDRESS,), ResourceEffect.OBSERVE),
            MemoryOperation.WRITE: ((ValueType.ADDRESS, ValueType.PAYLOAD), ResourceEffect.STORE),
            MemoryOperation.CLEAR: ((ValueType.ADDRESS,), ResourceEffect.CLEAR),
        }
        self.assertEqual(set(MEMORY_OPERATORS), set(expected))
        for operation, (inputs, effect) in expected.items():
            spec = MEMORY_OPERATORS[operation]
            self.assertIs(spec.resource, MEMORY)
            self.assertEqual(spec.inputs, inputs)
            self.assertEqual(spec.outputs, (ValueType.PAYLOAD, ValueType.PRESENCE))
            self.assertEqual(spec.effect, effect)

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers", "safetensors")),
                         "requires Qwen extras")
    def test_qwen_bindings_and_legacy_module_identity(self):
        from residual_assembly.backends.qwen35.latent_memory import LatentMemory, QWEN_MEMORY_OPCODES

        self.assertEqual([(key, QWEN_MEMORY_OPCODES[key]) for key in LatentMemory.opcodes],
                         [("A", MemoryOperation.READ), ("B", MemoryOperation.WRITE), ("C", MemoryOperation.CLEAR)])
        for name in ("addressing", "boundaries", "digits", "operator_hooks", "writes"):
            self.assertIs(importlib.import_module(f"residual_assembly.operators.{name}"),
                          importlib.import_module(f"residual_assembly.backends.qwen35.operators.{name}"))
