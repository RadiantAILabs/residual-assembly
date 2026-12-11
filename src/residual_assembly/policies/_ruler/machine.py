"""Checkpoint-verified CPU binding of the existing occurrence machine."""
from pathlib import Path

import torch

from .posttrained_plan import build_experiment
from .checkpoint import verify
from .copy_engine import Engine
from residual_assembly.backends.qwen35.occurrence import Machine
from residual_assembly.backends.qwen35.primitives import operands


def load_machine(config, checkpoint):
    build_experiment(config)
    checkpoint = Path(checkpoint)
    verify(checkpoint)
    engine = Engine(checkpoint)
    source = engine.body.embed_tokens.weight
    if (source.device.type != "cpu" or source.dtype != torch.bfloat16 or
            tuple(source.shape) != (248320, 2560) or engine.head.weight is not source or
            engine.tok.eos_token_id != 248046 or engine.encode("\n") != [198] or
            engine.body.norm.__class__.__name__ != "Qwen3_5RMSNorm" or
            engine.model.training or engine.model.config._attn_implementation != "eager"):
        raise ValueError("Posttrained decoder, final RMSNorm, vocabulary head or endpoints differ")
    return Machine(engine)


def address(machine, ids, anchor, ordinal):
    if not ids or type(ordinal) is not int or ordinal < 1:
        raise ValueError("invalid_record_address")
    bound = machine.spelling.predecessor(torch.tensor([ids]), *operands([anchor], [ordinal]))
    if not bool(bound.valid[0]):
        raise ValueError("invalid_record_address")
    return int(bound.start[0]), int(bound.end[0]) + 1, int(bound.occurrences[0])


