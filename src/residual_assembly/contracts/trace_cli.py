"""Read independent evaluation inputs. None of these values enter model inference."""
import json

from . import literal_trace, search_trace


def load_tokenizer(checkpoint):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast local tokenizer is required for independent source coordinates")
    eos = {tokenizer.eos_token_id}
    for name in ("config.json", "generation_config.json"):
        path = checkpoint / name
        if path.exists():
            config = json.loads(path.read_text())
            for section in (config, config.get("text_config", {})):
                value = section.get("eos_token_id")
                if value is not None:
                    eos.update(value if isinstance(value, list) else [value])
    return tokenizer, eos


def check_trace(operation, path, reference, checkpoint, program=None):
    run = json.loads(path.read_text())
    config = None
    if program is not None:
        from ..compiler import compile_program, load_plan
        config = load_plan(program) if program.suffix == ".tqc" else compile_program(program)
    if operation == "search.read":
        if config is not None:
            raise ValueError("A search trace uses its independent reference JSON")
        if checkpoint is not None:
            raise ValueError("The recorded search text can be checked without a checkpoint")
        return search_trace.assess(json.loads(reference.read_text()), run)
    if operation not in ("literal.pair_swap", "literal.deinterleave", "literal.mixed_reversal"):
        raise ValueError("--trace supports literal.pair_swap, literal.deinterleave, literal.mixed_reversal and search.read")
    if checkpoint is None:
        raise ValueError("Supply --checkpoint for an independent tokenizer and EOS configuration")
    tokenizer, eos = load_tokenizer(checkpoint)
    return literal_trace.assess(operation.split(".")[1], reference.read_bytes().decode(), run, tokenizer, eos_ids=eos, config=config)
