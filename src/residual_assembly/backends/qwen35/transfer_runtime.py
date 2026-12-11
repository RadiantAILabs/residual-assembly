"""Route reads from the original input while Qwen generates output tokens."""
import hashlib
import re
from contextlib import ExitStack, nullcontext
from unittest.mock import patch


def source_slots(tokenizer, prompt, binding):
    """Return input IDs and original token positions eligible for this binding."""
    if binding == "input_tokens":
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        return ids, list(range(len(ids)))
    patterns = {
        "queried_word": [r"(\w+) ->$", r"The first letter of (\w+) is$"],
        "operands": [r"(\d) \+ (\d) =$"],
        "list": [r"List: ([^\n]+)\nCopy:$"],
    }
    if binding.startswith("data_"):
        if not re.fullmatch(r"[0-9] [0-9]\n[a-z]+(?: [a-z]+)*", prompt):
            raise ValueError("Expected two digits, newline, and a lowercase word list")
        patterns.update(
            data_digits=[r"^(\d) (\d)\n"],
            data_words=[r"\n([a-z ]+)$"],
            data_last_word=[r"([a-z]+)$"],
        )
    if binding == "mixed_words":
        if not re.fullmatch(r"(?:[a-z]+|[0-9]+)(?: (?:[a-z]+|[0-9]+))*", prompt):
            raise ValueError("Expected a space-separated sequence of words and integers")
        spans = [m.span() for m in re.finditer("[a-z]+", prompt)]
    else:
        for pattern in patterns[binding]:
            match = re.search(pattern, prompt)
            if match:
                break
        else:
            raise ValueError(f"Prompt does not match the declared input {binding}")
        spans = [match.span(group) for group in range(1, len(match.groups()) + 1)]
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    slots = [
        index for index, (token_start, token_end) in enumerate(encoded.offset_mapping)
        if any(token_start < end and token_end > start for start, end in spans)
    ]
    if not slots:
        raise ValueError("The input span contains no source tokens")
    return encoded.input_ids, slots


def scale_output_slice(head, width, gain):
    """Scale the selected head after gating, at the current prediction position."""
    channels = slice(head * width, (head + 1) * width)

    def apply(module, args):
        values = args[0].clone()
        values[:, -1, channels] *= gain
        return (values, *args[1:])

    return apply


def _source_position(address, slots, step, weights, head_id):
    """Return an original token position, or None on cursor exhaustion or a tie."""
    if address == "forward":
        return slots[step] if step < len(slots) else None
    if address == "reverse":
        return slots[-1 - step] if step < len(slots) else None
    scores = weights[0, head_id, -1, slots]
    peaks = (scores == scores.max()).nonzero().flatten().tolist()
    return slots[peaks[0]] if len(peaks) == 1 else None


def execute_prompt(engine, config, prompt, *, trace_scores=False, cache_trace=None):
    """Prefill the prompt and decode one token per decision, recording each source address.

    A None config runs the dense model. With a plan, the read hook sets the mixture
    at the selected prediction head before Qwen applies gating and output projection.
    """
    if config is None:
        ids, slots = engine.encode(prompt), []
    else:
        ids, slots = source_slots(engine.tok, prompt, config["binding"])
    return generate_ids(engine, ids, config=config, slots=slots, trace_scores=trace_scores,
                        cache_trace=cache_trace)


def generate_ids(engine, ids, *, config=None, slots=(), trace_scores=False, cache_trace=None,
                 token_limit=None, at_head=None, at_body=None, work=None, finite_logits=False):
    """Start a fresh cache. A token budget runs on literal IDs up to EOS, without text decoding.

    at_head receives (decision, final normalized row batch) and returns the vocabulary-head input.
    at_body(decision, previously emitted IDs) scopes observations to this body forward.
    """
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    stop = config["stop"] if config else "data_line"
    native_attention = qm.eager_attention_forward
    block, head_id = config.get("read_site", (27, 1)) if config else (27, 1)
    read_attention = engine.body.layers[block].self_attn if config else None
    controls = None
    if config and ("b12" in config or "post27" in config):
        from .operators.operator_hooks import ControlHooks
        controls = ControlHooks(engine, config, trace_scores)
    cache = None
    boundary = None
    release = 0
    if config and ("boundary_until" in config or config.get("observe_boundary")):
        from .boundary import BoundaryReadout
        boundary = BoundaryReadout(engine)
        release = config.get("boundary_until", 0)
        if release == "source_end":
            release = len(slots)
    emitted, steps = [], []
    limit = token_limit if token_limit is not None else {
        "first_symbol": 4,
        "decimal_line": 8,
        "copied_line": len(slots) + 8,
        "data_line": 16,
        "source_exhausted": len(slots),
    }[stop]
    text = ""
    with torch.inference_mode(), ExitStack() as hooks:
        for layer_id, index, gain in (config or {}).get("head_scales", []):
            attn = engine.body.layers[layer_id].self_attn
            scale = scale_output_slice(index, attn.head_dim, gain)
            hooks.enter_context(attn.o_proj.register_forward_pre_hook(scale))
        for step in range(limit):
            chosen = None
            mixture_change = None

            def route(module, q, k, v, *args, **kwargs):
                nonlocal chosen, mixture_change
                mixture, weights = native_attention(module, q, k, v, *args, **kwargs)
                if module is not read_attention:
                    return mixture, weights
                chosen = _source_position(config["address"], slots, step, weights, head_id)
                if chosen is None:
                    return mixture, weights

                # Query heads in a group share the same value head.
                value_head = head_id // module.num_key_value_groups
                value = v[0, value_head, chosen]
                if trace_scores:
                    native_value = mixture[0, -1, head_id].float()
                    mixture_change = float((value.float() - native_value).norm())
                if controls is not None and controls.post27:
                    # The post-attention hook projects the addressed value itself.
                    controls.selected = value
                else:
                    mixture = mixture.clone()
                    mixture[0, -1, head_id] = value
                return mixture, weights

            hook = patch.object(qm, "eager_attention_forward", route) if config else nullcontext()
            device = getattr(getattr(engine.head, "weight", None), "device", None)
            input_ids = torch.tensor([ids], device=device)
            clean_cache = None
            with hook, at_body(step, emitted) if at_body is not None else nullcontext():
                if step == 0 and config and config.get("prefill_cache") == "clean" and controls.b12:
                    # Retain this cache for the next decision. The second prefill
                    # includes the block-12 edit and supplies this step's logits.
                    with controls.at_step(step, apply_b12=False):
                        clean_cache = engine.body(input_ids=input_ids, use_cache=True).past_key_values
                with controls.at_step(step) if controls is not None else nullcontext():
                    out = engine.body(input_ids=input_ids, use_cache=True, past_key_values=cache)
            cache = clean_cache if clean_cache is not None else out.past_key_values
            prediction_state = out.last_hidden_state[:, -1]
            if at_head is not None:
                prediction_state = at_head(step, prediction_state)
            logits = engine.head(prediction_state)
            if finite_logits and not torch.isfinite(logits).all():
                raise ValueError("Nonfinite vocabulary logits")
            if work is not None:
                # Compose has one body forward and one projection here per decision.
                work["body_forwards"] += 1
                work["head_forwards"] += 1
                work["body_token_positions"] += input_ids.numel()
                work["head_rows"] += prediction_state.size(0)
            if boundary is None:
                token = int(logits.argmax())
            else:
                token, readout = boundary.choose(
                    logits, prediction_state, step < release, config.get("observe_boundary", False)
                )
            if cache_trace is not None:
                cache_trace.record(step, ids, token, chosen, out.past_key_values, clean_cache)
            emitted.append(token)
            steps.append({"source_token_position": chosen, "emitted": token})
            if boundary is not None:
                steps[-1]["boundary"] = readout
            if trace_scores:
                top = logits.float().flatten().topk(2).values
                logit_bytes = logits.contiguous().view(torch.uint8).numpy().tobytes()
                steps[-1].update(
                    mixture_change_l2=mixture_change,
                    winner_margin=float(top[0] - top[1]),
                    logits_sha256=hashlib.sha256(logit_bytes).hexdigest(),
                )
                if controls is not None and controls.witness:
                    steps[-1]["operators"] = controls.witness
            if token_limit is not None:
                steps[-1]["input_ids"] = input_ids[0].tolist()
            else:
                text = engine.tok.decode(emitted)
            if token == engine.tok.eos_token_id or (boundary and token in boundary.eos):
                break
            if stop == "first_symbol" and text.strip():
                break
            if stop not in ("first_symbol", "source_exhausted") and "\n" in text:
                break
            ids = [token]
    if token_limit is not None:
        return {"tokens": emitted, "steps": steps,
                "stop": "EOS" if emitted[-1] == engine.tok.eos_token_id else "budget"}
    result = {"tokens": emitted, "text": text, "steps": steps}
    if stop == "source_exhausted":
        result["stop"] = "EOS" if emitted and emitted[-1] == engine.tok.eos_token_id else stop
    if boundary is not None:
        if emitted[-1] in boundary.eos:
            result["stop"] = "EOS"
        elif "\n" in text:
            result["stop"] = "LF"
        elif stop == "first_symbol" and text.strip():
            result["stop"] = "first_symbol"
        else:
            result["stop"] = "cap"
        result["step_limit"] = limit
    return result


def live_prompt(config, model, prompt, *, cache_trace=None):
    from .engine import Engine
    engine = Engine(model)
    return execute_prompt(engine, config, prompt, cache_trace=cache_trace)
