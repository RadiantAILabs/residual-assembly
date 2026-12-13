"""Route reads from the original input while Qwen generates output tokens."""
import hashlib
import re
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from threading import Lock
from unittest.mock import patch

from ...runtime.handoffs import operation


_ROUTE = ContextVar("generation_eager_read", default=None)
_route_lock = Lock()
_route_users = 0
_route_patch = None


@contextmanager
def eager_read(module, read):
    """Dispatch the real eager result to the current forward's read site.

    Qwen resolves eager_attention_forward in module globals. Overlapping scopes
    share one installed dispatcher so either can finish first.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    global _route_users, _route_patch
    with _route_lock:
        if _route_users == 0:
            eager = qm.eager_attention_forward

            def dispatch(layer, q, k, v, *args, **kwargs):
                mixture, weights = eager(layer, q, k, v, *args, **kwargs)
                site = _ROUTE.get()
                if site is not None and layer is site[0]:
                    mixture = site[1](layer, mixture, weights, v)
                return mixture, weights

            _route_patch = patch.object(qm, "eager_attention_forward", dispatch)
            _route_patch.start()
        _route_users += 1
    token = _ROUTE.set((module, read))
    try:
        yield
    finally:
        _ROUTE.reset(token)
        with _route_lock:
            _route_users -= 1
            if _route_users == 0:
                _route_patch.stop()
                _route_patch = None


def token_id(value, width):
    return type(value) is int and 0 <= value < width


class GenerationStages:
    """Ports on one decoder invocation, borrowing its request and live artifacts."""

    def __init__(self, target, instruction, request, artifacts):
        self.target = target
        self.instruction = instruction
        self.request = request
        self.artifacts = artifacts
        self.decoder_active = ContextVar("generation_decoder_active", default=False)

    def send(self, op, pc, value, *, accepts=None, phase="after", **details):
        # A native program dispatched here can use this very same engine. In
        # particular, an attention read can suspend a partially executed body.
        token = self.decoder_active.set(False)
        try:
            with operation(self.target, pc, op, self.instruction, self.request, self.artifacts) as port:
                return port.send(phase, value, accepts=accepts, details=details)
        finally:
            self.decoder_active.reset(token)

    def tensor(self, op, pc, value, **details):
        import torch

        def compatible(row):
            return (isinstance(row, torch.Tensor) and row.layout == torch.strided
                    and row.shape == value.shape and row.dtype == value.dtype
                    and row.device == value.device and bool(torch.isfinite(row).all()))

        return self.send(op, pc, value, accepts=compatible, **details)

    def emit(self, pc, value, logits, **details):
        return self.send("emit", pc, value, accepts=lambda t: token_id(t, logits.shape[-1]),
                         logits=logits, **details)

    def decoder_hook(self, hook):
        def scoped(*args, **kwargs):
            if self.decoder_active.get():
                return hook(*args, **kwargs)
        return scoped


def run_request(target, engine, config, request, run, *, accepts=None, sites=None):
    """Enter the common native module scope and the original request's stage frame."""
    from .native_handoff import native_sites

    artifacts = dict(engine=engine)
    with native_sites(engine.model, sites) if sites else nullcontext(), operation(
            target, -1, "request", config, request, artifacts) as port:
        if port.frame is None:
            return run(request, None)
        stages = GenerationStages(target, config, request, artifacts)
        artifacts["model"] = getattr(engine, "model", None)
        effective = port.send("before", request, accepts=accepts)
        artifacts["effective_request"] = effective
        token = stages.decoder_active.set(True)
        try:
            result = run(effective, stages)
        finally:
            stages.decoder_active.reset(token)
        return port.send("after", result)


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
    if len(slots) == 0:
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
    if len(slots) == 0:
        return None
    if address == "forward":
        return slots[step] if step < len(slots) else None
    if address == "reverse":
        return slots[-1 - step] if step < len(slots) else None
    scores = weights[0, head_id, -1, slots]
    peaks = (scores == scores.max()).nonzero().flatten().tolist()
    return slots[peaks[0]] if len(peaks) == 1 else None


def execute_prompt(engine, config, prompt, *, trace_scores=False, cache_trace=None, sites=None):
    """Prefill the prompt and decode one token per decision, recording each source address.

    A None config runs the dense model. With a plan, the read hook sets the mixture
    at the selected prediction head before Qwen applies gating and output projection.
    """
    def run(text, stages):
        if config is None:
            ids, slots = engine.encode(text), []
        else:
            ids, slots = source_slots(engine.tok, text, config["binding"])
        return _generate_ids(engine, ids, config=config, slots=slots, trace_scores=trace_scores,
                             cache_trace=cache_trace, stages=stages)

    target = "qwen.generate" if config and "read_site" in config else "qwen.spans"
    return run_request(target, engine, config or {}, prompt, run, accepts=lambda v: isinstance(v, str), sites=sites)


def generate_ids(engine, ids, *, config=None, slots=(), trace_scores=False, cache_trace=None,
                 token_limit=None, at_head=None, at_body=None, work=None, finite_logits=False, sites=None):
    """Decode already tokenized input, using those IDs as the original request."""
    def run(value, stages):
        return _generate_ids(engine, value, config=config, slots=slots, trace_scores=trace_scores,
                             cache_trace=cache_trace, token_limit=token_limit, at_head=at_head,
                             at_body=at_body, work=work, finite_logits=finite_logits, stages=stages)

    target = "qwen.generate" if config and "read_site" in config else "qwen.spans"
    return run_request(target, engine, config or {}, ids, run, sites=sites)


def _generate_ids(engine, ids, *, config=None, slots=(), trace_scores=False, cache_trace=None,
                  token_limit=None, at_head=None, at_body=None, work=None, finite_logits=False, stages=None):
    """Start a fresh cache. A token budget runs on literal IDs up to EOS, without text decoding.

    at_head receives (decision, final normalized row batch) and returns the vocabulary-head input.
    at_body(decision, previously emitted IDs) scopes observations to this body forward.
    """
    import torch

    stop = config["stop"] if config else "data_line"
    block, head_id = config.get("read_site", (27, 1)) if config else (27, 1)
    read_attention = engine.body.layers[block].self_attn if config else None
    controls = None
    if config and ("b12" in config or "post27" in config):
        from .operators.operator_hooks import ControlHooks
        controls = ControlHooks(engine, config, trace_scores)
        if stages:
            for name in ("edit_block", "capture_skip", "capture_gate", "project_addressed", "edit_post_attention"):
                setattr(controls, name, stages.decoder_hook(getattr(controls, name)))
            rounded = controls.rounded

            def edit_result(stage, before, ideal, dtype, addressed=None):
                applied = rounded(stage, before, ideal, dtype, addressed)
                effective = stages.tensor(stage, step, applied, before=before, ideal=ideal,
                                          addressed=addressed, pass_name=pass_name)
                if effective is not applied and trace_scores:
                    from .operators.operator_hooks import digest, rms
                    controls.witness[stage].update(after_sha256=digest(effective), after_rms=float(rms(effective.float())))
                return effective

            controls.rounded = edit_result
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
    if stages:
        stages.artifacts.update(prompt_ids=ids, emitted=emitted)
        if config:
            slots = stages.send("source_slots", -1, slots, accepts=lambda s: isinstance(s, list)
                                and all(type(p) is int and p in slots for p in s))
            stages.artifacts["source_slots"] = slots
            if config.get("boundary_until") == "source_end":
                release = len(slots)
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
            hooks.enter_context(attn.o_proj.register_forward_pre_hook(stages.decoder_hook(scale) if stages else scale))
        for step in range(limit):
            chosen = None
            mixture_change = None

            def route(module, mixture, weights, v):
                nonlocal chosen, mixture_change
                if stages and not stages.decoder_active.get():
                    return mixture
                chosen = _source_position(config["address"], slots, step, weights, head_id)
                if stages:
                    chosen = stages.send("address", step, chosen, accepts=lambda p: p is None or
                                         (type(p) is int and p in slots), weights=weights, block=block,
                                         head=head_id, pass_name=pass_name)
                if chosen is None:
                    if stages:
                        native = mixture[0, -1, head_id]
                        released = stages.tensor("release", step, native, pass_name=pass_name, weights=weights)
                        if released is not native:
                            mixture = mixture.clone()
                            mixture[0, -1, head_id] = released
                    return mixture

                # Query heads in a group share the same value head.
                value_head = head_id // module.num_key_value_groups
                value = v[0, value_head, chosen]
                if stages:
                    value = stages.tensor("read", step, value, position=chosen, pass_name=pass_name)
                if trace_scores:
                    native_value = mixture[0, -1, head_id].float()
                    mixture_change = float((value.float() - native_value).norm())
                if controls is not None and controls.post27:
                    # The post-attention hook projects the addressed value itself.
                    controls.selected = value
                else:
                    mixture = mixture.clone()
                    mixture[0, -1, head_id] = value
                return mixture

            hook = eager_read(read_attention, route) if config else nullcontext()
            device = getattr(getattr(engine.head, "weight", None), "device", None)
            input_ids = torch.tensor([ids], device=device)
            clean_cache = None
            pass_name = "decision"
            with hook, at_body(step, emitted) if at_body is not None else nullcontext():
                if step == 0 and config and config.get("prefill_cache") == "clean" and controls.b12:
                    # Retain this cache for the next decision. The second prefill
                    # includes the block-12 edit and supplies this step's logits.
                    with controls.at_step(step, apply_b12=False):
                        pass_name = "clean_prefill"
                        clean_cache = engine.body(input_ids=input_ids, use_cache=True).past_key_values
                        pass_name = "decision"
                    if stages:
                        stages.send("retain_cache", step, clean_cache, input_ids=input_ids)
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
                suppress = step < release
                if stages and "boundary_until" in config:
                    suppress = stages.send("boundary", step, suppress, accepts=lambda v: type(v) is bool,
                                           logits=logits, release=release)
                token, readout = boundary.choose(
                    logits, prediction_state, suppress, config.get("observe_boundary", False)
                )
                if stages:
                    stages.send("boundary_readout", step, readout, logits=logits)
            if stages:
                token = stages.emit(step, token, logits, input_ids=input_ids, state=prediction_state,
                                    cache=cache, decision_cache=out.past_key_values, address=chosen,
                                    boundary=readout if boundary else None)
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


def live_prompt(config, model, prompt, *, cache_trace=None, sites=None):
    from .engine import Engine
    engine = Engine(model)
    return execute_prompt(engine, config, prompt, cache_trace=cache_trace, sites=sites)
