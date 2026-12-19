"""In-process execution of source-ordered native and RA composition programs."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable

from ..compiler import native_plan


@dataclass
class ProgramResult:
    """Live artifact references and a separately JSON-renderable execution trace."""

    artifacts: dict
    steps: list

    def report(self):
        return {"target": native_plan.compose.TARGET, "steps": self.steps}


@dataclass
class Deployment:
    """Optional CLI bindings. prepare(engine, file_bytes) returns (model_inputs, request)."""

    prepare: Callable | None = None
    projections: Mapping = field(default_factory=dict)
    site_scopes: Mapping = field(default_factory=dict)
    generation_configs: Mapping = field(default_factory=dict)
    generation_kwargs: Mapping = field(default_factory=dict)
    forward_kwargs: Mapping = field(default_factory=dict)


def _tokens(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (tuple, list)) or not all(type(i) is int and i >= 0 for i in value):
        raise ValueError("Expected a one-dimensional stream of nonnegative integer token IDs")
    return list(value)


def _one_row(value):
    shape = getattr(value, "shape", None)
    if shape is not None and (len(shape) != 2 or shape[0] != 1):
        raise ValueError("The tokens handoff requires one row of decoder token IDs")
    if shape is None and (not isinstance(value, (list, tuple)) or len(value) != 1):
        raise ValueError("The tokens handoff requires one row of decoder token IDs")
    return _tokens(value[0])


def _field(output, key):
    if isinstance(output, Mapping):
        return output.get(key)
    return getattr(output, key, None)


def _suffix(model, output, prompt):
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False):
        raise ValueError("Use a host projection for encoder-decoder output")
    sequences = _field(output, "sequences")
    ids = _one_row(sequences if sequences is not None else output)
    if ids[:len(prompt)] != prompt:
        raise ValueError("Native sequences do not contain the supplied input_ids prefix")
    return ids[len(prompt):]


def _ids_input(model, original, ids):
    if not ids:
        raise ValueError("A token-stream prompt must contain at least one ID")
    template = original.get("input_ids")
    if hasattr(template, "new_tensor"):
        return {"input_ids": template.new_tensor([ids])}
    import torch

    return {"input_ids": torch.tensor([ids], dtype=torch.long, device=getattr(model, "device", None))}


def _handler(registry, name):
    fn = registry.get(name)
    if not callable(fn):
        raise ValueError(f"Missing callable host binding: {name}")
    return fn


def _registry(value, name):
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must map source names to deployment values")
    return value


def _options(call, supplied):
    if not isinstance(supplied, Mapping) or not all(isinstance(k, str) for k in supplied):
        raise ValueError("Expected named kwargs for each native call")
    options = dict(call["options"])
    if options.keys() & supplied.keys():
        raise ValueError(f'Duplicate source and caller options for {call["name"]}')
    options.update(supplied)
    if call["op"] == "forward":
        if options.keys() & native_plan.GENERATION_ONLY_OPTIONS:
            raise ValueError("Generation settings require native generate")
        return options
    if "generation_config" in options:
        raise ValueError("Pass GenerationConfig through generation_configs")
    if call["limit"] is not None:
        if {"max_length", "max_new_tokens"} & options.keys():
            raise ValueError("The call budget already owns the length option")
        options["max_new_tokens"] = call["limit"]
    return options


def _check_input_options(call, inputs, options):
    generation = call["op"] == "native"
    if inputs.keys() & options.keys() or (generation and "generation_config" in inputs):
        raise ValueError("Duplicate native option in inputs and call settings")
    if not generation and inputs.keys() & native_plan.GENERATION_ONLY_OPTIONS:
        raise ValueError("Generation settings require native generate")
    if call.get("limit") is not None and "max_length" in inputs:
        raise ValueError("The call budget already owns the length option")


def _resume_settings(model, config, kwargs, *, producing, resuming):
    # Ask the pinned HF implementation to resolve model defaults, the caller's
    # GenerationConfig and kwargs with exactly the precedence used by generate.
    if (not callable(getattr(model, "_prepare_generation_config", None))
            or getattr(getattr(model, "config", None), "is_encoder_decoder", True)):
        raise ValueError("resume requires HF decoder-only text generation")
    settings, extra = model._prepare_generation_config(config, **kwargs)
    # These stock output controls and selection callbacks do not supply prefix
    # or position state. Other model kwargs need a caller-owned continuation.
    if extra.keys() - {"output_attentions", "output_hidden_states", "logits_to_keep", "logits_processor",
                       "stopping_criteria", "prefix_allowed_tokens_fn", "streamer", "tokenizer"}:
        raise ValueError("resume requires ordinary text generation kwargs; use a host projection for extra state")
    if (settings.get_generation_mode() not in ("greedy_search", "sample") or settings.num_return_sequences != 1
            or not settings.use_cache or settings.token_healing or settings.is_assistant
            or settings.guidance_scale not in (None, 1)
            or settings.prefill_chunk_size is not None or settings.cache_implementation not in (None, "dynamic")
            or (resuming and settings.cache_implementation is not None)):
        raise ValueError("Incompatible generation settings for single-sequence dynamic cache resume")
    if producing and not settings.return_dict_in_generate:
        raise ValueError("resume needs return_dict_in_generate=true on the producing generation")
    return settings


def _text_ids(value):
    import torch

    if (not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] != 1 or value.shape[1] < 1
            or value.dtype not in (torch.int, torch.long) or (value < 0).any()):
        raise ValueError("resume requires one nonempty row of integer input_ids")
    return value


def _same_tensor(value, expected):
    import torch

    return (isinstance(value, torch.Tensor) and value.dtype == expected.dtype and value.device == expected.device
            and torch.equal(value, expected))


@dataclass
class _TextPrefix:
    """Small ID and mask snapshots. The HF cache always travels by reference."""

    ids: object
    mask: object
    keys: frozenset
    cache: object

    @classmethod
    def capture(cls, model, inputs, settings):
        import torch

        if inputs.keys() - {"input_ids", "attention_mask"}:
            raise ValueError("resume accepts only plain text inputs; use a host projection for extra fields")
        ids = _text_ids(inputs.get("input_ids"))
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"]
        else:
            # Match HF's pad/eos inference even when pad and eos share an ID.
            model._prepare_special_tokens(settings, kwargs_has_attention_mask=False, device=ids.device, batch_size=1)
            mask = model._prepare_attention_mask_for_generation(ids, settings, {})
        if (not isinstance(mask, torch.Tensor) or mask.device != ids.device or mask.shape != ids.shape
                or mask.is_complex() or not ((mask == 0) | (mask == 1)).all()
                or mask[0, -1] != 1 or (mask[:, 1:] < mask[:, :-1]).any()):
            raise ValueError("resume needs a binary, optionally left-padded attention_mask matching input_ids")
        return cls(ids.clone(), mask.clone(), frozenset(inputs), None)

    def check(self, inputs):
        if (inputs.keys() != self.keys or not _same_tensor(inputs.get("input_ids"), self.ids)
                or ("attention_mask" in inputs and not _same_tensor(inputs["attention_mask"], self.mask))
                or inputs.get("past_key_values") is not self.cache):
            raise ValueError("Stale or incorrect resume prefix, attention_mask or cache")

    def check_cache_length(self):
        if self.cache.get_seq_length() != self.ids.shape[1] - 1:
            raise ValueError("Stale cache length: resume requires exactly one unconsumed token")


@dataclass
class _Continuation:
    source: _TextPrefix
    returned: _TextPrefix

    @classmethod
    def capture(cls, source, output):
        import torch
        from transformers import DynamicCache

        ids = _text_ids(_field(output, "sequences"))
        n = source.ids.shape[1]
        # Sampling can promote int32 input IDs to int64 when appending tokens.
        if ids.shape[1] <= n or ids.device != source.ids.device or not torch.equal(ids[:, :n], source.ids):
            raise ValueError("Native sequences must extend the exact supplied input_ids prefix for resume")
        cache = _field(output, "past_key_values")
        if not isinstance(cache, DynamicCache) or (source.cache is not None and cache is not source.cache):
            raise ValueError("resume requires the returned mutable HF DynamicCache")
        mask = torch.cat((source.mask, source.mask.new_ones((1, ids.shape[1] - n))), dim=1)
        returned = _TextPrefix(ids.clone(), mask, frozenset(("input_ids", "attention_mask", "past_key_values")), cache)
        returned.check_cache_length()
        return cls(source, returned)

    def bind(self, original, output):
        self.source.check(original)
        inputs = dict(input_ids=_field(output, "sequences"), past_key_values=_field(output, "past_key_values"),
                      attention_mask=self.returned.mask.clone())
        self.returned.check(inputs)
        self.returned.check_cache_length()
        return inputs


_MISSING = object()


class _Artifacts:
    def __init__(self, model_inputs, request, types, resume_outputs):
        self.values = {"input.native": model_inputs}
        if request is not _MISSING:
            self.values["input.request"] = request
        self.types = types
        self.resume_outputs = resume_outputs
        self.continuations = {}
        self.resumed_prefixes = {}
        self.streams, self.residuals, self.attention = {}, {}, {}

    def read(self, name):
        if name == "input.tokens" and name not in self.values:
            ids = _one_row(self.values["input.native"].get("input_ids"))
            self.publish(name, ids, None)
        if name not in self.values:
            raise ValueError(f"Missing invocation artifact: {name}")
        return self.values[name]

    def publish(self, name, value, producer):
        if self.types[name] == "tokens":
            value = _tokens(value)
            self.streams[name] = (producer, value)
        elif self.types[name] == "native_inputs" and not isinstance(value, Mapping):
            raise ValueError(f"{name} must be a native input mapping")
        self.values[name] = value

    def project(self, call, handler):
        name = call["name"]
        self.publish(name, handler(*(self.read(ref) for ref in call["inputs"])), name)
        return dict(name=name, owner="host", handler=call["handler"], inputs=call["inputs"], kind=call["kind"])

    def resume(self, call):
        name, source, output = call["name"], call["source"], call["output"]
        continuation = self.continuations[output]
        self.publish(name, continuation.bind(self.read(source), self.read(output)), name)
        self.resumed_prefixes[name] = continuation.returned
        return dict(name=name, owner="host.resume", source=source, output=output,
                    prefix_length=continuation.returned.ids.shape[1],
                    cache_length=continuation.returned.cache.get_seq_length())

    def ra_generate(self, call, engine, dtype):
        import torch
        from ..backends.qwen35.composition import _generate

        for ref in call["prompt"]:
            if isinstance(ref, str):
                self.read(ref)
        if not any(isinstance(ref, dict) or self.streams[ref][1] for ref in call["prompt"]):
            raise ValueError("An RA generation prompt must contain at least one ID")
        with torch.inference_mode():
            row = _generate(engine, call, self.streams, self.residuals, self.attention, dtype=dtype)
        self.values[row["token_artifact"]] = self.streams[row["token_artifact"]][1]
        self.values.update(self.residuals)
        self.values.update(self.attention)
        return dict(owner="ra", **row)


def _native_generate(call, store, model, inputs, generation_config, kwargs):
    from ..backends.qwen35.native_handoff import execute as generate

    exported = call["exports"].get("output")
    producing = exported in store.resume_outputs
    source = None
    if native_plan.uses_native_inputs(call["prompt"], store.types):
        source = store.resumed_prefixes.get(call["prompt"][0])
    if producing or source is not None:
        settings = _resume_settings(model, generation_config, kwargs, producing=producing, resuming=source is not None)
        if source is None:
            source = _TextPrefix.capture(model, inputs, settings)
        else:
            source.check(inputs)
            source.check_cache_length()
    output = generate(model, inputs, generation_config=generation_config, **kwargs)
    if producing:
        store.continuations[exported] = _Continuation.capture(source, output)
    return output


def _native_call(call, store, model, engine, generation_config, kwargs, site_scopes):
    name, refs = call["name"], call["prompt"]
    forward = call["op"] == "forward"
    addresses = []
    if native_plan.uses_native_inputs(refs, store.types):
        inputs = store.read(refs[0])
    else:
        ids = []
        for ref in refs:
            if isinstance(ref, dict):
                token, address = store.read(ref["name"]).read(engine)
                addresses.append(dict(artifact=ref["name"], prompt_position=len(ids), **address))
                ids.append(token)
            else:
                ids.extend(store.read(ref))
        inputs = _ids_input(model, store.read("input.native"), ids)
    _check_input_options(call, inputs, kwargs)
    exports = call["exports"]
    prompt = _one_row(inputs.get("input_ids")) if "tokens" in exports else None
    if prompt == []:
        raise ValueError("The tokens handoff needs an explicit nonempty input_ids prefix")
    scope = nullcontext()
    if call["sites"] is not None:
        from ..backends.qwen35.native_handoff import native_sites

        binding = call["sites"]
        handlers = site_scopes[binding["handler"]](*(store.read(ref) for ref in binding["inputs"]))
        scope = native_sites(model, handlers)
    with scope:
        if forward:
            from ..backends.qwen35.native_handoff import forward as run_forward

            output = run_forward(model, inputs, **kwargs)
        else:
            output = _native_generate(call, store, model, inputs, generation_config, kwargs)

    row = dict(name=name, owner="model.__call__" if forward else "model.generate", inputs=refs, exports=exports)
    if not forward:
        row["limit"] = call["limit"]
    if addresses:
        row["addresses"] = addresses
    if call["sites"] is not None:
        row["sites"] = call["sites"]
    for kind, artifact in exports.items():
        if kind == "tokens":
            value = _suffix(model, output, prompt)
            row.update(prompt_ids=prompt, tokens=value)
        elif kind == "cache":
            value = _field(output, "past_key_values")
            if value is None:
                raise ValueError(f"{name} returned no past_key_values for its cache export")
        else:
            value = output
        store.publish(artifact, value, name)
    return row


def execute(config, model, model_inputs, *, request=_MISSING, engine=None, precision="bf16",
            projections=None, site_scopes=None, generation_configs=None, generation_kwargs=None, forward_kwargs=None):
    """Run source-order handoffs. The supplied model, inputs and opaque exports stay in process.

    projections and site_scopes map source handler names to callables taking the
    explicitly listed artifacts in order. generation_configs and generation_kwargs
    are keyed by native generate name; forward_kwargs is keyed by native forward
    name. RA generation requires an Engine for this model.
    """
    plan = native_plan.build(config)
    if not isinstance(model_inputs, Mapping):
        raise ValueError("input.native requires a model input mapping")
    calls = config["native_program"]
    resume_outputs = {c["output"] for c in calls if c.get("op") == "resume"}
    store = _Artifacts(model_inputs, request, plan["artifact_types"], resume_outputs)
    projections = _registry(projections, "projections")
    site_scopes = _registry(site_scopes, "site_scopes")
    generation_configs = _registry(generation_configs, "generation_configs")
    generation_kwargs = _registry(generation_kwargs, "generation_kwargs")
    forward_kwargs = _registry(forward_kwargs, "forward_kwargs")
    names = {c["name"] for c in calls if c.get("op") == "native"}
    if (generation_configs.keys() | generation_kwargs.keys()) - names:
        raise ValueError("Generation settings must name a native generate call")
    if forward_kwargs.keys() - {c["name"] for c in calls if c.get("op") == "forward"}:
        raise ValueError("Forward kwargs must name a native forward call")

    # Verify the static deployment bindings before any model call or host projection.
    options = {}
    for call in calls:
        if call.get("op") == "project":
            _handler(projections, call["handler"])
        elif call.get("op") in ("native", "forward"):
            registry = forward_kwargs if call["op"] == "forward" else generation_kwargs
            name = call["name"]
            options[name] = _options(call, registry.get(name, {}))
            if call["prompt"] == ["input.native"]:
                _check_input_options(call, model_inputs, options[name])
            if call["sites"] is not None:
                _handler(site_scopes, call["sites"]["handler"])

    ra_calls = [c for c in calls if "op" not in c]
    if ra_calls:
        if engine is None or engine.model is not model:
            raise ValueError("RA generation requires an engine owning the same model")
        from ..backends.qwen35.composition import _validate_binding

        dtype = _validate_binding({"generations": ra_calls}, engine, precision)

    from .handoffs import operation

    steps = []
    original = model_inputs if request is _MISSING else request
    for pc, call in enumerate(calls):
        op = call.get("op", "generate")
        with operation("qwen.compose", pc, op, call, original, store.values,
                       engine=engine if engine is not None else model) as port:
            port.send("before")
            if call.get("op") == "project":
                row = store.project(call, projections[call["handler"]])
            elif call.get("op") == "resume":
                row = store.resume(call)
            elif call.get("op") in ("native", "forward"):
                name = call["name"]
                row = _native_call(call, store, model, engine, generation_configs.get(name), options[name], site_scopes)
            else:
                row = store.ra_generate(call, engine, dtype)
            port.send("after", row)
        steps.append(row)
    return ProgramResult(store.values, steps)


def live(config, checkpoint, data, *, device="cpu", precision="bf16", deployment=None):
    """CLI adapter for a literal UTF-8 prompt or a deployment's file format."""
    from ..backends.qwen35.engine import Engine

    bindings = Deployment() if deployment is None else deployment
    if not isinstance(bindings, Deployment):
        raise ValueError("Expected a native_program.Deployment from the factory")
    engine = Engine(checkpoint, device=device, precision=precision)
    if bindings.prepare is None:
        request = data.decode("utf-8")
        inputs = engine.tok(request, add_special_tokens=False, return_tensors="pt").to(device)
    else:
        inputs, request = bindings.prepare(engine, data)
    return execute(config, engine.model, inputs, request=request, engine=engine, precision=precision,
                   projections=bindings.projections, site_scopes=bindings.site_scopes,
                   generation_configs=bindings.generation_configs, generation_kwargs=bindings.generation_kwargs,
                   forward_kwargs=bindings.forward_kwargs).report()
