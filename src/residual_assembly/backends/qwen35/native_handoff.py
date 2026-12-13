"""Call native Transformers forward or generation and optionally edit live Qwen outputs."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial


def _call_with_inputs(call, model_inputs, kwargs):
    if isinstance(model_inputs, Mapping):
        return call(**model_inputs, **kwargs)
    if model_inputs is None:
        return call(**kwargs)
    return call(model_inputs, **kwargs)


def forward(model, model_inputs, **forward_kwargs):
    """Call the model once in the caller's mode and return its native result.

    Expand every mapping entry as a keyword argument. A non-mapping supplies
    one positional input, and None leaves all inputs to forward_kwargs or the
    model's defaults. Calling the model preserves its PyTorch hooks and autograd.
    """
    return _call_with_inputs(model, model_inputs, forward_kwargs)


def execute(model, model_inputs, *, generation_config=None, **generation_kwargs):
    """Return the native generate result. A mapping supplies named model inputs.

    A tensor supplies the native positional input. None uses the model's default
    inputs. All generation settings, including cache and RNG policy, belong to
    the caller and the model.
    """
    if generation_config is not None:
        generation_kwargs["generation_config"] = generation_config
    return _call_with_inputs(model.generate, model_inputs, generation_kwargs)


_MODULE_PREFIX = "module:"


def _site_modules(model, *, include_named=False):
    # ForConditionalGeneration nests its text decoder inside the multimodal body.
    body = getattr(model.model, "language_model", model.model)
    sites = {"embeddings": body.embed_tokens}
    for index, block in enumerate(body.layers):
        name = f"block[{index}]"
        sites[name] = block
        for suffix, attr in (("full_attention", "self_attn"), ("linear_attention", "linear_attn"), ("mlp", "mlp")):
            module = getattr(block, attr, None)
            if module is not None:
                sites[f"{name}.{suffix}"] = module
    sites["final_norm"] = body.norm
    sites["logits"] = model.get_output_embeddings()
    sites["token_boundary"] = model
    if include_named:
        sites.update((_MODULE_PREFIX + path, module) for path, module in model.named_modules() if path)
    return sites


def available_sites(model, *, include_named=False):
    """Return a tuple of site names for this Qwen3.5 model's physical modules.

    Block indices are zero-based. For example, a decoder whose first block
    uses linear attention exposes block[0], block[0].linear_attention and
    block[0].mlp for that block. With include_named=True, append
    `module:<path>` for every nonempty path in model.named_modules(), e.g.
    `module:model.layers.3.self_attn.q_proj` on the text LM. These paths
    refer to the loaded model's actual hierarchy. A hook fires when PyTorch
    calls that module, and receives its whole output. On gated Qwen attention
    q_proj includes the query and gate. Linear attention's in_proj_qkv emits
    packed Q/K/V. Head reshapes, splits and functional kernels have no
    independent module hooks.
    """
    return tuple(_site_modules(model, include_named=include_named))


@contextmanager
def native_sites(model, handlers):
    """Temporarily observe or replace the native outputs at selected sites.

    Keys are convenience names or exact `module:<path>` names from
    available_sites(model, include_named=True), resolved on scope entry.
    Each handler receives (module, positional_args, output), as in a PyTorch
    forward hook. Return None for pass-through or a replacement in the native
    output structure. For example, full attention returns (states, weights).
    At token_boundary the output is the entire model forward result, including
    logits and past_key_values. Transformers consumes that result for decoding
    and cache carry. Its processors, stopping criteria and streamers retain
    their usual points in token selection.

    Nested scopes compose in registration order. Handlers follow the current
    Python execution context (including inherited async contexts) for the
    lifetime of the scope. Independent contexts have independent handlers.

    For example, to negate the first block's residual in each native forward::

        with native_sites(model, {"block[0]": lambda module, args, states: -states}):
            result = execute(model, tokenizer("Hello", return_tensors="pt"), max_new_tokens=2)
    """
    if not handlers:
        yield
        return

    include_named = any(isinstance(name, str) and name.startswith(_MODULE_PREFIX) for name in handlers)
    sites = _site_modules(model, include_named=include_named)
    bindings = []
    for name, handler in handlers.items():
        if name not in sites:
            raise ValueError(f"Unavailable native site {name!r}. See available_sites(model, include_named=True).")
        if not callable(handler):
            raise TypeError(f"Expected a callable handler for native site {name!r}")
        bindings.append((sites[name], handler))

    active = ContextVar("native_sites_active", default=False)

    def dispatch(handler, module, args, output):
        if active.get():
            return handler(module, args, output)

    with ExitStack() as hooks:
        for module, handler in bindings:
            hook = partial(dispatch, handler)
            hooks.enter_context(module.register_forward_hook(hook))
        token = active.set(True)
        try:
            yield
        finally:
            active.reset(token)
