"""Execute ready Qwen3.5 compose lanes on one frozen, single-device model."""

from collections import defaultdict
from copy import deepcopy
from itertools import groupby
from types import FunctionType

import torch
from tokenizers import AddedToken, Tokenizer
from torch.nn.modules import module as module_hooks
from torch.overrides import _is_torch_function_mode_enabled
from torch.utils._python_dispatch import _get_current_dispatch_mode
from transformers import Qwen3_5Tokenizer, masking_utils
from transformers.activations import SiLUActivation
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from ...compiler import composition_plan as plan
from . import composition, composition_prefix
from .composition_lanes import Lane
from .engine import Engine
from .transfer_runtime import run_request


def _validate_waves(calls, waves):
    """A schedule may reorder independent calls but cannot change a single read."""
    defined = {plan.INPUT}
    seen = set()
    for wave in waves:
        if not isinstance(wave, (list, tuple)) or not wave:
            raise ValueError("Expected a nonempty ready wave")
        exported = set()
        for idx in wave:
            if type(idx) is not int or not 0 <= idx < len(calls) or idx in seen:
                raise ValueError("Invalid or repeated generation in ready waves")
            seen.add(idx)
            call = calls[idx]
            reads = {ref["name"] if isinstance(ref, dict) else ref for ref in call["prompt"]}
            reads.update(b["name"] for b in call["bindings"] if b["op"] == "replace")
            if not reads <= defined:
                raise ValueError("Scheduled a consumer before its producer completed")
            exported.update(b["name"] for b in call["bindings"] if b["op"] != "replace")
        defined.update(exported)
    if len(seen) != len(calls):
        raise ValueError("Schedule omitted a generation")


def _native_request(engine):
    """Check the request interface without binding or calling a resident extension."""
    if type(engine) is not Engine or "encode" in vars(engine):
        return False
    tok = vars(engine).get("tok")
    if type(tok) not in (Qwen3_5Tokenizer, TokenizersBackend):
        return False
    state = vars(tok)
    special = state.get("_special_tokens_map")
    return (type(state.get("_tokenizer")) is Tokenizer and type(special) is dict
            and type(special.get("eos_token")) in (str, AddedToken, type(None))
            and not any(callable(value) for value in state.values()))


def _matches_binding(engine, dtype):
    cfg = engine.body.config
    return ((cfg.model_type, cfg.hidden_size, cfg.num_hidden_layers) == ("qwen3_5_text", 2560, 32)
            and engine.head.weight.shape == (cfg.vocab_size, cfg.hidden_size) and engine.head.weight.dtype == dtype)


def _native_function(callback, module, name):
    # The scheduler loads lazily. A callback can already be installed on the
    # module before this file imports it, including one wrapped in functools.wraps.
    return (type(callback) is FunctionType and callback.__globals__ is vars(module)
            and callback.__code__.co_filename == module.__file__ and callback.__code__.co_name == name)


def _unsupported(engine, calls, dtype=torch.bfloat16):
    if _is_torch_function_mode_enabled() or _get_current_dispatch_mode() is not None:
        return "active PyTorch override mode requires source-order execution"
    if not _native_request(engine):
        return "custom resident engine, encoder or tokenizer requires source-order execution"
    if type(engine.model) is not qwen.Qwen3_5ForCausalLM or type(engine.body) is not qwen.Qwen3_5TextModel:
        return "requires the native Qwen3.5 text model"
    cfg = engine.body.config
    if type(cfg) is not qwen.Qwen3_5TextConfig:
        return "requires the native Qwen3.5 text configuration"
    attention = qwen.ALL_ATTENTION_FUNCTIONS.get_interface("eager", qwen.eager_attention_forward)
    mask = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS.get("eager")
    if (attention is not qwen.eager_attention_forward or mask is not masking_utils.eager_mask
            or not _native_function(attention, qwen, "eager_attention_forward")
            or not _native_function(mask, masking_utils, "eager_mask")
            or not _native_function(masking_utils.causal_mask_function, masking_utils, "causal_mask_function")
            or not _native_function(masking_utils.sdpa_mask, masking_utils, "sdpa_mask")
            or not _native_function(qwen.create_causal_mask, masking_utils, "create_causal_mask")
            or not _native_function(qwen.create_recurrent_attention_mask, masking_utils,
                                    "create_recurrent_attention_mask")):
        return "custom eager attention or mask implementation requires source-order execution"

    # Inspect registered children and state directly. Calling an unknown child's
    # modules()/parameters() or a replaced embedding accessor is itself observable.
    native_types = {qwen.Qwen3_5ForCausalLM, qwen.Qwen3_5TextModel, qwen.Qwen3_5DecoderLayer,
                    qwen.Qwen3_5MLP, qwen.Qwen3_5TextRotaryEmbedding, qwen.Qwen3_5Attention,
                    qwen.Qwen3_5GatedDeltaNet, qwen.Qwen3_5RMSNorm, qwen.Qwen3_5RMSNormGated,
                    torch.nn.ModuleList, torch.nn.Embedding, torch.nn.Linear, torch.nn.Conv1d, SiLUActivation}
    if module_hooks._global_forward_hooks or module_hooks._global_forward_pre_hooks:
        return "external hooks require source-order execution"
    modules = [engine.model]
    seen = set()
    parameters = []
    buffers = []
    while modules:
        m = modules.pop()
        if id(m) in seen:
            continue
        seen.add(id(m))
        if type(m) not in native_types:
            return "non-native module class requires source-order execution"
        state = vars(m)
        if (m.training or m._forward_hooks or m._forward_pre_hooks or m._compiled_call_impl is not None
                or any(callable(v) for v in state.values()) or state.get("config", cfg) is not cfg):
            return "training, custom module behavior or hooks require source-order execution"
        if type(m) is torch.nn.Embedding and m.max_norm is not None:
            return "embedding max_norm updates checkpoint weights during forward"
        if any(type(registry) is not dict for registry in (m._modules, m._parameters, m._buffers)):
            return "custom module state requires source-order execution"
        modules.extend(child for child in m._modules.values() if child is not None)
        parameters.extend(p for p in m._parameters.values() if p is not None)
        buffers.extend(b for b in m._buffers.values() if b is not None)
    if (any(type(p) is not torch.nn.Parameter for p in parameters)
            or any(type(b) is not torch.Tensor for b in buffers)):
        return "custom tensor state requires source-order execution"
    if (engine.body is not engine.model._modules.get("model") or engine.head is not engine.model._modules.get("lm_head")
            or type(engine.head) is not torch.nn.Linear or type(engine.body.embed_tokens) is not torch.nn.Embedding):
        return "body and embeddings must belong to the native checkpoint"
    if not _matches_binding(engine, dtype):
        return "request changed the checkpoint precision or shape"
    if (cfg._attn_implementation != "eager" or type(cfg.rope_parameters) is not dict
            or cfg.rope_parameters.get("rope_type") != "default" or len(engine.body.layers) != 32
            or type(cfg.layer_types) is not list or cfg.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 8):
        return "requires eager attention, default RoPE and the 4B hybrid layout"
    device = engine.head.weight.device
    if device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(device.type):
        return "requires one CPU or CUDA device and native checkpoint arithmetic"
    if any(p.requires_grad or p.device != device for p in parameters) or any(b.device != device for b in buffers):
        return "requires a frozen single-device model"
    if engine.body.embed_tokens.weight.shape != engine.head.weight.shape:
        return "input embedding and vocabulary head shapes differ"
    if engine.body.embed_tokens.weight.dtype != engine.head.weight.dtype:
        return "embedding and vocabulary head precision differ"
    return None


_COUNT_NAMES = """
body_forwards head_forwards body_token_positions body_layer_calls head_rows
proper_prefix_prefills proper_prefix_positions suffix_token_positions
batched_body_forwards batched_head_forwards shared_prefills prefills_avoided
shared_prefix_token_positions verification_body_forwards verification_head_forwards
corrected_native_rows corrected_winners resident_token_edges cuda_token_edges
resident_residual_edges cuda_residual_edges resident_attention_edges cuda_attention_edges
source_order_fallbacks cache_forks eos_control_reads
""".split()


class Work:
    def __init__(self, engine, mode, batch_policy):
        self.engine = engine
        self.counts = dict.fromkeys(_COUNT_NAMES, 0)
        self.groups = []
        self.prefix_geometry_fallbacks = []
        self.first_error = float("inf")
        self.validate_before_head = False
        self.requested = "shared-batched" if mode == "shared" else "batched"
        self.batch_policy = batch_policy
        self.device = engine.head.weight.device

    def body(self, ids, cache=None, *, position_ids=None):
        coordinates = {} if position_ids is None else {"position_ids": position_ids}
        out = self.engine.body(input_ids=ids, past_key_values=cache, use_cache=True, **coordinates)
        self.counts["body_forwards"] += 1
        self.counts["body_layer_calls"] += self.engine.body.config.num_hidden_layers
        self.counts["body_token_positions"] += ids.numel()
        self.counts["batched_body_forwards"] += int(ids.shape[0] > 1)
        row = out.last_hidden_state[:, -1]
        if row.dtype != self.engine.head.weight.dtype or row.shape != (len(ids), self.engine.body.config.hidden_size):
            raise ValueError("Expected a final normalized row of checkpoint dtype and width per lane")
        return row, out.past_key_values

    def check_rows(self, lanes, rows):
        """Keep source predecessors running if an observing program has an invalid row."""
        finite = torch.isfinite(rows).all(dim=-1)
        for lane, valid in zip(lanes, finite):
            lane.finite.append(valid)
        if self.validate_before_head and not finite.all():
            for lane, valid in zip(lanes, finite.tolist()):
                if not valid:
                    self.first_error = min(self.first_error, lane.source_index)
            return [i for i, lane in enumerate(lanes) if lane.source_index < self.first_error]
        return None

    def emit(self, lanes, step, rows, residuals):
        effective = [lane.at_head(self.engine, step, row, residuals) for lane, row in zip(lanes, rows)]
        head_input = effective[0].unsqueeze(0) if len(effective) == 1 else torch.stack(effective)
        logits = self.engine.head(head_input)
        self.counts["head_forwards"] += 1
        self.counts["head_rows"] += len(lanes)
        self.counts["batched_head_forwards"] += int(len(lanes) > 1)
        winners = logits.argmax(dim=-1)
        for lane, token in zip(lanes, winners):
            lane.winners.append(token)
        if head_input.dtype == torch.float16:
            for lane, finite in zip(lanes, torch.isfinite(logits).all(dim=-1)):
                lane.logits_finite.append(finite)
        return winners

    def stopped_at_eos(self, lane, step):
        if lane.missing_binding(step + 1):
            self.first_error = min(self.first_error, lane.source_index)

    def report(self):
        geometry = "singleton body and head" if self.batch_policy == "exact" else "native batch; qualify against serial"
        report = dict(requested=self.requested, actual="scheduled", device=str(self.device),
                    precision_binding="fp16" if self.engine.head.weight.dtype == torch.float16 else "bf16",
                    batch_policy=self.batch_policy, geometry=geometry, counters=self.counts, groups=self.groups,
                    fallbacks=[], counter_scope="decoder body and vocabulary projections, including active batch width")
        if self.prefix_geometry_fallbacks:
            report["proper_prefix_geometry_fallbacks"] = self.prefix_geometry_fallbacks
        return report


def _fork(cache, count, device):
    """HF reorder_cache index-selects distinct writable rows for *both* layer types."""
    if (type(cache) is not DynamicCache or len(cache.layers) != 32
            or any(type(layer) not in (DynamicLayer, LinearAttentionLayer) for layer in cache.layers)):
        raise ValueError("Expected the Qwen3.5 full-attention and linear-attention dynamic cache")
    cache.reorder_cache(torch.zeros(count, device=device, dtype=torch.long))


def _run_group(work, lanes, residuals, shared, prefix_terms=()):
    """Equal-length, unpadded prompts. At each decision only live lanes enter Qwen."""
    engine = work.engine
    size = lanes[0].prompt.numel()
    width = len(lanes)
    group = dict(generations=[lane.call["name"] for lane in lanes], prompt_length=size,
                 body_batch_widths=[], head_batch_widths=[], shared_prefix=None)
    work.groups.append(group)
    if shared:
        group["shared_prefix"] = dict(terms=lanes[0].call["prompt"], positions=[0, size],
                                      blocks=[0, engine.body.config.num_hidden_layers], final_norm=True)
        work.counts["shared_prefills"] += 1
        work.counts["prefills_avoided"] += width - 1
        work.counts["shared_prefix_token_positions"] += size * (width - 1)
    token_edges = sum(s["producer"] is not None and "address" not in s for lane in lanes for s in lane.sources)
    attention_edges = sum("address" in s for lane in lanes for s in lane.sources)
    work.counts["resident_token_edges"] += token_edges
    work.counts["resident_attention_edges"] += attention_edges
    if work.device.type == "cuda":
        work.counts["cuda_token_edges"] += token_edges
        work.counts["cuda_attention_edges"] += attention_edges
    if work.batch_policy == "exact" or lanes[0].heads:
        group["execution"] = "shared-singleton" if shared else "singleton"
        if width > 1:
            group["batch_ineligible"] = "width-changing kernels have no universal bitwise equivalence"
        _singletons(work, lanes, residuals, shared, group)
    else:
        group["execution"] = "native-batch" if width > 1 else "singleton"
        suffix_start = None
        if prefix_terms and width > 1:
            cut, reason = composition_prefix.validated_cut(lanes, prefix_terms)
            if reason:
                group["proper_prefix_ineligible"] = reason
            else:
                suffix_start = composition_prefix.start_suffixes(work, lanes, group, prefix_terms, cut, _fork)
                group["execution"] = "proper-prefix-batch"
        _batch(work, lanes, residuals, shared, group, suffix_start)


def _singletons(work, lanes, residuals, shared, group):
    # All body and vocabulary reductions see the serial shape. A fork retains
    # the original layout and values of KV, convolution and recurrent states.
    if shared:
        seed_row, seed_cache = work.body(lanes[0].prompt.unsqueeze(0))
        group["body_batch_widths"].append(1)
    for i, lane in enumerate(lanes):
        if lane.source_index >= work.first_error:
            continue
        ids, cache = lane.prompt.unsqueeze(0), None
        for step in range(lane.call["limit"]):
            if shared and step == 0:
                rows, cache = seed_row, seed_cache
            else:
                with lane.observe(work.engine, step):
                    rows, cache = work.body(ids, cache)
                group["body_batch_widths"].append(1)
            if work.check_rows([lane], rows) is not None:
                break
            winner = work.emit([lane], step, rows, residuals)
            group["head_batch_widths"].append(1)
            if step + 1 == lane.call["limit"]:
                break
            if work.engine.tok.eos_token_id is not None:
                work.counts["eos_control_reads"] += 1
                if bool(winner == work.engine.tok.eos_token_id):
                    work.stopped_at_eos(lane, step)
                    break
            if shared and step == 0 and i < len(lanes) - 1:
                cache = deepcopy(seed_cache)
                work.counts["cache_forks"] += 1
            ids = winner.reshape(1, 1)


def _batch(work, lanes, residuals, shared, group, suffix_start=None):
    if suffix_start is None:
        ids = lanes[0].prompt[None] if shared else torch.stack([lane.prompt for lane in lanes])
        cache = positions = None
    else:
        ids, cache, positions = suffix_start
    step = 0
    while lanes:
        group["body_batch_widths"].append(ids.shape[0])
        # The stock body builds its causal KV mask and unpadded recurrent mask
        # from the cache and absolute text positions. Later decodes use the updated cache.
        rows, cache = work.body(ids, cache, position_ids=positions)
        positions = None
        if shared and step == 0:
            rows = rows.expand(len(lanes), -1)
        remaining = work.check_rows(lanes, rows)
        if remaining is not None:
            if not remaining:
                break
            select = torch.tensor(remaining, dtype=torch.long, device=work.device)
            rows = rows.index_select(0, select)
            lanes = [lanes[i] for i in remaining]
            if not (shared and step == 0):
                cache.reorder_cache(select)
        winners = work.emit(lanes, step, rows, residuals)
        group["head_batch_widths"].append(len(lanes))
        active = [i for i, lane in enumerate(lanes) if step + 1 < lane.call["limit"]]
        if not active:
            break
        # Only continuation bits cross the device boundary. IDs remain tensors.
        eos = work.engine.tok.eos_token_id
        if eos is not None:
            stopped = (winners == eos).tolist()
            work.counts["eos_control_reads"] += 1
            for i in active:
                if stopped[i]:
                    work.stopped_at_eos(lanes[i], step)
            active = [i for i in active if not stopped[i] and lanes[i].source_index < work.first_error]
        if not active:
            break
        select = torch.tensor(active, dtype=torch.long, device=work.device)
        if shared and step == 0:
            if len(active) > 1:
                _fork(cache, len(active), work.device)
                work.counts["cache_forks"] += len(active)
        elif len(active) < len(lanes):
            cache.reorder_cache(select)
        ids = winners.index_select(0, select).unsqueeze(1)
        lanes = [lanes[i] for i in active]
        step += 1


def _groups(lanes, mode):
    by_prompt = defaultdict(list)
    by_length = defaultdict(list)
    for lane in lanes:
        # Names have one definition and type within the program, including addresses.
        terms = tuple(ref["name"] if isinstance(ref, dict) else ref for ref in lane.call["prompt"])
        by_prompt[terms].append(lane)
    for siblings in by_prompt.values():
        if mode == "shared" and len(siblings) > 1:
            yield siblings, True
        else:
            by_length[siblings[0].prompt.numel()].extend(siblings)
    for compatible in by_length.values():
        yield compatible, False


@torch.inference_mode()
def execute_scheduled(config, engine, prompt, *, waves, mode, precision="bf16", batch_policy="exact", sites=None):
    """Run a compiler schedule. Return the serial result contract plus physical telemetry."""
    if batch_policy not in ("exact", "candidate"):
        raise ValueError(f"Unknown composition batch policy: {batch_policy!r}")
    if mode not in ("shared", "batched"):
        raise ValueError("Expected batched or shared composition execution")
    plan.build(config)
    calls = config["generations"]
    waves = list(waves)
    _validate_waves(calls, waves)
    dtype = composition._validate_binding(config, engine, precision)
    def run(text, stages):
        return _execute_validated(config, engine, text, waves=waves, mode=mode, precision=precision,
                                  batch_policy=batch_policy, dtype=dtype, stages=stages)

    return run_request("qwen.compose", engine, config, prompt, run, accepts=lambda v: isinstance(v, str), sites=sites)


def _execute_validated(config, engine, prompt, *, waves, mode, precision, batch_policy, dtype, stages=None):
    """Both callers have validated the plan and precision before encoding."""
    calls = config["generations"]
    # An encoder may even remove its own override. Remember how the request
    # entered, then inspect the model that will actually receive its IDs.
    native_request = stages is None and _native_request(engine)
    ids = engine.encode(prompt)
    if stages:
        reason = "active stage handoffs require single-lane source-order execution"
    elif native_request:
        reason = _unsupported(engine, calls, dtype)
    else:
        reason = "custom resident engine, encoder or tokenizer requires source-order execution"
    if not reason and (type(ids) is not list or any(type(token) is not int for token in ids)):
        reason = "custom token IDs require source-order execution"
    proper = mode == "shared" and batch_policy == "candidate"
    if not reason and proper:
        reason = composition_prefix.model_fallback(engine)
    if reason:
        result = composition._execute_serial_ids(config, engine, ids, precision=precision,
                                                 batch_policy="exact" if stages else batch_policy, stages=stages)
        result["execution"].update(requested="shared-batched" if mode == "shared" else mode, fallbacks=[reason])
        if stages:
            result["execution"]["requested_batch_policy"] = batch_policy
        result["execution"]["counters"].update(resident_attention_edges=0, cuda_attention_edges=0,
                                               source_order_fallbacks=1)
        return result
    if not ids:
        raise ValueError("Composition requires nonempty literal input")
    work = Work(engine, mode, batch_policy)
    streams = {plan.INPUT: (None, torch.tensor(ids, dtype=torch.long, device=work.device))}
    residuals, attention = {}, {}
    ordered = [None] * len(calls)
    observers = {i for i, call in enumerate(calls) if any(b["op"] == "capture_attention" for b in call["bindings"])}
    if observers:
        work.validate_before_head = True
        # A hook observes a particular singleton cache and may fail at that source site.
        # Split at its source index, keeping adjacent independent receivers batchable.
        wave_of = {i: n for n, wave in enumerate(waves) for i in wave}

        def barrier(i):
            return calls[i]["name"] if i in observers else wave_of[i]

        waves = [list(group) for _, group in groupby(range(len(calls)), barrier)]
    # An earlier source call may be in a later wave. Finish all source predecessors
    # of an error before publishing it. No oracle replay or partial result is needed.
    for wave in waves:
        ready = []
        for i in sorted(wave):
            if i >= work.first_error:
                break
            try:
                lane = Lane.resolve(engine, calls[i], streams, source_index=i, attention=attention)
            except ValueError as exc:
                ordered[i], work.first_error = exc, i
                break
            ordered[i] = lane
            ready.append(lane)
        groups = _groups(ready, mode)
        for group, shared, terms in composition_prefix.dispatch(
                groups, enabled=proper, geometry_fallbacks=work.prefix_geometry_fallbacks):
            group = [lane for lane in group if lane.source_index < work.first_error]
            if not group:
                continue
            try:
                _run_group(work, group, residuals, shared and len(group) > 1, terms)
            except ValueError as exc:
                if not group[0].heads:
                    raise
                # A source predecessor may still have a deferred finite-row error.
                work.first_error = group[0].source_index
                ordered[work.first_error] = exc
                continue
            for lane in group:
                if lane.source_index >= work.first_error:
                    continue
                streams[lane.export] = (lane.call["name"], torch.stack(lane.winners))
                work.counts["resident_residual_edges"] += len(lane.writes)
                if work.device.type == "cuda":
                    work.counts["cuda_residual_edges"] += len(lane.writes)
    runs = []
    for lane in ordered:
        if isinstance(lane, ValueError):
            raise lane
        runs.append(lane.render(engine.tok.eos_token_id))
    return dict(target=plan.TARGET, generation_count=len(runs), generations=runs, execution=work.report())
