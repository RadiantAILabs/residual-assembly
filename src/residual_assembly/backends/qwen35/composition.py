"""Resolve named generation artifacts within one Qwen run."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from ...compiler import composition_plan
from ...runtime.handoffs import operation
from .composition_attention import capture_heads
from .operators.operator_hooks import digest
from .transfer_runtime import GenerationStages, _generate_ids, run_request, token_id


@dataclass
class Residual:
    model: object
    row: torch.Tensor
    origin: dict

    def for_head(self, engine, native):
        if self.model is not engine.model or self.origin["site"] != composition_plan.SITE:
            raise ValueError("Residual belongs to a different checkpoint or site")
        if (self.row.shape != native.shape or self.row.dtype != native.dtype
                or self.row.device != native.device):
            raise ValueError("Residual shape, dtype or device differs from the receiver")
        return self.row


def _bindings(call):
    captures, replacements, heads = {}, {}, {}
    for binding in call["bindings"]:
        if binding["op"] == "emit":
            output_name = binding["name"]
        elif binding["op"] == "capture":
            captures[binding["decision"]] = binding["name"]
        elif binding["op"] == "capture_attention":
            heads.setdefault(binding["decision"], []).append(binding)
        else:
            replacements[binding["decision"]] = binding["name"]
    return output_name, captures, replacements, heads


def _generate(engine, call, streams, residuals, attention, *, work=None, dtype=torch.bfloat16, stages=None):
    prompt = []
    sources = []
    for ref in call["prompt"]:
        if isinstance(ref, dict):
            address = attention[ref["name"]]
            token, read = address.read(engine)
            if stages:
                effective = stages.send("prompt_argmax", -1, token, address=address, read=read,
                                        accepts=lambda t: token_id(t, engine.head.weight.shape[0]))
                if effective != token:
                    read["projected_id"] = effective
                token = effective
            ids = [token]
            source = dict(artifact=ref["name"], producer=address.origin["generation"], address=read)
        else:
            producer, ids = streams[ref]
            source = dict(artifact=ref, producer=producer)
        start = len(prompt)
        prompt.extend(ids)
        source["prompt_range"] = [start, len(prompt)]
        sources.append(source)
    if stages:
        width = engine.head.weight.shape[0]
        prompt = stages.send("prompt", -1, prompt, phase="before", sources=sources,
                             accepts=lambda ids: isinstance(ids, list) and len(ids) == len(prompt)
                             and all(token_id(t, width) for t in ids))
    if len(prompt) + call["limit"] - 1 > engine.body.config.max_position_embeddings:
        raise ValueError(f'{call["name"]} exceeds the checkpoint context window')

    output_name, captures, replacements, heads = _bindings(call)
    saved = {}
    writes = []

    def at_head(step, native):
        if native.shape != (1, engine.body.config.hidden_size) or native.dtype != dtype:
            raise ValueError(f"Expected one {dtype} final normalized prediction row of checkpoint width")
        if not torch.isfinite(native).all():
            raise ValueError("Nonfinite final normalized prediction state")
        row = native[0]
        if stages:
            for binding in heads.get(step, []):
                stages.send("capture_attention", step, attention[binding["name"]], binding=binding)
        if step in replacements:
            name = replacements[step]
            donor = residuals[name]
            row = donor.for_head(engine, row)
            if stages:
                row = stages.tensor("replace", step, row, donor=donor, native=native[0])
            if work is not None:
                work["resident_residual_edges"] += 1
                work["cuda_residual_edges"] += int(row.device.type == "cuda")
            writes.append((step, donor, native[0].detach().clone(), row.detach().clone()))
        if step in captures:
            # Retain one effective head input, including any replacement at this decision.
            captured = stages.tensor("capture", step, row, name=captures[step]) if stages else row
            saved[step] = captured.detach().clone()
        return row.unsqueeze(0)

    def at_body(step, emitted):
        if step in heads:
            return capture_heads(engine, heads[step], call["name"], prompt, emitted, attention)
        return nullcontext()

    stream = _generate_ids(engine, prompt, token_limit=call["limit"], at_head=at_head,
                           at_body=at_body if heads else None, work=work, finite_logits=dtype == torch.float16,
                           stages=stages)
    emitted = stream["tokens"]
    if any(step >= len(emitted) for step in captures.keys() | replacements.keys() | heads.keys()):
        raise ValueError(f'{call["name"]} reached EOS before a declared binding')
    origins = []
    for step, row in saved.items():
        origin = dict(artifact=captures[step], generation=call["name"], decision=step,
                      prediction_position=len(prompt) - 1 + step, emitted_id=emitted[step],
                      site=composition_plan.SITE, shape=list(row.shape), dtype=str(row.dtype),
                      sha256=digest(row))
        residuals[captures[step]] = Residual(engine.model, row, origin)
        origins.append(origin)
    for step, bindings in heads.items():
        for binding in bindings:
            origin = attention[binding["name"]].origin
            origin["emitted_id"] = emitted[step]
            origins.append(origin)
    exported = emitted
    if stages:
        exported = stages.send("emit_tokens", len(emitted) - 1, emitted, name=output_name,
                               accepts=lambda ids: isinstance(ids, list) and len(ids) == len(emitted)
                               and all(token_id(t, width) for t in ids))
        if exported != emitted:
            stream["exported_tokens"] = exported
    streams[output_name] = (call["name"], exported)
    replacements_trace = [
        dict(artifact=replacements[step], origin=donor.origin, decision=step,
             prediction_position=len(prompt) - 1 + step, site=composition_plan.SITE,
             native_sha256=digest(native), applied_sha256=digest(applied),
             delta_l2=float((applied.float() - native.float()).norm()))
        for step, donor, native, applied in writes
    ]
    return dict(name=call["name"], prompt_sources=sources, token_artifact=output_name,
                captures=origins, replacements=replacements_trace, **stream)


def _validate_binding(config, engine, precision):
    from .engine import model_dtype

    dtype = model_dtype(precision, engine.head.weight.device.type)
    model = engine.body.config
    if ((model.model_type, model.hidden_size, model.num_hidden_layers) != ("qwen3_5_text", 2560, 32)
            or engine.head.weight.shape != (model.vocab_size, model.hidden_size)
            or engine.head.weight.dtype != dtype):
        raise ValueError(f"Expected the {precision.upper()} Qwen3.5-4B text backbone and matching vocabulary head")
    if precision == "fp16":
        if any(b["op"] == "capture_attention" for call in config["generations"] for b in call["bindings"]):
            raise ValueError("Attention observation and prompt_argmax require the BF16 composition binding")
        if (engine.model.training or engine.body is not engine.model.model
                or engine.head is not engine.model.get_output_embeddings()
                or any(p.requires_grad or p.device != engine.head.weight.device or p.dtype != dtype
                       for p in engine.model.parameters())
                or engine.model.get_input_embeddings().weight.dtype != dtype or torch.is_autocast_enabled("cuda")):
            raise ValueError("Expected a frozen single-device CUDA FP16 engine with native arithmetic")
    return dtype


@torch.inference_mode()
def execute(config, engine, prompt, *, execution="sequential", precision="bf16", batch_policy="exact", sites=None):
    """Execute validated calls against one loaded text backbone, with a fresh artifact table."""
    plan = composition_plan.build(config)

    if batch_policy not in ("exact", "candidate"):
        raise ValueError(f"Unknown composition batch policy: {batch_policy!r}")
    dtype = _validate_binding(config, engine, precision)
    def run(text, stages):
        if execution in ("batched", "shared-batched"):
            from .composition_batch import _execute_validated

            mode = "shared" if execution == "shared-batched" else execution
            return _execute_validated(config, engine, text, waves=plan["schedule"]["dispatch_groups"], mode=mode,
                                      precision=precision, batch_policy=batch_policy, dtype=dtype, stages=stages)
        if execution != "sequential":
            raise ValueError(f"Unknown composition execution mode: {execution!r}")
        return _execute_serial_ids(config, engine, engine.encode(text), precision=precision,
                                   batch_policy=batch_policy, stages=stages)

    return run_request("qwen.compose", engine, config, prompt, run, accepts=lambda v: isinstance(v, str), sites=sites)


def _execute_serial_ids(config, engine, ids, *, precision, batch_policy, stages=None):
    """Run the reference decoder on the caller's one resolved input snapshot."""
    model = engine.body.config
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    if not ids:
        raise ValueError("Composition requires nonempty literal input")
    streams = {composition_plan.INPUT: (None, ids)}
    residuals, attention = {}, {}
    work = dict(body_forwards=0, head_forwards=0, body_token_positions=0, head_rows=0,
                batched_body_forwards=0, batched_head_forwards=0, shared_prefills=0, prefills_avoided=0,
                shared_prefix_token_positions=0, verification_body_forwards=0, verification_head_forwards=0,
                corrected_native_rows=0, corrected_winners=0, resident_token_edges=0, cuda_token_edges=0,
                resident_residual_edges=0, cuda_residual_edges=0, cache_forks=0, eos_control_reads=0)
    runs = []
    if stages:
        stages.artifacts.update(streams=streams, residuals=residuals, attention=attention)
    for pc, call in enumerate(config["generations"]):
        if stages:
            artifacts = dict(stages.artifacts, generation=call["name"])
            with operation(stages.target, pc, "generate", call, stages.request, artifacts) as port:
                port.send("before", call)
                lane = GenerationStages(stages.target, call, stages.request, artifacts)
                run = _generate(engine, call, streams, residuals, attention, work=work, dtype=dtype, stages=lane)
                runs.append(port.send("after", run))
        else:
            runs.append(_generate(engine, call, streams, residuals, attention, work=work, dtype=dtype))
    work["body_layer_calls"] = work["body_forwards"] * model.num_hidden_layers
    report = dict(requested="sequential", actual="sequential", precision_binding=precision, batch_policy=batch_policy,
                  device=str(engine.head.weight.device), counter_scope="decoder-owned calls; hook and extension work unmeasured",
                  groups=[[run["name"]] for run in runs], fallbacks=[], counters=work)
    return dict(target=composition_plan.TARGET, generation_count=len(runs), generations=runs, execution=report)


def live_composition(config, checkpoint, prompt, *, execution="sequential", device="cpu", precision="bf16",
                     batch_policy="exact", sites=None):
    from .engine import Engine

    engine = Engine(checkpoint, device=device, precision=precision)
    result = execute(config, engine, prompt, execution=execution, precision=precision, batch_policy=batch_policy,
                     sites=sites)
    result["checkpoint"] = str(Path(checkpoint).resolve())
    return result
