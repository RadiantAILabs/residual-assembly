"""Execute one complete original request with the frozen residual predecessor."""
from contextlib import ExitStack
from time import monotonic

from .lookup_request import bind_sites, parse
from .transfer_runtime import run_request


def generate(engine, bound, config, *, sites=None):
    """Use an already bound original-prompt writer request."""
    return run_request("qwen.residual_lookup", engine, config, bound,
                       lambda value, stages: _generate(engine, value, config, stages), sites=sites)


def _generate(engine, bound, config, stages):
    """Capture normalized original-prompt pieces once and consume one per free decision."""
    import torch

    positions = bound["positions"]
    pieces = None
    if stages:
        stages.artifacts["bound"] = bound
        stages.send("source_schedule", -1, positions)

    def capture(module, args, output):
        nonlocal pieces
        hidden = output[0] if isinstance(output, tuple) else output
        pieces = engine.body.norm(hidden[0, positions].contiguous())

    block = engine.body.layers[config["block"]]
    with block.register_forward_hook(capture):
        out = engine.body(torch.tensor([bound["ids"]]), use_cache=True)
    if pieces is None:
        raise RuntimeError("Original-prompt residual was not captured")
    if stages:
        pieces = stages.tensor("capture", -1, pieces, positions=positions)
        stages.artifacts["pieces"] = pieces

    tokens, decisions = [], []
    if stages:
        stages.artifacts["emitted"] = tokens
    for step in range(config["limit"]):
        state = out.last_hidden_state[:, -1]
        position = None
        if step < len(positions):
            position = positions[step]
            piece = pieces[step]
            if stages:
                position = stages.send("address", step, position, accepts=lambda p: type(p) is int and p in positions)
                piece = stages.tensor("read", step, pieces[positions.index(position)], position=position)
            state = torch.lerp(state[0].float(), piece.float(), config["gain"]).to(state.dtype)[None]
        elif stages:
            state = stages.tensor("release", step, state, cache=out.past_key_values)
        if stages:
            state = stages.tensor("writer", step, state, position=position, cache=out.past_key_values)
        logits = engine.head(state).float()
        winner = logits.argmax(dim=-1, keepdim=True)
        token = int(winner.item())
        if stages:
            effective = stages.emit(step, token, logits, position=position, cache=out.past_key_values)
            if effective != token:
                token = effective
                winner = winner.new_tensor([[token]])
        top = logits[0].topk(5)
        decisions.append(dict(addressed_position=position, emitted_token_id=token,
                              source_token_id=bound["ids"][position] if position is not None else None,
                              top_ids=top.indices.tolist(), top_scores=top.values.tolist()))
        tokens.append(token)
        text = engine.tok.decode(tokens, skip_special_tokens=True)
        if "\n" in text:
            stop = "LF"
            break
        if token == engine.tok.eos_token_id:
            stop = "EOS"
            break
        if len(tokens) < config["limit"]:
            out = engine.body(winner, past_key_values=out.past_key_values, use_cache=True)
    else:
        stop = "cap"

    stream = dict(tokens=tokens, stop=stop, decisions=decisions, text=text, first_line=text.partition("\n")[0],
                  raw_decode=engine.tok.decode(tokens, skip_special_tokens=False),
                  consumed_positions=[d["addressed_position"] for d in decisions if d["addressed_position"] is not None])
    if stages:
        stages.send("writer_result", len(tokens) - 1, stream)
    return stream


def execute(config, model, prompt, *, sites=None):
    started = monotonic()
    req = parse(prompt)
    from .engine import Engine
    from .operators.lookup import LookupReadouts

    # A client can already have active PyTorch thread pools. The CLI inherits OMP_NUM_THREADS.
    engine = Engine(model, configure_threads=False)
    readouts = LookupReadouts()

    def run(text, stages):
        parsed = req if text is prompt else parse(text)
        return _execute(config, model, engine, readouts, text, parsed, stages, started)

    return run_request("qwen.residual_lookup", engine, config, prompt, run,
                       accepts=lambda v: isinstance(v, str), sites=sites)


def _execute(config, model, engine, readouts, prompt, req, stages, started):
    import torch

    loaded = monotonic()
    body_shapes, head_shapes = [], []

    def body_cost(module, args, kwargs):
        inputs = args[0] if args else kwargs.get("input_ids", kwargs.get("inputs_embeds"))
        body_shapes.append(list(inputs.shape[:2]))

    def head_cost(module, args):
        head_shapes.append(list(args[0].shape))

    with torch.inference_mode(), ExitStack() as hooks:
        hooks.callback(engine.body.register_forward_pre_hook(
            stages.decoder_hook(body_cost) if stages else body_cost, with_kwargs=True).remove)
        hooks.callback(engine.head.register_forward_pre_hook(stages.decoder_hook(head_cost) if stages else head_cost).remove)
        canonical = engine.tok(req.canonical, add_special_tokens=False, return_offsets_mapping=True)
        canonical_req = parse(req.canonical)
        if stages:
            stages.artifacts.update(parsed=req, canonical=canonical)
            stages.send("bind", -1, req, canonical_request=canonical_req)
        choice, trace = readouts.select(engine, canonical_req, canonical,
                                       word_boundary=config.get("word_boundary"))
        if stages:
            stages.artifacts.update(ordered_choice=choice, canonical_scores=trace)

            def eligible(p):
                return type(p) is int and (p == -1 or (0 <= p < len(choice["tags"]) and choice["tags"][p] == 1
                       and canonical_req.relative(canonical.offset_mapping[p]) is not None))

            source = stages.send("selector", -1, choice["source"], accepts=eligible)
            choice = dict(choice, source=source)
        bound = bind_sites(engine.tok, prompt, canonical.offset_mapping, choice)
        if stages:
            stages.artifacts["effective_choice"] = choice
        selected = monotonic()
        stream = _generate(engine, bound, config, stages)
    finished = monotonic()
    return dict(**bound, **stream, canonical_prompt=req.canonical, canonical_ids=canonical.input_ids,
                canonical_offsets=canonical.offset_mapping, ordered_choice=choice, canonical_scores=trace,
                block=config["block"], gain=config["gain"], limit=config["limit"],
                cost=dict(checkpoint=str(model), device=str(engine.head.weight.device), dtype=str(engine.head.weight.dtype),
                          threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                          body_input_shapes=body_shapes, head_input_shapes=head_shapes,
                          body_forwards=len(body_shapes), head_forwards=len(head_shapes),
                          load_seconds=loaded-started, source_seconds=selected-loaded,
                          writer_seconds=finished-selected, total_seconds=finished-started))
