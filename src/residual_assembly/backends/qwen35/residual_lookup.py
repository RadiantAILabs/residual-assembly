"""Execute one complete original request with the frozen residual predecessor."""
from contextlib import ExitStack
from time import monotonic

from .lookup_request import bind_sites, parse


def generate(engine, bound, config):
    """Capture normalized original-prompt pieces once and consume one per free decision."""
    import torch

    positions = bound["positions"]
    pieces = None

    def capture(module, args, output):
        nonlocal pieces
        hidden = output[0] if isinstance(output, tuple) else output
        pieces = engine.body.norm(hidden[0, positions].contiguous())

    block = engine.body.layers[config["block"]]
    with block.register_forward_hook(capture):
        out = engine.body(torch.tensor([bound["ids"]]), use_cache=True)
    if pieces is None:
        raise RuntimeError("Original-prompt residual was not captured")

    tokens, decisions = [], []
    for step in range(config["limit"]):
        state = out.last_hidden_state[:, -1]
        position = None
        if step < len(positions):
            position = positions[step]
            state = torch.lerp(state[0].float(), pieces[step].float(), config["gain"]).to(state.dtype)[None]
        logits = engine.head(state).float()
        winner = logits.argmax(dim=-1, keepdim=True)
        token = int(winner.item())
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

    return dict(tokens=tokens, stop=stop, decisions=decisions, text=text, first_line=text.partition("\n")[0],
                raw_decode=engine.tok.decode(tokens, skip_special_tokens=False),
                consumed_positions=[d["addressed_position"] for d in decisions if d["addressed_position"] is not None])


def execute(config, model, prompt):
    started = monotonic()
    req = parse(prompt)
    import torch
    from .engine import Engine
    from .operators.lookup import LookupReadouts

    # A client can already have active PyTorch thread pools. The CLI inherits OMP_NUM_THREADS.
    engine = Engine(model, configure_threads=False)
    readouts = LookupReadouts()
    loaded = monotonic()
    body_shapes, head_shapes = [], []

    def body_cost(module, args, kwargs):
        inputs = args[0] if args else kwargs["inputs_embeds"]
        body_shapes.append(list(inputs.shape[:2]))

    def head_cost(module, args):
        head_shapes.append(list(args[0].shape))

    with torch.inference_mode(), ExitStack() as hooks:
        hooks.callback(engine.body.register_forward_pre_hook(body_cost, with_kwargs=True).remove)
        hooks.callback(engine.head.register_forward_pre_hook(head_cost).remove)
        canonical = engine.tok(req.canonical, add_special_tokens=False, return_offsets_mapping=True)
        choice, trace = readouts.select(engine, parse(req.canonical), canonical)
        bound = bind_sites(engine.tok, prompt, canonical.offset_mapping, choice)
        selected = monotonic()
        stream = generate(engine, bound, config)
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
