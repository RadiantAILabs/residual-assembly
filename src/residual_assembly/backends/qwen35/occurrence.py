"""Execute installed occurrence instructions as interventions on Qwen's forward pass."""
from contextlib import ExitStack

import torch

from .primitives import Address, RecordSpelling, operands
from .transfer_runtime import eager_read, run_request, token_id

ROLES = ("dense", "native_gain", "count_head", "copy_native", "copy_return")


class Machine:
    def __init__(self, engine):
        self.engine = engine
        self.spelling = RecordSpelling(engine.tok)
        newline = engine.encode("\n")
        assert len(newline) == 1
        self.newline = newline[0]
        assert engine.body.embed_tokens.weight.data_ptr() == engine.head.weight.data_ptr()

    @torch.inference_mode()
    def run(self, ids, anchors, ordinals, roles, *, prefix=b"", cap=16, sites=None):
        request = dict(ids=ids, anchors=anchors, ordinals=ordinals, roles=roles, prefix=prefix, cap=cap)
        return run_request("qwen.lookup", self.engine, {}, request,
                           lambda value, stages: self._run(**value, stages=stages), sites=sites)

    @torch.inference_mode()
    def _run(self, ids, anchors, ordinals, roles, *, prefix, cap, stages):
        """Run one role per batch lane and return its generated tokens and read/write trace."""
        engine = self.engine
        if not (len(ids) == len(anchors) == len(ordinals) == len(roles)):
            raise ValueError("Expected one instruction and operand pair per lane")
        if not set(roles).issubset(ROLES):
            raise ValueError("Unknown occurrence instruction")

        source_ids = torch.as_tensor(ids, dtype=torch.long)
        anchor, ordinal = operands(anchors, ordinals)
        address = self.spelling.predecessor(source_ids, anchor, ordinal, prefix)
        if stages:
            stages.artifacts.update(source_ids=source_ids, anchors=anchor, ordinals=ordinal, address=address)
            address = Address(address.start.clone(), address.end.clone(), address.valid, address.occurrences)
            for i in range(len(roles)):
                if not address.valid[i]:
                    stages.send("predecessor", -1, None, lane=i)
                    continue
                bounds = (int(address.start[i]), int(address.end[i]))
                start, end = stages.send("predecessor", -1, bounds, lane=i, accepts=lambda b:
                                         isinstance(b, (tuple, list)) and len(b) == 2
                                         and all(token_id(p, source_ids.size(1)) for p in b) and b[0] <= b[1])
                address.start[i], address.end[i] = start, end
        if cap is None and not bool(address.valid[0]):
            raise ValueError("Invalid record input, missing occurrence, or no preceding word")
        source_embeddings = engine.body.embed_tokens(source_ids)
        newline_embedding = engine.body.embed_tokens.weight[self.newline]
        if stages:
            stages.artifacts.update(source_embeddings=source_embeddings, effective_address=address)
        head = engine.body.layers[27].self_attn
        positions = torch.arange(source_ids.size(1))[None, :]
        word_mask = (positions >= address.start[:, None]) & (positions <= address.end[:, None])
        length = address.end - address.start + 1
        if cap is None:
            cap = max(16, int(length[0]) + 1)
        lanes = torch.arange(len(source_ids))

        def enabled(names):
            return torch.tensor([role in names for role in roles]) & address.valid

        copy = enabled(("copy_native", "copy_return"))
        emit_boundary = enabled(("copy_return",))
        route = enabled(("count_head",))
        amplify = torch.tensor([role == "native_gain" for role in roles])

        def read(module, mixture, weights, values):
            if stages and not stages.decoder_active.get():
                return mixture
            mixture = mixture.clone()
            # Restrict head 1's last-position read to the addressed tokens.
            probs = weights[:, 1, -1].float() * word_mask
            mass = probs.sum(1, keepdim=True)
            head_values = values[:, 1 // module.num_key_value_groups].float()
            selected = torch.bmm((probs / mass.clamp_min(1e-30)).unsqueeze(1), head_values).squeeze(1)
            single = length == 1
            selected = torch.where(single[:, None], head_values[lanes, address.start], selected)
            routed = route & (single | (mass[:, 0] > 0))
            if stages:
                for i in routed.nonzero().flatten().tolist():
                    selected[i] = stages.tensor("read", step, selected[i], lane=i, weights=weights)
            mixture[routed, -1, 1] = selected[routed].to(mixture.dtype)
            mixture[amplify, -1, 1] *= 4
            return mixture

        rows = [
            dict(
                role=role, start=int(address.start[i]), end=int(address.end[i]),
                matches=int(address.occurrences[i]), valid=bool(address.valid[i]),
                tokens=[], text="", stop=None, copy_piece_matches=[], boundary_write=False,
            )
            for i, role in enumerate(roles)
        ]
        ids = source_ids
        if stages:
            stages.artifacts["rows"] = rows
        cache = None
        for step in range(cap):
            copying = copy & (step < length)
            returning = emit_boundary & (step == length)
            source_indices = (address.start + step).minimum(address.end)
            writes = {}
            if stages:
                for i, row in enumerate(rows):
                    if row["stop"]:
                        continue
                    if copying[i]:
                        pos = stages.send("address", step, int(source_indices[i]), lane=i, accepts=lambda p:
                                          type(p) is int and int(address.start[i]) <= p <= int(address.end[i]))
                        source_indices[i] = pos
                        writes[i] = stages.tensor("read", step, source_embeddings[i, pos], lane=i, position=pos)
                    elif returning[i]:
                        writes[i] = stages.tensor("return_lf", step, newline_embedding, lane=i)
                    elif copy[i]:
                        stages.send("release", step, None, lane=i, cache=cache)

            def write(module, args):
                residual = args[0].clone()
                residual[copying, -1] = source_embeddings[lanes[copying], source_indices[copying]]
                residual[returning, -1] = newline_embedding
                for i, value in writes.items():
                    residual[i, -1] = stages.tensor("write", step, value, lane=i, native=args[0][i, -1])
                return (residual,)

            with ExitStack() as hooks:
                if step == 0 and (route.any() or amplify.any()):
                    hooks.enter_context(eager_read(head, read))
                if copying.any() or returning.any():
                    hook = stages.decoder_hook(write) if stages else write
                    hooks.callback(engine.body.norm.register_forward_pre_hook(hook).remove)
                out = engine.body(input_ids=ids, past_key_values=cache, use_cache=True)

            cache = out.past_key_values
            states = out.last_hidden_state[:, -1]
            if stages:
                states = stages.tensor("writer", step, states, cache=cache, source_indices=source_indices)
            logits = engine.head(states)
            winners = logits.argmax(-1)
            for i, (row, winner) in enumerate(zip(rows, winners.tolist())):
                if row["stop"]:
                    continue
                if stages:
                    winner = stages.emit(step, winner, logits[i], lane=i, cache=cache)
                    winners[i] = winner
                row["tokens"].append(winner)
                row["text"] = engine.tok.decode(row["tokens"], skip_special_tokens=True)
                if copying[i]:
                    row["copy_piece_matches"].append(winner == int(source_ids[i, source_indices[i]]))
                if returning[i]:
                    row["boundary_write"] = True
                if "\n" in row["text"]:
                    row["stop"] = "LF"
                elif winner == engine.tok.eos_token_id:
                    row["stop"] = "EOS"
                elif step == cap - 1:
                    row["stop"] = "cap"
            if all(row["stop"] for row in rows):
                break
            ids = winners[:, None]
        return rows


def execute(config, model, data, anchor, ordinal, *, sites=None):
    """Execute a compiled predecessor lookup on one literal input and return its trace."""
    from .engine import Engine

    if not data or not anchor or ordinal is None or ordinal < 1:
        raise ValueError("Provide literal data, a lowercase anchor and a positive ordinal")
    engine = Engine(model)
    request = dict(data=data, anchor=anchor, ordinal=ordinal)

    def valid(value):
        return (isinstance(value, dict) and value.keys() == request.keys()
                and isinstance(value["data"], str) and isinstance(value["anchor"], str)
                and type(value["ordinal"]) is int and value["ordinal"] > 0)

    def run(value, stages):
        ids = engine.encode(value["data"])
        if not ids:
            raise ValueError("No input tokens")
        role = "copy_return" if config["finish"] == "return_lf" else "copy_native"
        return Machine(engine)._run([ids], [value["anchor"]], [value["ordinal"]], [role],
                                    prefix=b"", cap=None, stages=stages)[0]

    return run_request("qwen.lookup", engine, config, request, run, accepts=valid, sites=sites)
