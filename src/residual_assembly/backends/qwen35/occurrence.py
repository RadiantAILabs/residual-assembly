"""Execute installed occurrence instructions as interventions on Qwen's forward pass."""
from contextlib import ExitStack
from unittest.mock import patch

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

from .primitives import RecordSpelling, operands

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
    def run(self, ids, anchors, ordinals, roles, *, prefix=b"", cap=16):
        """Run one role per batch lane and return its generated tokens and read/write trace."""
        engine = self.engine
        if not (len(ids) == len(anchors) == len(ordinals) == len(roles)):
            raise ValueError("Expected one instruction and operand pair per lane")
        if not set(roles).issubset(ROLES):
            raise ValueError("Unknown occurrence instruction")

        source_ids = torch.as_tensor(ids, dtype=torch.long)
        anchor, ordinal = operands(anchors, ordinals)
        address = self.spelling.predecessor(source_ids, anchor, ordinal, prefix)
        source_embeddings = engine.body.embed_tokens(source_ids)
        newline_embedding = engine.body.embed_tokens.weight[self.newline]
        head = engine.body.layers[27].self_attn
        positions = torch.arange(source_ids.size(1))[None, :]
        word_mask = (positions >= address.start[:, None]) & (positions <= address.end[:, None])
        length = address.end - address.start + 1
        lanes = torch.arange(len(source_ids))

        def enabled(names):
            return torch.tensor([role in names for role in roles]) & address.valid

        copy = enabled(("copy_native", "copy_return"))
        emit_boundary = enabled(("copy_return",))
        route = enabled(("count_head",))
        amplify = torch.tensor([role == "native_gain" for role in roles])
        original_attention = qm.eager_attention_forward

        def read(module, q, keys, values, *args, **kwargs):
            mixture, weights = original_attention(module, q, keys, values, *args, **kwargs)
            if module is not head:
                return mixture, weights
            mixture = mixture.clone()
            # Restrict head 1's last-position read to the addressed tokens.
            probs = weights[:, 1, -1].float() * word_mask
            mass = probs.sum(1, keepdim=True)
            head_values = values[:, 1 // module.num_key_value_groups].float()
            selected = torch.bmm((probs / mass.clamp_min(1e-30)).unsqueeze(1), head_values).squeeze(1)
            single = length == 1
            selected = torch.where(single[:, None], head_values[lanes, address.start], selected)
            routed = route & (single | (mass[:, 0] > 0))
            mixture[routed, -1, 1] = selected[routed].to(mixture.dtype)
            mixture[amplify, -1, 1] *= 4
            return mixture, weights

        rows = [
            dict(
                role=role, start=int(address.start[i]), end=int(address.end[i]),
                matches=int(address.occurrences[i]), valid=bool(address.valid[i]),
                tokens=[], text="", stop=None, copy_piece_matches=[], boundary_write=False,
            )
            for i, role in enumerate(roles)
        ]
        ids = source_ids
        cache = None
        for step in range(cap):
            copying = copy & (step < length)
            returning = emit_boundary & (step == length)
            source_indices = (address.start + step).minimum(address.end)

            def write(module, args):
                residual = args[0].clone()
                residual[copying, -1] = source_embeddings[lanes[copying], source_indices[copying]]
                residual[returning, -1] = newline_embedding
                return (residual,)

            with ExitStack() as hooks:
                if step == 0 and (route.any() or amplify.any()):
                    hooks.enter_context(patch.object(qm, "eager_attention_forward", read))
                if copying.any() or returning.any():
                    hooks.callback(engine.body.norm.register_forward_pre_hook(write).remove)
                out = engine.body(input_ids=ids, past_key_values=cache, use_cache=True)

            cache = out.past_key_values
            winners = engine.head(out.last_hidden_state[:, -1]).argmax(-1)
            for i, (row, winner) in enumerate(zip(rows, winners.tolist())):
                if row["stop"]:
                    continue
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


def execute(config, model, data, anchor, ordinal):
    """Execute a compiled predecessor lookup on one literal input and return its trace."""
    from .engine import Engine

    if not data or not anchor or ordinal is None or ordinal < 1:
        raise ValueError("Provide literal data, a lowercase anchor and a positive ordinal")
    engine = Engine(model)
    ids = engine.encode(data)
    if not ids:
        raise ValueError("No input tokens")

    role = "copy_return" if config["finish"] == "return_lf" else "copy_native"
    machine = Machine(engine)
    anchors, ordinals = operands([anchor], [ordinal])
    address = machine.spelling.predecessor(torch.tensor([ids]), anchors, ordinals)
    if not bool(address.valid[0]):
        raise ValueError("Invalid record input, missing occurrence, or no preceding word")
    length = int(address.end[0] - address.start[0]) + 1
    return machine.run([ids], [anchor], [ordinal], [role], cap=max(16, length + 1))[0]
