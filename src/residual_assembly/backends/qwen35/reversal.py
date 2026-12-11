"""Native attention read and downstream replay for compiled reversal plans."""
import os
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

B = 4  # Replay batches have the same shape as the original four-lane run.
H, S, L = 1, 5, 27  # Read head, suppression head, and their zero-based block.
deadline = float(os.environ.get("FORWARD_DEADLINE_EPOCH", "inf"))


def check_time():
    if time.time() >= deadline:
        raise TimeoutError("Reached configured stop for forwards")


def padded(xs):
    """Repeat the final lane to fill the replay batch."""
    return xs + [xs[-1]] * (B - len(xs))


class Native:
    """Capture a native forward so the block-27 attention output can be edited and replayed."""

    def __init__(self, e, ids, counts):
        self.e = e
        self.ids = ids
        self.layer = e.body.layers[L]
        self.mod = self.layer.self_attn
        self.dim = self.mod.head_dim
        self.kw = {}
        native_attention = qm.eager_attention_forward

        def attention(module, q, k, v, *args, **kwargs):
            mixture, weights = native_attention(module, q, k, v, *args, **kwargs)
            if module is self.mod:
                self.values = v[:, H // module.num_key_value_groups]
                self.probs = weights[:, H, -1]
                self.mix = mixture[:, -1, H]
            return mixture, weights

        def gate(module, args, output):
            # Each query projection packs [query, gate] for each query head.
            packed = output.view(*output.shape[:2], -1, 2 * self.dim)
            self.gate = packed[:, -1, H, self.dim:].sigmoid()

        def projection(module, args):
            self.product = args[0]

        def capture(block):
            def pre(module, args, kwargs):
                self.kw[block] = kwargs
                if block == L:
                    self.residual = args[0]

            return pre

        check_time()
        with ExitStack() as stack:
            stack.enter_context(patch.object(qm, "eager_attention_forward", attention))
            stack.enter_context(self.mod.q_proj.register_forward_hook(gate))
            stack.enter_context(self.mod.o_proj.register_forward_pre_hook(projection))
            for block in range(L, len(e.body.layers)):
                layer = e.body.layers[block]
                stack.enter_context(layer.register_forward_pre_hook(capture(block), with_kwargs=True))
            self.z = e.read(ids)

        read_channels = slice(H * self.dim, (H + 1) * self.dim)
        assert torch.equal(self.product[:, -1, read_channels], self.mix * self.gate)
        counts["dense_batches"] += 1
        counts["native_gate_reproductions"] += B

    def tail(self, actions):
        """Replay (lane, source position, read gain, mute) actions and return logits and head norms."""
        check_time()
        rows = torch.tensor([action[0] for action in actions])
        projected_input = self.product.index_select(0, rows)
        before = projected_input.clone()
        heads = projected_input.view(*projected_input.shape[:2], -1, self.dim)
        read_channels = slice(H * self.dim, (H + 1) * self.dim)
        norms = []
        for lane, (row, position, scale, mute) in enumerate(actions):
            addressed_norm = None
            if position is not None:
                addressed = self.values[row, position] * self.gate[row]
                addressed_norm = addressed.float().norm().item()
                heads[lane, -1, H] = addressed * scale
            if mute:
                heads[lane, -1, S].zero_()
            norms.append(dict(
                native_h1_l2=before[lane, -1, read_channels].float().norm().item(),
                addressed_gated_l2=addressed_norm,
                actual_h1_l2=heads[lane, -1, H].float().norm().item(),
                actual_h5_l2=heads[lane, -1, S].float().norm().item(),
            ))

        hidden = self.residual.index_select(0, rows) + self.mod.o_proj(projected_input)
        # Restore only the edited slices, then verify every element against the captured input.
        for lane, (_, position, _, mute) in enumerate(actions):
            for head, edited in ((H, position is not None), (S, mute)):
                if edited:
                    channels = slice(head * self.dim, (head + 1) * self.dim)
                    projected_input[lane, -1, channels] = before[lane, -1, channels]
        assert torch.equal(projected_input, before)

        hidden = hidden + self.layer.mlp(self.layer.post_attention_layernorm(hidden))
        for block in range(L + 1, len(self.e.body.layers)):
            # The replay lanes share the native sequence shape and position/mask arguments.
            hidden = self.e.body.layers[block](hidden, **self.kw[block])
        return self.e.head(self.e.body.norm(hidden)[:, -1]).float(), norms


def choose(words, source_probs, logits, word_ids, text, bias):
    """Compare the native winner with a unique attention proposal under the fitted word biases."""
    peak = (source_probs == source_probs.max()).nonzero().flatten().tolist()
    winner = int(logits.argmax())
    winner_word = text([winner]).strip()
    proposal = words[peak[0]] if len(peak) == 1 else None
    gap = boost = None
    if proposal in bias and winner_word in bias and proposal != winner_word:
        gap = float(logits[winner] - logits[word_ids[peak[0]]])
        boost = bias[winner_word] - bias[proposal]
    return dict(
        peak=peak,
        winner=winner_word,
        proposal=proposal,
        gap=gap,
        boost=boost,
        suppress=boost is not None and boost > gap,
    )
