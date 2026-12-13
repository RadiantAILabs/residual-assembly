"""Frozen two-hop identity, ordered match and previous-word readouts for Qwen3.5."""
from contextlib import ExitStack
from hashlib import sha256
from importlib.resources import files

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from ....compiler.residual_lookup_plan import ASSETS, ATTENTION_BLOCKS, BANK, SPACE_RESET
from .addressing import SourceSelector
from .boundaries import cached_boundaries, features
from .digits import DigitReadout


def token_features(rows):
    log_attention = rows.float().clamp_min(1e-8).log()
    return ((log_attention - log_attention.mean(-1, keepdim=True))
            / log_attention.std(-1, unbiased=False, keepdim=True).clamp_min(.1))


def ascii_space_reference(tokenizer, embed_tokens):
    """Embed the fixed literal once with the same input layer as the request."""
    ids = tokenizer.encode(" ", add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("The literal ASCII space must encode as one token")
    return embed_tokens(torch.tensor(ids[0], device=embed_tokens.weight.device))


def word_tags(hidden, digits, bank, *, space_reference=None):
    """Tag raw embedding rows. A literal-space reference enables the optional reset."""
    if hidden.shape[-2] == 0:
        return torch.empty_like(digits, dtype=torch.long)
    starts = F.linear(features(hidden), bank["space.weight"], bank["space.bias"]).squeeze(-1) > 0
    tags = cached_boundaries(starts, digits)
    separator = F.normalize(hidden.float(), dim=-1) @ bank["lfWeight"] + bank["lfBias"] > 0
    if space_reference is not None:
        if space_reference.shape != (hidden.shape[-1],):
            raise ValueError("Expected a single literal-space embedding")
        separator |= hidden.eq(space_reference).all(dim=-1)
    after = F.pad(separator[..., :-1], (1, 0), value=False)
    return torch.where(after & tags.ne(0), 1, tags).masked_fill(separator, 0)


def ordered_choice(tags, identity, scope, ordinal, previous):
    """Group continuation mass, choose an ordered start, then score earlier starts."""
    tags = tags.masked_fill(~scope, 0)
    mass = identity.float().masked_fill(~scope, -torch.inf).softmax(-1)
    pos = torch.arange(len(tags))
    groups = torch.where(tags.eq(2), 0, pos).cummax(0).values
    grouped = torch.zeros_like(mass).scatter_add(0, groups, mass)
    left = F.pad(grouped.cummax(0).values[:-1], (1, 0))
    right = F.pad(grouped.flip([0]).cummax(0).values.flip([0])[1:], (0, 1))
    scores = torch.minimum(grouped, right if ordinal == "first" else left)
    eligible = scope & tags.eq(1)
    scores = scores.masked_fill(~eligible, -1)
    anchor = int(scores.argmax())
    if scores[anchor] <= 0:
        anchor = -1

    # RelativeAddress.features at the selected start. The eight coefficients are
    # row zero (previous) of the frozen two-direction pointer.
    delta = pos - max(anchor, 0)
    count = tags.eq(1).long().cumsum(-1)
    words = count - count[max(anchor, 0)]
    basis = torch.stack((delta, delta.abs(), words, words.abs(), words.square(),
                         tags.eq(0), tags.eq(1), tags.eq(2)), -1).float()
    pointer_scores = basis @ previous
    earlier = eligible & (pos < anchor)
    source = int(pointer_scores.masked_fill(~earlier, -torch.inf).argmax()) if earlier.any() else -1
    return dict(tags=tags.tolist(), identity_mass=mass.tolist(), ordered_scores=scores.tolist(),
                anchor=anchor, source=source, pointer_scores=pointer_scores.tolist())


class LookupReadouts:
    def __init__(self):
        assets = files("residual_assembly") / "assets"
        for name, expected in ASSETS.items():
            if sha256((assets / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Residual lookup asset digest mismatch for {name}")
        self.bank = load_file(str(assets / BANK))
        self.selector = SourceSelector()
        self.digit = DigitReadout()

    def select(self, engine, request, encoded, *, word_boundary=None):
        ids = torch.tensor([encoded.input_ids])
        embeddings = engine.body.embed_tokens(ids)
        digits = self.digit(embeddings)
        maps = []

        def observe(module, args, output):
            maps.append(output[1])

        with ExitStack() as hooks:
            for block in ATTENTION_BLOCKS:
                attn = engine.body.layers[block].self_attn
                hooks.callback(attn.register_forward_hook(observe).remove)
            engine.body(inputs_embeds=embeddings, use_cache=True)

        attention = torch.cat(maps, dim=1)
        final = token_features(attention[:, :, -1])
        _, _, ordinal = self.selector(attention[:, :, -1], digits)
        query_scores = F.conv1d(final, self.bank["operand.weight"], self.bank["operand.bias"])
        query = int(query_scores.flatten().argmax())
        operand = token_features(attention[:, :, query])
        signed_ordinal = ordinal.sign()[:, None, None].expand(-1, 1, len(encoded.input_ids)).float()
        inputs = torch.cat((final, operand, digits[:, None].float(), signed_ordinal), dim=1)
        identity = F.conv1d(inputs, self.bank["identity.weight"], self.bank["identity.bias"])
        # ordered_lookup.choice consumes predecessor.run's serialized five-decimal trace.
        identity_scores = [round(x, 5) for x in identity.flatten().tolist()]
        trace = dict(query=query, query_scores=[round(x, 5) for x in query_scores.flatten().tolist()],
                     identity_scores=identity_scores, ordinal_signal=float(ordinal.item()),
                     digit_mask=digits[0].tolist())
        scope = torch.tensor([request.relative(offset) is not None for offset in encoded.offset_mapping])
        reference = None
        if word_boundary == SPACE_RESET:
            reference = ascii_space_reference(engine.tok, engine.body.embed_tokens)
            trace["word_boundary"] = word_boundary
        elif word_boundary is not None:
            raise ValueError(f"Unknown lookup word boundary {word_boundary!r}")
        tags = word_tags(embeddings, digits, self.bank, space_reference=reference)
        choice = ordered_choice(tags[0], torch.tensor(identity_scores), scope, request.ordinal,
                                self.bank["previous"])
        return choice, trace
