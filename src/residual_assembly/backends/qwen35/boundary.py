"""Choose between Qwen's native output and a continuation when a boundary is vetoed."""

import torch


class BoundaryReadout:
    """Group EOS and newline pieces together, including pieces with an embedded newline."""

    def __init__(self, engine):
        tokenizer = engine.tok
        self.head = engine.head
        vocab_width = self.head.weight.shape[0]
        valid = sorted(i for i in set(tokenizer.get_vocab().values()) if 0 <= i < vocab_width)
        self.eos = set()
        for config in (tokenizer, engine.model.config, engine.model.generation_config):
            ids = getattr(config, "eos_token_id", None)
            if ids is not None:
                self.eos.update([ids] if isinstance(ids, int) else ids)
        self.eos.intersection_update(range(vocab_width))

        ends = set(self.eos)
        for start in range(0, len(valid), 2048):
            batch = valid[start : start + 2048]
            pieces = tokenizer.batch_decode([[i] for i in batch], skip_special_tokens=False)
            ends.update(i for i, piece in zip(batch, pieces) if "\n" in piece)
        continuation_ids = sorted(set(valid) - ends)
        if not ends or not continuation_ids:
            raise ValueError("The tokenizer must provide both boundary and continuation tokens")
        self.ends = torch.tensor(sorted(ends), device=self.head.weight.device)
        self.content = torch.tensor(continuation_ids, device=self.head.weight.device)

    def choose(self, logits, hidden, suppress, observe):
        """Return the emitted ID and attribute the boundary–continuation logit gap."""
        scores = logits.flatten()
        boundary = int(self.ends[scores[self.ends].argmax()])
        continuation = int(self.content[scores[self.content].argmax()])
        native = int(scores.argmax())
        veto = suppress and native == boundary
        token = continuation if veto else native
        if veto and not torch.isfinite(scores[continuation]):
            raise ValueError("No finite continuation score under boundary suppression")

        # Each residual coordinate contributes its activation times the difference
        # between the two vocabulary rows. Their sum plus bias recovers the gap
        # up to the rounding used by the model's output projection.
        activation = hidden.flatten().float()
        weights = self.head.weight
        contributions = activation * (weights[boundary].float() - weights[continuation].float())
        reconstructed = float(contributions.sum())
        if self.head.bias is not None:
            reconstructed += float(self.head.bias[boundary].float() - self.head.bias[continuation].float())

        def strongest(signed):
            indices = signed.topk(min(5, signed.numel())).indices.tolist()
            return [[i, float(activation[i]), float(contributions[i])] for i in indices]

        record = dict(
            native=native,
            best_boundary=boundary,
            best_continuation=continuation,
            suppressed=suppress,
            veto=veto,
            boundary_logit=float(scores[boundary]),
            continuation_logit=float(scores[continuation]),
            margin=float(scores[boundary].float() - scores[continuation].float()),
            reconstructed_margin=reconstructed,
            toward_boundary=strongest(contributions),
            toward_continuation=strongest(-contributions),
        )
        if observe:
            record["final_normalized_hidden"] = activation.tolist()
        return token, record
