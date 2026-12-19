"""Cold prefix prefill and independent SDPA candidate branches for the relation read."""

import copy
from dataclasses import dataclass, field
import math

import torch

from ...runtime.handoffs import _PARENT, operation
from .search_prompts import label_token


def reader_operation(op, request, engine, artifacts):
    """Inherit the actual interpreter packet and PC when called by a field reader."""
    parent = _PARENT.get()
    pc, instruction = 0, {"op": op}
    if op == "claim_scores":
        if parent and parent.target == "qwen.search" and parent.op == "check_claim":
            request, pc, instruction = parent.request, parent.pc, parent.instruction
        artifacts["engine"] = engine
        return operation("qwen.search", pc, op, instruction, request, artifacts, engine=engine)
    caller = "ground_field" if op == "ground_tokens" else "read_field"
    if parent and parent.target == "qwen.search" and parent.op == caller and isinstance(parent.request, dict):
        if caller == "ground_field" or ("notes" in request and request["notes"] is parent.request.get("notes")):
            request, pc, instruction = parent.request, parent.pc, parent.instruction
    artifacts["engine"] = engine
    return operation("qwen.search", pc, op, instruction, request, artifacts)


@dataclass(frozen=True, eq=False)
class RelationPrefix:
    """A single-row SDPA prefill. Each suffix forward needs an independent fork."""

    engine: object = field(repr=False)
    prefix_ids: tuple
    labels: tuple
    suffix_ids: tuple
    _cache: object = field(repr=False)

    def fork(self, engine):
        if engine is not self.engine:
            raise ValueError("Relation prefix belongs to a different engine")
        return copy.deepcopy(self._cache)


@torch.inference_mode()
def score_relation(engine, labels, prefix, suffixes, *, request=None):
    if not labels or len(labels) != len(suffixes):
        raise ValueError("Expected one scorer suffix per candidate")
    prefix_ids = engine.encode(prefix)
    rows = [engine.encode(suffix) for suffix in suffixes]
    lengths = [len(row) for row in rows]
    if not prefix_ids or min(lengths) == 0:
        raise ValueError("Expected nonempty prefix and candidate token streams")
    if len(prefix_ids) + max(lengths) > engine.body.config.max_position_embeddings:
        raise ValueError("Relation scorer exceeds the checkpoint context window")

    # The measured scorer tokenizes the shared prefix and each branch independently.
    # All branches end in the same assistant tail, so its unspaced Yes/No boundary is shared.
    for suffix, row in zip(suffixes, rows):
        if engine.encode(prefix + suffix) != prefix_ids + row:
            raise ValueError("Ambiguous relation prefix/suffix token boundary")
    prompt = prefix + suffixes[0]
    label_ids = [label_token(engine, prompt, prefix_ids + rows[0], form) for form in ("Yes", "No")]
    if label_ids[0] == label_ids[1]:
        raise ValueError("Expected distinct Yes and No tokens")

    weights = engine.head.weight[label_ids].float()
    order = sorted(range(len(rows)), key=lengths.__getitem__)
    batches = [order[i:i + 4] for i in range(0, len(order), 4)]
    candidates = [None] * len(rows)
    previous = engine.body.config._attn_implementation
    try:
        engine.body.set_attn_implementation("sdpa")
        if engine.body.config._attn_implementation != "sdpa":
            raise ValueError("Relation scorer requires SDPA attention")
        prefix_cache = engine.body(torch.tensor([prefix_ids]), use_cache=True).past_key_values
        state = RelationPrefix(engine, tuple(prefix_ids), tuple(labels), tuple(map(tuple, rows)), prefix_cache)
        with reader_operation("relation_prefix", request if request is not None else dict(prefix=prefix, suffixes=suffixes),
                              engine, dict(prefix=prefix, suffixes=tuple(suffixes), batches=batches)) as port:
            port.send("after", state, details=dict(producer="sdpa_prefill", consumer="candidate_batches"))
        for indices in batches:
            width = max(lengths[i] for i in indices)
            padded = [rows[i] + [engine.tok.eos_token_id] * (width - lengths[i]) for i in indices]
            cache = state.fork(engine)
            if len(indices) > 1:
                cache.reorder_cache(torch.zeros(len(indices), dtype=torch.long))
            hidden = engine.body(torch.tensor(padded), past_key_values=cache, use_cache=True).last_hidden_state
            last = hidden[range(len(indices)), [lengths[i] - 1 for i in indices]].float()
            for i, (yes, no) in zip(indices, (last @ weights.T).tolist(), strict=True):
                if not math.isfinite(yes) or not math.isfinite(no):
                    raise ValueError("Nonfinite relation label logit")
                candidates[i] = dict(index=i, label=labels[i], yes=yes, no=no, margin=yes - no)
    finally:
        engine.body.set_attn_implementation(previous)

    # Original note order breaks exact ties, even when every margin is negative.
    ranked = sorted(candidates, key=lambda c: c["margin"], reverse=True)
    winner = ranked[0]
    lead = winner["margin"] - ranked[1]["margin"] if len(ranked) > 1 else None
    return dict(address=winner["label"], index=winner["index"], winner_margin=winner["margin"],
                lead_over_runner_up=lead, candidates=candidates, prefix=prefix, suffixes=suffixes,
                prefix_ids=prefix_ids, suffix_ids=rows, label_ids=dict(zip(("Yes", "No"), label_ids)),
                read_positions=[len(prefix_ids) + n - 1 for n in lengths], batches=batches,
                projection_rows=2 * len(rows))
