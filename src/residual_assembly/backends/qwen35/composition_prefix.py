"""Lower a proper symbolic prompt prefix to an unpadded native Qwen cache fork."""

import torch

from ...compiler.composition_plan import proper_prefixes


def model_fallback(engine):
    if (getattr(engine.body.config, "is_causal", True) is not True
            or engine.body.rotary_emb.rope_type != "default"):
        return "prefix sharing requires causal attention and fixed rotary frequencies"
    return None


def dispatch(groups, *, enabled, geometry_fallbacks):
    """R2 has already isolated whole-prompt forks and equal-length batches."""
    if enabled:
        groups = list(groups)
        batches = [lanes for lanes, whole in groups if not whole]
        if len(batches) > 1:  # Each remaining R2 batch has a different length.
            lanes = [lane for batch in batches for lane in batch]
            for depth, members in proper_prefixes([lane.call["prompt"] for lane in lanes]):
                sizes = [lanes[i].prompt.numel() for i in members]
                if len(set(sizes)) > 1:
                    geometry_fallbacks.append(dict(terms=lanes[members[0]].call["prompt"][:depth],
                        generations=[lanes[i].call["name"] for i in members], prompt_lengths=sizes,
                        reason="unequal lengths stay in separate unpadded batches"))
    for lanes, whole in groups:
        if not enabled or whole or len(lanes) < 2:
            yield lanes, whole, ()
            continue
        prompts = [lane.call["prompt"] for lane in lanes]
        candidates = sorted(proper_prefixes(prompts), key=lambda item: -item[0])
        used = set()
        for depth, members in candidates:
            available = [i for i in members if i not in used]
            if len(available) > 1:
                used.update(available)
                yield [lanes[i] for i in available], False, prompts[available[0]][:depth]
        remaining = [lane for i, lane in enumerate(lanes) if i not in used]
        if remaining:
            yield remaining, False, ()


def validated_cut(lanes, terms):
    """Cross-check the symbolic cut against the effective device-resident IDs."""
    if any(any(isinstance(ref, dict) for ref in lane.call["prompt"])
           or any(b["op"] == "capture_attention" for b in lane.call["bindings"]) for lane in lanes):
        return None, "attention reads and captures require their original coordinates"
    end = len(terms)
    if not end or len(lanes) < 2 or any(lane.call["prompt"][:end] != terms or
                                        len(lane.call["prompt"]) <= end for lane in lanes):
        return None, "requires common leading terms and a suffix in every lane"
    first = lanes[0]
    if len({lane.call["prompt"][end] for lane in lanes}) < 2:
        return None, "suffix terms do not diverge at the cut"
    ranges = [s["prompt_range"] for s in first.sources[:end]]
    cut = ranges[-1][1]
    size = first.prompt.numel()
    if not 0 < cut < size:
        return None, "requires nonempty effective prefix and suffix"
    suffixes = []
    for lane in lanes:
        ids = lane.prompt
        if (ids.ndim != 1 or ids.dtype != torch.long or ids.device != first.prompt.device
                or ids.numel() != size or [s["prompt_range"] for s in lane.sources[:end]] != ranges):
            return None, "requires aligned, equal-length unpadded token lanes"
        if lane is not first and not torch.equal(ids[:cut], first.prompt[:cut]):
            return None, "effective prefix IDs differ"
        suffix = ids[cut:]
        if any(torch.equal(suffix, previous) for previous in suffixes):
            return None, "effective suffix IDs coincide"
        suffixes.append(suffix)
    return cut, None


def start_suffixes(work, lanes, group, terms, cut, fork):
    """Run only the shared tokens, then give every suffix private KV/conv/recurrent state."""
    _, cache = work.body(lanes[0].prompt[None, :cut])
    if cache.get_seq_length() != cut:
        raise ValueError("Hybrid cache length differs from the common prefix")
    width = len(lanes)
    fork(cache, width, work.device)
    suffixes = torch.stack([lane.prompt[cut:] for lane in lanes])
    size = lanes[0].prompt.numel()
    positions = torch.arange(cut, size, device=work.device).expand(width, -1)

    group["body_batch_widths"].append(1)
    group["shared_prefix"] = dict(terms=terms, positions=[0, cut], suffix_positions=[cut, size],
                                  blocks=[0, work.engine.body.config.num_hidden_layers], final_norm=True)
    work.counts["shared_prefills"] += 1
    work.counts["proper_prefix_prefills"] += 1
    work.counts["proper_prefix_positions"] += cut
    work.counts["shared_prefix_token_positions"] += (width - 1) * cut
    work.counts["suffix_token_positions"] += suffixes.numel()
    work.counts["cache_forks"] += width
    return suffixes, cache, positions
