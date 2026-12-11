"""Qwen token generation and address handoff for a single search execution."""

import math
from importlib.resources import files

import torch

from ...compiler import composition_plan
from . import composition
from .search_prompts import decode, label_token
from .search_relation import score_relation


def _calls(filename):
    source = files(__package__).joinpath(filename).read_text(encoding="utf-8")
    return composition_plan.parse(source)["generations"]


def _emission(engine, first, runs):
    # For relation reads, the address comes from the scorer and only the continuation is generated.
    ids = first + runs[-1]["tokens"]
    for run in runs:
        run["raw_text"] = decode(engine, run["tokens"])
    return dict(raw_text=decode(engine, ids), token_ids=ids, first_raw=decode(engine, first), generations=runs)


def _address_hook(engine, labels, eligible, mode, decision):
    """Observe the first projection and constrain unread and retry address decisions."""
    def projected(module, args, logits):
        scores = {label: float(logits[0, token]) for label, token in labels.items()}
        if not all(map(math.isfinite, scores.values())):
            raise ValueError("Nonfinite address label logit")
        native = int(logits.argmax())
        raw = decode(engine, [native])
        best = logits[0].float().topk(2).values
        if not torch.isfinite(best).all():
            raise ValueError("Nonfinite unrestricted address logit")
        decision.update(candidates=[dict(label=k, token=v, logit=scores[k]) for k, v in labels.items()],
                        unrestricted=dict(token=native, raw_token=raw, logit=float(best[0]),
                                          lead_over_runner_up=float(best[0] - best[1])))
        if mode == "direct" and len(eligible) == len(labels):
            decision.update(token=native, raw_token=raw, address=raw.strip() if raw.strip() in labels else None)
            return None
        ranked = sorted(eligible, key=scores.__getitem__, reverse=True)
        winner = ranked[0]
        token = labels[winner]
        lead = scores[winner] - scores[ranked[1]] if len(ranked) > 1 else None
        decision.update(address=winner, token=token, raw_token=decode(engine, [token]),
                        lead_over_runner_up=lead)
        masked = logits.new_full(logits.shape, -math.inf)
        masked[0, token] = logits[0, token]
        return masked

    return projected


class NativeSearch:
    def __init__(self, engine):
        self.engine = engine
        config = engine.body.config
        if ((config.model_type, config.hidden_size, config.num_hidden_layers) != ("qwen3_5_text", 2560, 32)
                or engine.head.weight.shape != (config.vocab_size, config.hidden_size)
                or engine.head.weight.dtype != torch.bfloat16 or config._attn_implementation != "eager"):
            raise ValueError("Expected the eager BF16 Qwen3.5-4B text backbone and vocabulary head")
        self.ground_calls = _calls("search_ground.ra")
        self.read_calls = _calls("search_read.ra")

    def ground(self, prompt):
        result = composition.execute({"generations": self.ground_calls}, self.engine, prompt)
        runs = result["generations"]
        return _emission(self.engine, runs[0]["tokens"], runs)

    @torch.inference_mode()
    def read(self, prompt, notes, mode, eligible, scorer, *, value_limit=None):
        if (not isinstance(eligible, (list, tuple)) or not eligible
                or list(eligible) != [label for label in notes if label in eligible]):
            raise ValueError("Expected a nonempty eligible subset in packet order")
        if mode not in ("direct", "unread", "relation"):
            raise ValueError(f"Unknown search read mode: {mode!r}")
        engine = self.engine
        ids = engine.encode(prompt)
        labels = {k: label_token(engine, prompt, ids, " " + k) for k in notes}
        if len(set(labels.values())) != len(labels):
            raise ValueError("Expected distinct address tokens")
        address_call, value_call = self.read_calls
        if value_limit is not None:
            value_call = dict(value_call, limit=value_limit)
        streams = {composition_plan.INPUT: (None, ids)}
        runs = []
        if mode == "relation":
            if not isinstance(scorer, (tuple, list)) or len(scorer) != 2:
                raise ValueError("Expected relation prompts for the eligible subset")
            prefix, suffixes = scorer
            if (not isinstance(prefix, str) or not isinstance(suffixes, (list, tuple))
                    or not all(isinstance(suffix, str) for suffix in suffixes)):
                raise ValueError("Expected a relation prefix and an ordered sequence of suffix strings")
            if len(eligible) < len(notes) and len(suffixes) == len(notes):
                # A caller supplying the original packet-wide scorer still scores only eligible rows.
                by_address = dict(zip(notes, suffixes))
                suffixes = [by_address[label] for label in eligible]
            decision = score_relation(engine, eligible, prefix, suffixes)
            token = labels[decision["address"]]
            decision.update(token=token, raw_token=decode(engine, [token]))
            address_artifact = address_call["bindings"][0]["name"]
            streams[address_artifact] = ("relation_scorer", [token])
        else:
            decision = {}
            hook = _address_hook(engine, labels, eligible, mode, decision)
            with engine.head.register_forward_hook(hook):
                run = composition._generate(engine, address_call, streams, {}, {})
            runs.append(run)
            token = decision["token"]
            if run["tokens"] != [token]:
                raise ValueError("Address generation differs from the selected token")
        runs.append(composition._generate(engine, value_call, streams, {}, {}))
        return dict(_emission(engine, [token], runs), selection=decision)
