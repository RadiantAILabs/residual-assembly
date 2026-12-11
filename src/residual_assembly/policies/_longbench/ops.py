"""Passage, grid and masked readout operations for the two policy compositions."""
from functools import lru_cache
import math
from .inputs import original, parts
from .frozen_filter import source_ranges
from .passage import Binding, Public, bind, confident, host_score, public_gate, score_pair
from .support import need, observations, sha, stage


def public(row):
    doc, q, choices = parts(original(row))
    compact = bool(source_ranges(doc, q.strip(), list("ABCD")))
    return Public(compact, q, tuple(choices), doc)


def named_windows(row):
    binding = bind(public(row))
    if binding is None:
        return None
    # The policy VM transports JSON arrays. Preserve half-open character offsets.
    return dict(anchor=binding.anchor, options=[list(o) for o in binding.options],
                windows=[[[a, b, list(words)] for a, b, words in group] for group in binding.windows])


def unpack(data):
    return Binding(data["anchor"], tuple(tuple(o) for o in data["options"]),
                   tuple(tuple((a, b, tuple(s)) for a, b, s in g) for g in data["windows"]))


def calibrated_gate(data):
    return public_gate(unpack(data) if data is not None else None)


@lru_cache(maxsize=1)
def grid_scorer():
    from .compiled import GridScorer, native_scan, scalar_scan
    def checked(config, grid):
        out = native_scan(config, grid)
        if out != scalar_scan(config, grid):
            raise ArithmeticError("compiled grid state differs from portable interpreter")
        return out
    return GridScorer(checked)


def signed_grid_scores(data):
    binding = unpack(data)
    try:
        scores = [score_pair(o, binding, grid_scorer()) for o in binding.options]
    except ArithmeticError:
        return []
    reference = [score_pair(o, binding, host_score) for o in binding.options]
    return [list(pair) for pair in scores] if scores == reference and confident(scores) else []


def equal_grid_views(row, data):
    from .windows import make_case
    return make_case(public(row), unpack(data))


def unique_letter(scores):
    if not scores:
        return ""
    need(len(scores) == 4, "expected four ordered scores")
    best = max(scores)
    return "ABCD"[scores.index(best)] if scores.count(best) == 1 else ""


def unscoped_writer_scores(views):
    from . import writer
    from .live import writer_scores
    provider = observations.get()
    read = provider.scores if provider is not None else writer_scores
    def project(raw):
        scores = read(raw)
        need(isinstance(scores, list) and len(scores) == 4 and
             all(type(v) in (int, float) and math.isfinite(v) for v in scores),
             "invalid ordered trained A-D logits")
        return dict(value=unique_letter(scores), scores=scores)
    result = writer.execute(views, "unscoped", project)
    return result["trace"][-2]["decision"]["scores"]


def game_totals(game):
    return stage("game-totals", game=game)


def native_bypass(row, active):
    return stage("native-bypass", row=row, active=active)


def native_text(row):
    raw = original(row)
    obs = row.get("native_observation")
    if obs is not None:
        need(isinstance(obs, dict) and set(obs) == {"prompt_sha256", "prediction"} and
             obs["prompt_sha256"] == sha(raw.encode()) and isinstance(obs["prediction"], str),
             "native observation must bind the exact input prompt")
        return obs["prediction"]
    provider = observations.get()
    if provider is not None:
        return provider.native(raw)
    from .live import native_sample
    # A publisher ID supplies the pilot's RNG seed only. An ID-less new row uses its prompt digest.
    return native_sample(raw, row.get("id", sha(raw.encode())))


def boxed(letter):
    if not letter:
        return ""
    need(letter in tuple("ABCD"), "expected an original A-D letter")
    return "Answer: \\boxed{" + letter + "}"
