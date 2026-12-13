"""Recorded behavioral checks for the exact endpoints named below.

Software conformance witnesses for the entire catalog are stored on Operation.
An empty list means this register contains no behavioral measurement for that ID.
"""

from dataclasses import asdict, dataclass

from ..language.reliability import lower_bound


@dataclass(frozen=True)
class Measurement:
    method: str
    endpoint: str
    inputs: str
    successes: int
    trials: int
    family_count: int = 1

    def report(self):
        row = asdict(self)
        if self.method == "sample":
            row.update(pointwise_95_lower=lower_bound(self.successes, self.trials),
                       simultaneous_95_lower=lower_bound(self.successes, self.trials, .05 / self.family_count))
        return row


_TAG_FAMILIES = ("short common words", "split lowercase nonce words", "repeated words with integers")
_RESET = tuple(Measurement("sample", "all tags agree in all three variants of the world",
                          f"Base BF16, lowercase ASCII and unsigned integers, {family}", 420, 420, 3)
               for family in _TAG_FAMILIES)
_PERMUTATIONS = "Base BF16, 16 historical and 16 fresh pair-swap and deinterleave lists; aligned prompt, RETURN LF"
_CUES = "Base BF16, eight stage-manager packets, relation-directed final read with complete named history"
_DIRECTED_CUES = (
    Measurement("fixed_panel", "correct final cue source", _CUES, 8, 8),
    Measurement("fixed_panel", "all three source addresses and the exact cue", _CUES, 7, 8),
)
_RECORDED = {
    "literal.return_lf": (Measurement("fixed_panel", "LF won on the first exhausted decision after the intact content",
                                     "Base BF16, 192 archived mixed-reversal, pair-swap and deinterleave lists", 192, 192),),
    "literal.single_head": (Measurement("fixed_panel", "exact terminated output line", _PERMUTATIONS, 7, 32),),
    "literal.retry_fitted": (Measurement("fixed_panel", "exact terminated output line", _PERMUTATIONS, 32, 32),),
    "literal.read": (Measurement("fixed_panel", "always-fitted writer produced the exact terminated line",
                                _PERMUTATIONS, 32, 32),),
    "python.digit": (Measurement("exhaustive", "decoded token contains at least one ASCII digit",
                                 "all defined Qwen3.5-4B-Base token IDs at the original BF16 embedding", 248077, 248077),),
    "evidence.subject": tuple(Measurement("sample", "all five supplied-span judgments agree with reference",
                                         f"host-only, generated input family {family}", 420, 420, 3)
                              for family in ("literal", "named", "edition-of")),
    "evidence.handoff": (Measurement("sample", "complete handoff matches and stale citation is rejected",
                                    "host-only, caller-selected Unicode spans, synthetic character encoding", 299, 299, 2),),
    "search.read": (Measurement("sample", "exact cited color and terminated value from read then return",
                               "Base BF16, two notes and one named town per world", 4, 4, 2),
                    *_DIRECTED_CUES),
    "search.read.relation": _DIRECTED_CUES,
    "residual_lookup.literal_space_reset": _RESET,
    "python.word_tags": tuple(Measurement("sample", "v3 default, all tags agree in all three variants of the world",
                                          f"Base BF16, lowercase ASCII and unsigned integers, {family}", n, 420, 3)
                              for family, n in zip(_TAG_FAMILIES, (420, 415, 420))),
}


def measurements(operation):
    """Return independent, JSON-ready reports for this public contract."""
    return [m.report() for m in _RECORDED.get(operation, ())]
