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
_RECORDED = {
    "python.digit": (Measurement("exhaustive", "decoded token contains at least one ASCII digit",
                                 "all defined Qwen3.5-4B-Base token IDs at the original BF16 embedding", 248077, 248077),),
    "evidence.subject": tuple(Measurement("sample", "all five supplied-span judgments agree with reference",
                                         f"host-only, generated input family {family}", 420, 420, 3)
                              for family in ("literal", "named", "edition-of")),
    "evidence.handoff": (Measurement("sample", "complete handoff matches and stale citation is rejected",
                                    "host-only, caller-selected Unicode spans, synthetic character encoding", 299, 299, 2),),
    "search.read": (Measurement("sample", "exact cited color and terminated value from read then return",
                               "Base BF16, two notes and one named town per world", 4, 4, 2),),
    "residual_lookup.literal_space_reset": _RESET,
    "python.word_tags": tuple(Measurement("sample", "v3 default, all tags agree in all three variants of the world",
                                          f"Base BF16, lowercase ASCII and unsigned integers, {family}", n, 420, 3)
                              for family, n in zip(_TAG_FAMILIES, (420, 415, 420))),
}


def measurements(operation):
    """Return independent, JSON-ready reports for this public contract."""
    return [m.report() for m in _RECORDED.get(operation, ())]
