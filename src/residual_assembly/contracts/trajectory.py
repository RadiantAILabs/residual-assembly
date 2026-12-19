"""Evaluate an ordered chain of observed handoffs against an independent reference."""

from dataclasses import asdict, dataclass, field
import json

MISSING = object()


@dataclass
class Observation:
    boundary: str
    step: int | None
    expected: object
    observed: object
    status: str


@dataclass
class Trajectory:
    observations: list[Observation] = field(default_factory=list)

    def check(self, boundary, step, expected, observed=MISSING):
        """Use one-based decision indices, or None for request and final checks."""
        if observed is MISSING:
            status = "unobserved"
        elif json.dumps(expected, sort_keys=True, allow_nan=False) == json.dumps(observed, sort_keys=True, allow_nan=False):
            status = "pass"
        else:
            status = "fail"
        self.observations.append(Observation(boundary, step, expected,
                                             None if observed is MISSING else observed, status))

    def report(self):
        failures = [item for item in self.observations if item.status == "fail"]
        gaps = [item for item in self.observations if item.status == "unobserved"]
        return {
            "status": "violated" if failures else "incomplete" if gaps or not self.observations else "satisfied",
            "first_divergence": asdict(failures[0]) if failures else None,
            "first_unobserved": asdict(gaps[0]) if gaps else None,
            "observations": [asdict(item) for item in self.observations],
        }
