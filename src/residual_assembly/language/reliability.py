"""Score a fixed panel of independent worlds against an operation's behavioral contract.

Run with two paths: a JSON panel specification and JSONL variant outcomes. This
module scores observations. The sampling and reference judgments belong to
the experiment and must be fixed before collecting its held-out outcomes.
"""

import argparse
import json
import math
from pathlib import Path


def lower_bound(successes: int, trials: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson lower bound for a binomial probability."""
    if type(trials) is not int or type(successes) is not int or not 0 <= successes <= trials:
        raise ValueError("Expected integer counts with 0 <= successes <= trials")
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    if successes == 0:
        return 0.0
    if successes == trials:
        return math.exp(math.log(alpha) / trials)

    # Start at k and use the binomial recurrence for the upper tail. Scaling
    # by the largest log term avoids overflow and underflow at large n.
    first = math.lgamma(trials + 1) - math.lgamma(successes + 1) - math.lgamma(trials - successes + 1)
    increments = [math.log((trials - k) / (k + 1)) for k in range(successes, trials)]
    lo, hi = 0.0, 1.0
    for _ in range(54):
        prob = (lo + hi) / 2
        log_other = math.log1p(-prob)
        odds = math.log(prob) - log_other
        term = first + successes * math.log(prob) + (trials - successes) * log_other
        terms = [term]
        for increment in increments:
            term += increment + odds
            terms.append(term)
        peak = max(terms)
        log_tail = peak + math.log(math.fsum(math.exp(t - peak) for t in terms))
        if log_tail >= math.log(alpha):
            hi = prob
        else:
            lo = prob
    return lo


def _family_grid(families):
    if not isinstance(families, dict) or not families:
        raise ValueError("Declare at least one input family")
    for name, spec in families.items():
        if not isinstance(name, str) or not name or not isinstance(spec, dict) or set(spec) != {"worlds", "variants"}:
            raise ValueError("Each named family declares worlds and variants")
        worlds, variants = spec["worlds"], spec["variants"]
        if type(worlds) is not int or worlds < 1:
            raise ValueError("Expected a positive fixed world count")
        if (not isinstance(variants, list) or not variants
                or not all(isinstance(v, str) and v for v in variants) or len(set(variants)) != len(variants)):
            raise ValueError("Expected distinct nonempty variant names")


def score_panel(plan, outcomes):
    """Require all prespecified variants in a world to pass; retain incomplete worlds."""
    if not isinstance(plan, dict) or set(plan) != {"contract", "checkpoint", "protocol", "target", "alpha", "families"}:
        raise ValueError("Expected contract, checkpoint, protocol, target, alpha and families")
    for key in ("contract", "checkpoint", "protocol"):
        if not isinstance(plan[key], str) or not plan[key].strip():
            raise ValueError(f"Missing {key} identity")
    for key in ("target", "alpha"):
        if type(plan[key]) not in (int, float) or not 0 < plan[key] < 1:
            raise ValueError(f"Expected 0 < {key} < 1")
    families = plan["families"]
    _family_grid(families)
    observed = {name: {} for name in families}
    for row in outcomes:
        if not isinstance(row, dict) or not {"family", "world", "variant", "passed"} <= row.keys():
            raise ValueError("Each outcome requires family, world, variant and passed")
        family, world, variant = row["family"], row["world"], row["variant"]
        if not isinstance(family, str) or family not in families:
            raise ValueError(f"Undeclared family {family!r}")
        spec = families[family]
        if type(world) is not int or not 0 <= world < spec["worlds"] or variant not in spec["variants"]:
            raise ValueError("World or variant outside its fixed panel")
        if type(row["passed"]) is not bool:
            raise ValueError("Outcome passed must be a boolean")
        if (world, variant) in observed[family]:
            raise ValueError("Duplicate world and variant in one family")
        observed[family][world, variant] = row["passed"]

    reports = {}
    for name, spec in families.items():
        results = observed[name]
        passed = failed = missing = 0
        for world in range(spec["worlds"]):
            variants = [results.get((world, variant)) for variant in spec["variants"]]
            missing += int(None in variants)
            failed += int(False in variants)
            passed += int(all(v is True for v in variants))
        complete = missing == 0
        lower = lower_bound(passed, spec["worlds"], plan["alpha"]) if complete else None
        joint_lower = lower_bound(passed, spec["worlds"], plan["alpha"] / len(families)) if complete else None
        reports[name] = dict(planned_worlds=spec["worlds"], passed_worlds=passed,
                             known_failed_worlds=failed, incomplete_worlds=missing,
                             pointwise_lower=lower, simultaneous_lower=joint_lower)
    qualified = all(r["simultaneous_lower"] is not None and r["simultaneous_lower"] >= plan["target"]
                    for r in reports.values())
    return {k: plan[k] for k in ("contract", "checkpoint", "protocol", "target", "alpha")} | {
        "families": reports, "all_families_meet_target": qualified
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("outcomes", type=Path)
    args = parser.parse_args()
    with args.outcomes.open(encoding="utf-8") as stream:
        result = score_panel(json.loads(args.plan.read_text(encoding="utf-8")),
                             (json.loads(line) for line in stream if line.strip()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
