"""Paired, family-stratified bootstrap for the frozen comparison."""

import random
from math import fsum
from statistics import quantiles

from analyze import paired


def measures(pairs):
    """Ratios use aggregate counts and elapsed times, not averages of ratios."""
    left, right = zip(*pairs)

    def total(items, key):
        return fsum(v[key] for v in items)

    base = total(left, "correct")
    wins = total(right, "correct")
    baseline_tokens = total(left, "tokens")
    result = {
        "accuracy_delta_pp": 100 * (wins - base) / len(pairs),
        "token_ratio": total(right, "tokens") / baseline_tokens
        if baseline_tokens
        else None,
        "correct_per_minute_ratio": wins
        * total(left, "seconds")
        / (base * total(right, "seconds"))
        if base
        else None,
    }
    if "joint" in left[0] and "joint" in right[0]:
        result["joint_delta_pp"] = (
            100 * (total(right, "joint") - total(left, "joint")) / len(pairs)
        )
    return result


def compare(groups, families, baseline, challenger="rows", draws=10000):
    if draws < 2 or baseline == challenger:
        raise ValueError("Require two distinct arms and at least two draws")
    left, right = groups[baseline], groups[challenger]
    report = paired(left, right, challenger, baseline)
    if families.keys() != left.keys():
        raise ValueError("Missing or extra family IDs")
    strata = {}
    for key in sorted(left):
        strata.setdefault(families[key], []).append((left[key], right[key]))
    observed = measures([pair for pool in strata.values() for pair in pool])
    samples = {key: [] for key in observed}
    rng = random.Random(2026)
    for _ in range(draws):
        pairs = [p for pool in strata.values() for p in rng.choices(pool, k=len(pool))]
        for key, value in measures(pairs).items():
            samples[key].append(value)
    for key, values in samples.items():
        bounds = None
        # A draw with zero baseline accuracy makes the ratio undefined.
        if None not in values:
            cuts = quantiles(values, n=1000, method="inclusive")
            bounds = [round(cuts[i], 5) for i in (24, 974)]
        report[key] = {
            "estimate": round(observed[key], 5) if observed[key] is not None else None,
            "ci95": bounds,
        }
    return report
