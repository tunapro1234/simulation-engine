"""Comparing two experiments: the paired difference on the same people, the verdict rule, and the smallest difference we can detect.
paired(child, parent, target) -> per metric child - parent with a 95% interval and standard error, from resampling people
(the same draws for both tables, so noise they share cancels). verdict(hypothesis, paired) -> held / failed / inconclusive.
Command line: .venv/bin/python -m verification.compare experiments/<name> prints the detectable difference for several sample sizes."""
import json, pathlib, sys
import numpy as np
from verification.score import METRICS, RESAMPLES, _matrix, _measure, _weights, str_person

SIZES = [100, 250, 500, 1000, 2223]  # 2223 = all test people of open-ecommerce


def paired(child, parent, target, weights=None, parent_weights=None) -> dict:
    """Only people that both tables predicted (and that have a target) are compared. Each side is scored with its own
    weights (None = every person counts the same), so 'same predictions, weighted' against its unweighted parent is a valid pair."""
    child, parent, target = (str_person(t) for t in (child, parent, target))
    people = set(child["person"]) & set(parent["person"]) & set(target["person"])
    C, P, Y = (_matrix(t[t["person"].isin(people)], c) for t, c in [(child, "probability"), (parent, "probability"), (target, "bought")])
    assert C.index.equals(P.index) and C.columns.equals(P.columns) and C.index.equals(Y.index) and C.columns.equals(Y.columns), "grids differ"
    wc, wp = _weights(weights, Y.index), _weights(parent_weights, Y.index)
    C, P, Y = (x.to_numpy(float) for x in (C, P, Y))
    cut = lambda w, i: None if w is None else w[i]
    r = np.random.default_rng(0)
    draws = np.array([_measure(C[i], Y[i], cut(wc, i)) - _measure(P[i], Y[i], cut(wp, i))
                      for i in (r.integers(0, len(Y), len(Y)) for _ in range(RESAMPLES))])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"n_people": len(Y), **{m: {"value": float(v), "low": float(lo), "high": float(hi), "se": float(se)}
                                   for m, v, lo, hi, se in zip(METRICS, _measure(C, Y, wc) - _measure(P, Y, wp), low, high, draws.std(0, ddof=1))}}


def verdict(hypothesis, paired) -> str:
    """Improvement = parent - child when lower is better (child - parent when higher is better), with its interval [a, b].
    held: the point estimate reaches min_change and a > min(0, min_change), i.e. we are sure it improved (or, for a
    "no worse than" hypothesis with negative min_change, sure it is above that). failed: b < min_change. Otherwise inconclusive."""
    x, sign, goal = paired[hypothesis["metric"]], (1 if hypothesis["direction"] == "higher" else -1), hypothesis["min_change"]
    value, (a, b) = sign * x["value"], sorted([sign * x["low"], sign * x["high"]])
    if value >= goal and a > min(0, goal):
        return "held"
    return "failed" if b < goal else "inconclusive"


def detectable(se, n_measured, n, repeat_sd=0.0, repeats=1) -> float:
    """Smallest true difference found 80% of the time at 5% two-sided: 2.8 × the standard error of the paired difference.
    se was measured on n_measured people and scales with 1/sqrt(people); repeat_sd (run-to-run sd of the metric, from an
    experiment's repeats) adds noise that shrinks with the number of repeats averaged."""
    return 2.8 * float(np.sqrt(se ** 2 * n_measured / n + repeat_sd ** 2 / repeats))


if __name__ == "__main__":
    result = json.loads((pathlib.Path(sys.argv[1]) / "result.json").read_text())
    pair, spread = result["vs_parent"] or result["vs_constant"], result["repeat_spread"]
    print("detectable difference (80% power, 5%), measured on", pair["n_people"], "people")
    for m in METRICS:
        print(f"{m:12}", "  ".join(f"n={n}: {detectable(pair[m]['se'], pair['n_people'], n):.4f}" for n in SIZES),
              f"| run-to-run sd {spread[m]:.4f}")
