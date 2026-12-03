"""The gap between two finished experiments, from their saved predictions only (no new runs): Brier, top-10% hit rate, AUC,
and a split of Brier into a calibration and a discrimination (ranking) part.
Split (CORP, Dimitriadis, Gneiting and Jordan 2021): Brier = MCB - DSC + UNC. Isotonic recalibration is fitted on the scored
cells (pooled over categories); MCB = Brier - Brier after it (miscalibration), DSC = UNC - Brier after it (discrimination),
UNC = base rate x (1 - base rate). This is a diagnostic on test labels, never a prediction; both sides get the same treatment.
Diagnostic only (omega-main, REVIEW.md): nothing in a plan (parent, setup, threshold) may be chosen from these test-people
numbers before a run.
Compared on the people both experiments predicted, unweighted. 95% intervals and SE from resampling people, the same draws
for both sides. Both must use the same data and cutoff.
Command line: .venv/bin/python -m verification.gap experiments/<A> experiments/<B> [--save]   (prints A, B and A - B;
--save also writes DETAILS/<A>/gap.json, which the site shows on A's Results tab: omega-main, 2 Dec, every arm vs its parent)"""
import importlib, json, pathlib, sys
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from run import DETAILS, detail
from verification.score import RESAMPLES, _matrix, str_person

NAMES = ["brier", "MCB (calibration)", "DSC (discrimination)", "brier after isotonic", "top-10% hit rate",
         "AUC pooled", "AUC mean per category", "UNC", "log loss"]
CLIP = 0.001  # log loss: probabilities clipped to [0.001, 0.999] on both sides (T4, omega-main 3 Dec)


def isotonic_brier(p, y):
    """Brier after the best non-decreasing recalibration of p (pool-adjacent-violators on the distinct values of p)."""
    order = np.argsort(p, kind="stable")
    p, y = p[order], y[order]
    _, start, count = np.unique(p, return_index=True, return_counts=True)
    ymean = np.add.reduceat(y, start) / count
    fit = isotonic_regression(ymean, weights=count).x
    return float((count * (fit * (fit - 2 * ymean) + ymean)).sum() / len(y))  # sum of (fit - y)^2 per group, y in {0, 1}


def auc(p, y):
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def measures(P, Y, tie, M=None):
    """P, Y: person x category arrays; tie: random numbers breaking ties in the top-10% cut (as verification/score.py);
    M: optional boolean array of the cells to score (verification/subsets.py); None = every cell."""
    M = np.ones(Y.shape, bool) if M is None else M
    p, y = P[M], Y[M]  # row-major, the same order as ravel() when every cell is in
    brier, unc = float(((p - y) ** 2).mean()), y.mean() * (1 - y.mean())
    after = isotonic_brier(p, y)
    top = np.lexsort((tie[M], -p))[: p.size // 10]
    cols = [(P[M[:, j], j], Y[M[:, j], j]) for j in range(Y.shape[1])]
    per_category = np.mean([auc(pc, yc) for pc, yc in cols if 0 < yc.sum() < len(yc)])
    q = np.clip(p, CLIP, 1 - CLIP)
    log_loss = float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
    return np.array([brier, brier - after, unc - after, after, float(y[top].mean()), auc(p, y), per_category, unc, log_loss])


def gap(a, b, target, only_people=None, cells=None, resamples=RESAMPLES):
    """a, b: prediction tables (person, category, probability); target (person, category, bought).
    only_people: optional set of people to keep; cells: optional table (person, category, keep) of the cells to score
    (verification/subsets.py); resamples: bootstrap draws (search/score.py may use fewer). Returns {measure: {a, b, diff, low, high, se}} with diff = a - b."""
    a, b, target, cells = (str_person(t) for t in (a, b, target, cells))  # join on str(person)
    people = set(a["person"]) & set(b["person"]) & set(target["person"])
    if only_people is not None:
        people &= {str(p) for p in only_people}
    A, B, Y = (_matrix(t[t["person"].isin(people)], c) for t, c in [(a, "probability"), (b, "probability"), (target, "bought")])
    assert A.index.equals(Y.index) and B.index.equals(Y.index) and A.columns.equals(Y.columns) and B.columns.equals(Y.columns), "grids differ"
    M = None
    if cells is not None:
        K = _matrix(cells[cells["person"].isin(people)], "keep").reindex(index=Y.index, columns=Y.columns)
        M = K.fillna(False).to_numpy(bool)
    A, B, Y = (x.to_numpy(float) for x in (A, B, Y))
    tie = np.random.default_rng(1).random(Y.shape)
    point_a, point_b = measures(A, Y, tie, M), measures(B, Y, tie, M)
    r = np.random.default_rng(0)
    draws = np.array([measures(A[i], Y[i], tie[i], None if M is None else M[i])
                      - measures(B[i], Y[i], tie[i], None if M is None else M[i])
                      for i in (r.integers(0, len(Y), len(Y)) for _ in range(resamples))])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"n_people": len(Y), "n_cells": int(Y.size if M is None else M.sum()), **{
        n: {"a": float(x), "b": float(z), "diff": float(x - z), "low": float(lo), "high": float(hi), "se": float(se)}
        for n, x, z, lo, hi, se in zip(NAMES, point_a, point_b, low, high, draws.std(0, ddof=1))}}


if __name__ == "__main__":
    folders = [pathlib.Path(f) for f in sys.argv[1:3]]
    setups = [json.loads((f / "plan.json").read_text())["setup"] for f in folders]
    assert all((s["data"], s.get("cutoff")) == (setups[0]["data"], setups[0].get("cutoff")) for s in setups), "different data or cutoff"
    if any(s.get("weights") for s in setups):
        print("note: scored unweighted here, though a plan has weights")
    target = importlib.import_module(f"data.{setups[0]['data']}.load").load(setups[0].get("cutoff"))["target"]
    a, b = (pd.read_parquet(detail(f.name, "predictions.parquet")) for f in folders)
    result = gap(a, b, target)
    print(f"A = {folders[0].name}\nB = {folders[1].name}\n{result['n_people']} people, {result['n_cells']} cells, unweighted")
    print(f"{'measure':24} {'A':>8} {'B':>8} {'A - B':>9}  95% interval         se")
    for n in NAMES:
        x = result[n]
        print(f"{n:24} {x['a']:8.4f} {x['b']:8.4f} {x['diff']:+9.4f}  [{x['low']:+.4f}, {x['high']:+.4f}]  {x['se']:.4f}")
    if "--save" in sys.argv:
        (DETAILS / folders[0].name / "gap.json").write_text(json.dumps({"against": folders[1].name, **result}, indent=1))
        print("saved", DETAILS / folders[0].name / "gap.json")
