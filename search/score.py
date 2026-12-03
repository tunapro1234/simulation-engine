"""Score of one search trial (CONTRACT "Search loop", 3 Dec; owner of this file: omega-verification).
A trial's raw LLM answers for a set of OPEN people (SEARCH or VALID set) at the fake cutoff, against the counts persona's raw
answers for the same people and cells. Both get 1536's calibration (percategory-own-rate), CROSS-FITTED: people are split
into `folds` folds (the same folds for both sides); the calibration is fitted on the other folds and applied to each fold.
Labels: bought in [fake cutoff, real cutoff), from the history (everything before the real cutoff); own past rates from
the history before the fake cutoff only. Test people and the scored window are never read.
Then paired, variant minus counts, with verification/gap.py: per-category AUC, DSC (the ranking part of Brier), Brier,
top-10% hit rate, each with a 95% people-bootstrap interval.
Second block "once" (omega-main, from M1): the same paired measures on the cells bought on exactly one distinct day in that
category before the fake cutoff (verification/subsets.py's (c), here at the fake cutoff). The calibration is the same
cross-fit on all cells; only the scored cells differ.
Blocks "first" and "stop" (T2, omega-main): verification/targets.py's first-purchase and stop targets, at the fake cutoff.

    from search.score import score, sets
    S = sets(data["people"])            # {"search": ~1,149 open people, "valid": the other ~1,149}, fixed seed, disjoint
    s = score(variant, counts, data)   # data = load(real cutoff) minus target (reads history, categories, cutoff, period_days)
    s["diff"]["AUC mean per category"]  -> {"a", "b", "diff", "low", "high", "se"}   (a = variant, b = counts)
    s["once"]["main"]["AUC mean per category"]  -> the same on the bought-once cells
"""
import numpy as np
import pandas as pd
from model.predictor import calibration as cal
from model.predictor.lightgbm.predict import bought_in
from verification.gap import gap
from verification.targets import status

FOLDS = 5
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)  # as model/predictor/llm_calibrated
RESAMPLES = 1000
MAIN = ["AUC mean per category", "DSC (discrimination)", "brier", "top-10% hit rate", "log loss"]


SPLIT_SEED = 0  # SEARCH / VALID: two fixed, disjoint halves of the open people (omega-talp, 3 Dec)


def sets(people, seed=SPLIT_SEED):
    """{"search": [...], "valid": [...]}: the open people of `people` (load()["people"], split column) in two halves by a
    fixed random permutation of the sorted IDs. Test people are never in either. The runner takes its sets from here."""
    open_ids = np.array(sorted(people.loc[people["split"] == "open", "person"]))
    order = np.random.default_rng(seed).permutation(len(open_ids))
    half = (len(open_ids) + 1) // 2
    return {"search": sorted(open_ids[order[:half]]), "valid": sorted(open_ids[order[half:]])}


def calibrate(z, y, cat, person, rate, train):
    """1536's percategory-own-rate: fit on the rows `train`, return calibrated probabilities for the other rows."""
    strength = cal.choose_strength(z[train], y[train], cat[train], person[train])
    pooled, fits = cal.fit_by_group(z[train], y[train], cat[train], strength)
    base = cal.apply_by_group(z, cat, pooled, fits)
    alpha = float(ALPHAS[np.argmin([(((1 - w) * base[train] + w * rate[train] - y[train]) ** 2).mean() for w in ALPHAS])])
    return np.clip((1 - alpha) * base[~train] + alpha * rate[~train], 0, 1), {"strength": strength, "alpha": alpha}


def cross_fit(raw, y, rate, folds, seed=0):
    """raw, y, rate: Series on the same (person, category) index. Returns the cross-fitted calibrated Series and fold info."""
    person = y.index.get_level_values("person").to_numpy()
    cat = y.index.get_level_values("category").to_numpy()
    people = np.unique(person)
    fold_of = dict(zip(people, np.random.default_rng(seed).permutation(len(people)) % folds))
    fold = np.array([fold_of[p] for p in person])
    z, yv, rv = cal.logit(raw.to_numpy()), y.to_numpy(float), rate.to_numpy()
    out, info = np.empty(len(y)), []
    for k in range(folds):
        out[fold == k], i = calibrate(z, yv, cat, person, rv, fold != k)
        info.append(i)
    return pd.Series(out, index=y.index), info


def score(variant, counts, data, folds=FOLDS, resamples=RESAMPLES, seed=0):
    """variant, counts: raw answers (person, category, probability) for the same open people, asked at the fake cutoff
    (data["cutoff"] - data["period_days"]). Returns {"n_people", "n_cells", "base_rate", "fake_cutoff", "folds",
    "calibration": {"variant", "counts"}, "diff": gap.py's dict (variant minus counts), "main": the four main diffs,
    "once": {"n_cells", "base_rate", "diff", "main"} on the cells bought on exactly one day before the fake cutoff,
    "first": the same on cells never bought before the fake cutoff (T1, first purchase),
    "stop": the same on cells bought in the period before the fake cutoff, label "not bought again" (T2)}."""
    assert "target" not in data and "target_orders" not in data, "search trials never get the scored window"
    cutoff, days = pd.Timestamp(data["cutoff"]), int(data["period_days"])
    fake, categories = cutoff - pd.Timedelta(days=days), list(data["categories"])
    history = data["history"][data["history"]["date"] < cutoff]
    v = variant.set_index(["person", "category"])["probability"].sort_index()
    c = counts.set_index(["person", "category"])["probability"].sort_index()
    assert v.index.equals(c.index), "variant and counts must cover the same people and categories"
    for side in (v, c):  # rank / days-until answers must be converted by the runner (fixed per FORMAT, monotone) first
        assert np.isfinite(side.to_numpy()).all() and side.between(0, 1).all(), "probabilities must be finite and in [0, 1]"
    people = sorted(v.index.get_level_values("person").unique())
    y = bought_in(history, people, categories, fake, cutoff).reindex(v.index)
    assert not y.isna().any(), "answers for a category outside data['categories']"
    rate = cal.own_rate(history, people, categories, fake, days).reindex(v.index)  # history before the fake cutoff only
    cv, iv = cross_fit(v, y, rate, folds, seed)
    cc, ic = cross_fit(c, y, rate, folds, seed)
    table = lambda s: s.rename("probability").reset_index()
    target = y.rename("bought").reset_index()
    g = gap(table(cv), table(cc), target, resamples=resamples)
    before = history[(history["date"] < fake) & history["person"].isin(people)]
    days_bought = before.groupby(["person", "category"])["date"].nunique().reindex(v.index, fill_value=0)
    st = status(history, people, categories, fake, days).reindex(v.index)  # last / old / never, before the fake cutoff
    flip = lambda x, col: x.assign(**{col: 1 - x[col]})

    def block(keep, stop=False):
        a, b, tg = table(cv), table(cc), target
        if stop:  # stop: the label is "not bought again", the prediction 1 - P(bought)
            a, b, tg = flip(a, "probability"), flip(b, "probability"), flip(tg, "bought")
        o = gap(a, b, tg, cells=keep.rename("keep").reset_index(), resamples=resamples)
        return {"n_cells": o["n_cells"], "base_rate": float(tg.set_index(["person", "category"])["bought"][keep.to_numpy()].mean()),
                "diff": {k: v for k, v in o.items() if isinstance(v, dict)}, "main": {k: o[k] for k in MAIN}}
    return {"n_people": g["n_people"], "n_cells": g["n_cells"], "base_rate": float(y.mean()), "fake_cutoff": f"{fake:%Y-%m-%d}",
            "folds": folds, "resamples": resamples, "calibration": {"variant": iv, "counts": ic},
            "diff": {k: v for k, v in g.items() if isinstance(v, dict)}, "main": {k: g[k] for k in MAIN},
            "once": block(days_bought == 1), "first": block(st == "never"), "stop": block(st == "last", stop=True)}
