"""New targets, as diagnostics beside Brier (T2, approved by omega-main 3 Dec; proposal verification/targets-proposal.md).
Built at scoring time from the real labels and the history before the cutoff; prediction code never sees them.
Cell = (person, asked category). Last period = the period_days before the cutoff.
- all:   every cell, label bought in the window (today's target), with log loss beside Brier (T4).
- first: cells never bought in that category before the cutoff (T1). Label: bought.
- stop:  cells bought in the last period (T2). Label: NOT bought again; the prediction is 1 - P(bought).
- start: cells not bought in the last period (T2). Label: bought. (Includes the first-purchase cells.)
Days until next purchase (T3) comes later: it needs new predictions.
Baselines, fitted on OPEN people at the fake cutoff (cutoff - period_days, history only), as the constant predictor does:
- persistence: per category, the rate of buying given bought / not bought in the period before the fake cutoff;
- first rate:  per category, the rate of buying among cells never bought before the fake cutoff.
  The baseline table gives first rate to never-bought cells and persistence to the rest.
Measures per target: everything gap.py measures (Brier, log loss, DSC, AUC per category, top-10%...), intervals from
resampling people. Diagnostic only: it picks nothing.
Command line:
  .venv/bin/python -m verification.targets reference   (baseline, 1110, 1536 paired, with intervals; saves targets-reference.json)
  .venv/bin/python -m verification.targets all         (every saved node on open-ecommerce 2022-07-01: point values per target,
                                                         saves DETAILS/<node>/targets.json)"""
import importlib, json, sys
import numpy as np
import pandas as pd
from run import DETAILS, EXPERIMENTS, detail
from model.predictor.lightgbm.predict import bought_in
from verification.gap import NAMES, gap, measures
from verification.score import _matrix, str_person

DATA, CUTOFF = "open-ecommerce", "2022-07-01"
TARGETS = ["all", "first", "stop", "start"]
REFERENCE = ["2026-12-02-1110-lightgbm-fixed", "2026-12-02-1536-llm-history-counts-calibrated"]
OUT = DETAILS.parent / "targets-reference.json"  # /mnt/depo1/omega/sim/targets-reference.json


def status(history, people, categories, cutoff, days):
    """Per cell before `cutoff`: 'last' (bought in the last period), 'old' (bought before, not in it), 'never'."""
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    h = history[(history["date"] < cutoff) & history["person"].isin(people) & history["category"].isin(categories)]
    ever = pd.Series(grid.isin(pd.MultiIndex.from_frame(h[["person", "category"]].drop_duplicates())), index=grid)
    recent = h[h["date"] >= cutoff - pd.Timedelta(days=days)]
    last = pd.Series(grid.isin(pd.MultiIndex.from_frame(recent[["person", "category"]].drop_duplicates())), index=grid)
    return pd.Series(np.where(last, "last", np.where(ever, "old", "never")), index=grid, name="status")


def baseline(data):
    """The baseline prediction for every person x category, fitted on open people at the fake cutoff (history only)."""
    people, history, categories, days = data["people"], data["history"], list(data["categories"]), data["period_days"]
    fake = data["cutoff"] - pd.Timedelta(days=days)
    open_people = list(people.loc[people["split"] == "open", "person"])
    s = status(history, open_people, categories, fake, days)
    y = bought_in(history, open_people, categories, fake, data["cutoff"])
    fit = pd.DataFrame({"status": s, "y": y}).reset_index()
    fit["last"] = fit["status"] == "last"
    persistence = fit.groupby(["category", "last"])["y"].mean()
    first = fit[fit["status"] == "never"].groupby("category")["y"].mean()
    everyone = list(people["person"])
    now = status(history, everyone, categories, data["cutoff"], days).reset_index()
    p = [first[c] if st == "never" else persistence[(c, st == "last")] for c, st in zip(now["category"], now["status"])]
    return now.assign(probability=p)[["person", "category", "probability"]], {
        "persistence": {f"{c} {'last' if l else 'not last'}": float(v) for (c, l), v in persistence.items()},
        "first": {c: float(v) for c, v in first.items()}}


def cells(data, target):
    """{target name: (cells table person, category, keep), flip} with flip = score 1 - p against 1 - bought (stop)."""
    s = status(data["history"], list(data["people"]["person"]), list(data["categories"]), data["cutoff"], data["period_days"])
    t = s.reset_index()
    keep = lambda m: t.assign(keep=m)[["person", "category", "keep"]]
    return {"all": (None, False), "first": (keep(t["status"] == "never"), False),
            "stop": (keep(t["status"] == "last"), True), "start": (keep(t["status"] != "last"), False)}


def flipped(table, column):
    return table.assign(**{column: 1 - table[column]})


def paired(a, b, target, spec, resamples=1000):
    mask, flip = spec
    if flip:
        a, b, target = flipped(a, "probability"), flipped(b, "probability"), flipped(target, "bought")
    return gap(a, b, target, cells=mask, resamples=resamples)


def points(pred, target, spec):
    """Point values (no interval) of every gap.py measure for one prediction table on one target."""
    mask, flip = spec
    pred, target, mask = (str_person(t) for t in (pred, target, mask))  # join on str(person), as gap.py
    people = set(pred["person"]) & set(target["person"])
    P = _matrix(pred[pred["person"].isin(people)], "probability")
    Y = _matrix(target[target["person"].isin(people)], "bought")
    assert P.index.equals(Y.index) and P.columns.equals(Y.columns), "grids differ"
    M = None if mask is None else _matrix(mask[mask["person"].isin(people)], "keep").reindex(index=Y.index, columns=Y.columns).fillna(False).to_numpy(bool)
    P, Y = P.to_numpy(float), Y.to_numpy(float)
    if flip:
        P, Y = 1 - P, 1 - Y
    tie = np.random.default_rng(1).random(Y.shape)
    return {"n_people": len(Y), "n_cells": int(Y.size if M is None else M.sum()),
            **{n: float(v) for n, v in zip(NAMES, measures(P, Y, tie, M))}}


def load():
    data = importlib.import_module(f"data.{DATA}.load").load(CUTOFF)
    target = data.pop("target")
    data.pop("target_orders", None)
    return data, target


if __name__ == "__main__":
    data, target = load()
    specs = cells(data, target)
    base, fitted = baseline(data)
    if sys.argv[1] == "reference":
        lgb, llm = (pd.read_parquet(detail(f, "predictions.parquet")) for f in REFERENCE)
        out = {"baseline_fit": fitted, "pairs": {}}
        for t in TARGETS:
            for name, (a, b) in {"1110 - baseline": (lgb, base), "1536 - baseline": (llm, base), "1536 - 1110": (llm, lgb)}.items():
                g = out["pairs"].setdefault(t, {})[name] = paired(a, b, target, specs[t])
                s = lambda k: f'{g[k]["diff"]:+.4f} [{g[k]["low"]:+.4f}, {g[k]["high"]:+.4f}]'
                print(f'{t:6} {name:16} {g["n_cells"]:6} cells  Brier {g["brier"]["a"]:.4f} vs {g["brier"]["b"]:.4f} {s("brier")}  '
                      f'log loss {g["log loss"]["a"]:.4f} vs {g["log loss"]["b"]:.4f} {s("log loss")}  '
                      f'DSC {s("DSC (discrimination)")}  AUC per category {s("AUC mean per category")}', flush=True)
        OUT.write_text(json.dumps(out, indent=1))
        print("saved", OUT)
    elif sys.argv[1] == "all":
        rows = []
        for f in sorted(EXPERIMENTS.iterdir()):
            plan, pred_path = f / "plan.json", detail(f.name, "predictions.parquet")
            if not (f / "result.json").exists() or not plan.exists() or not pred_path.exists():
                continue
            s = json.loads(plan.read_text())["setup"]
            if (s.get("data"), s.get("cutoff")) != (DATA, CUTOFF):
                continue
            pred = pd.read_parquet(pred_path)
            if not {"person", "category", "probability"} <= set(pred.columns):
                continue
            res = {t: points(pred, target, specs[t]) for t in TARGETS}
            (DETAILS / f.name / "targets.json").write_text(json.dumps(res, indent=1))
            rows.append([f.name[:15]] + [res[t][k] for t in TARGETS for k in ("brier", "log loss", "AUC mean per category")])
            print(f.name[11:15], "  ".join(f'{t} {res[t]["brier"]:.4f}/{res[t]["log loss"]:.4f}/{res[t]["AUC mean per category"]:.4f}' for t in TARGETS), flush=True)
        res = {t: points(base, target, specs[t]) for t in TARGETS}
        print("base", "  ".join(f'{t} {res[t]["brier"]:.4f}/{res[t]["log loss"]:.4f}/{res[t]["AUC mean per category"]:.4f}' for t in TARGETS))
        print(len(rows), "nodes rescored (Brier / log loss / AUC per category per target)")
