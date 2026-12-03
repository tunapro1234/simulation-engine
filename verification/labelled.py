"""M2 (omega-talp, 3 Dec): data efficiency. For each number of labelled open people n (25, 50, 100 x draws 0-4, 250, 500,
all), the paired gap of the calibrated LLM minus LightGBM fitted on the same labelled people, on all test people (gap.py).
Pairs: an llm_calibrated node and a lightgbm node whose setup "labelled" is the same {n, draw}; "all" = 1536 vs 1110.
Each pair's gap is saved once as DETAILS/<llm node>/gap-vs-<lightgbm 4 digits>.json and reused.
Diagnostic only: it picks nothing.
Command line: .venv/bin/python -m verification.labelled [--wait]   (prints the table; --wait: score pairs as they land, until all are in)"""
import importlib, json, pathlib, sys, time
import numpy as np
import pandas as pd
from run import DETAILS, EXPERIMENTS, detail
from verification.gap import gap

ALL = ("2026-12-02-1536-llm-history-counts-calibrated", "2026-12-02-1110-lightgbm-fixed")
KEYS = ["brier", "DSC (discrimination)", "AUC mean per category"]


def pairs():
    """{(n, draw): (llm folder, lightgbm folder)} for the labelled nodes, plus ("all", 0): (1536, 1110)."""
    found = {}
    for f in sorted(EXPERIMENTS.glob("2026-12-03-*")):
        s = json.loads((f / "plan.json").read_text())["setup"]
        if s.get("labelled") and s["predictor"] in ("lightgbm", "llm_calibrated"):
            key = (s["labelled"]["n"], s["labelled"]["draw"])
            found.setdefault(key, {})[s["predictor"]] = f.name
    out = {k: (v["llm_calibrated"], v["lightgbm"]) for k, v in found.items() if len(v) == 2}
    out[("all", 0)] = ALL
    return out


def scored(llm, lgb, target):
    path = DETAILS / llm / f"gap-vs-{lgb[11:15]}.json"
    if path.exists():
        return json.loads(path.read_text())
    if not all((EXPERIMENTS / f / "result.json").exists() for f in (llm, lgb)):
        return None
    g = gap(*(pd.read_parquet(detail(f, "predictions.parquet")) for f in (llm, lgb)), target)
    path.write_text(json.dumps({"against": lgb, **g}, indent=1))
    print("scored", llm[11:15], "vs", lgb[11:15], flush=True)
    return g


def table(results):
    """One row per n: mean over draws of the paired diff, the spread (sd over draws), and each draw's interval."""
    rows = []
    for n in sorted({k[0] for k in results}, key=lambda n: (n == "all", n if n != "all" else 0)):
        gs = [results[k] for k in sorted(results) if k[0] == n and results[k]]
        if not gs:
            continue
        cell = {}
        for k in KEYS:
            d = np.array([g[k]["diff"] for g in gs])
            cell[k] = (d.mean(), d.std(ddof=1) if len(d) > 1 else None, sum(g[k]["high"] < 0 for g in gs), sum(g[k]["low"] > 0 for g in gs))
        one = gs[0] if len(gs) == 1 else None
        rows.append((n, len(gs), cell, one))
    return rows


def show(rows):
    print(f"{'n':>5} {'draws':>5}  {'Brier LLM - LightGBM':34} {'DSC':26} {'AUC per category':26}")
    for n, k, cell, one in rows:
        def f(key):
            m, sd, below, above = cell[key]
            if one:
                return f'{m:+.4f} [{one[key]["low"]:+.4f}, {one[key]["high"]:+.4f}]'
            return f"{m:+.4f} sd {sd:.4f} ({below} below 0, {above} above)"
        print(f"{n!s:>5} {k:>5}  {f('brier'):34} {f('DSC (discrimination)'):26} {f('AUC mean per category'):26}")


if __name__ == "__main__":
    target = importlib.import_module("data.open-ecommerce.load").load("2022-07-01")["target"]
    while True:
        P = pairs()
        results = {k: scored(*v, target) for k, v in P.items()}
        if "--wait" not in sys.argv or (len(P) >= 18 and all(results.values())):
            break
        time.sleep(120)
    show(table(results))
