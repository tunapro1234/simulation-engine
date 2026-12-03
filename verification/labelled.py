"""M2 (omega-talp, 3 Dec): data efficiency. For each number of labelled open people n (25, 50, 100 x draws 0-4, 250, 500,
all), the paired gap of the calibrated LLM minus LightGBM fitted on the same labelled people, on all test people (gap.py).
Three predictors per {n, draw}: llm_calibrated, lightgbm and simple_logit (omega-data's small-data bar, 6652573); the nodes
whose setup "labelled" is the same {n, draw}; "all" = 1536, 1110 and 0635 (simple_logit without "labelled").
Comparisons: LLM - LightGBM, LLM - simple, LightGBM - simple. Each gap is saved once as DETAILS/<a>/gap-vs-<b 4 digits>.json.
Diagnostic only: it picks nothing.
Command line: .venv/bin/python -m verification.labelled [--wait]   (prints the table; --wait: score pairs as they land, until all are in)"""
import importlib, json, pathlib, sys, time
import numpy as np
import pandas as pd
from run import DETAILS, EXPERIMENTS, detail
from verification.gap import gap

ALL = {"llm_calibrated": "2026-12-02-1536-llm-history-counts-calibrated", "lightgbm": "2026-12-02-1110-lightgbm-fixed",
       "simple_logit": "2026-12-03-0635-simple-logit-all"}
PREDICTORS = list(ALL)
COMPARISONS = [("LLM - LightGBM", "llm_calibrated", "lightgbm"), ("LLM - simple", "llm_calibrated", "simple_logit"),
               ("LightGBM - simple", "lightgbm", "simple_logit")]
KEYS = ["brier", "DSC (discrimination)", "AUC mean per category"]


def pairs():
    """{(n, draw): {predictor: folder}} for the labelled nodes, plus ("all", 0): 1536, 1110, 0635."""
    found = {}
    for f in sorted(EXPERIMENTS.glob("2026-12-03-06*")):  # M2's nodes only (0601-0654); M3 (14xx: Opus, n=1000, REES46) is verification/m3.py
        if not (f / "plan.json").exists():
            continue
        s = json.loads((f / "plan.json").read_text())["setup"]
        if s.get("labelled") and s["predictor"] in PREDICTORS:
            key = (s["labelled"]["n"], s["labelled"]["draw"])
            found.setdefault(key, {})[s["predictor"]] = f.name
    found[("all", 0)] = dict(ALL)
    return found


def scored(llm, lgb, target):
    """Paired gap a - b (names kept from M2's first version: llm = a, lgb = b)."""
    path = DETAILS / llm / f"gap-vs-{lgb[11:15]}.json"
    if path.exists():
        return json.loads(path.read_text())
    if not all((EXPERIMENTS / f / "result.json").exists() for f in (llm, lgb)):
        return None
    other = DETAILS / lgb / "gap.json"  # b's own gap vs its parent a (simple vs its LightGBM): the same pairs, negated
    if other.exists() and json.loads(other.read_text()).get("against") == llm:
        return flipped(json.loads(other.read_text()))
    g = gap(*(pd.read_parquet(detail(f, "predictions.parquet")) for f in (llm, lgb)), target)
    path.write_text(json.dumps({"against": lgb, **g}, indent=1))
    print("scored", llm[11:15], "vs", lgb[11:15], flush=True)
    return g


def flipped(g):
    """a - b from b - a: the people bootstrap is paired and seeded, so the interval of the negated diff is the negated interval."""
    out = {}
    for k, v in g.items():
        if isinstance(v, dict) and "diff" in v:
            out[k] = {**v, "a": v.get("b"), "b": v.get("a"), "diff": -v["diff"], "low": -v["high"], "high": -v["low"]}
        else:
            out[k] = v
    return out


def all_scored(P, target):
    """{comparison: {(n, draw): gap or None}} for every key that has both nodes planned."""
    return {name: {k: scored(v[a], v[b], target) for k, v in P.items() if a in v and b in v} for name, a, b in COMPARISONS}


def beats(rows):
    """'below n = X labelled people a beats b' (Brier): a beats b at n when the mean diff over draws is below 0 and more
    draws have their interval below 0 than not. X = the first n, from the smallest, where it stops; 'at every n' or
    'never'; 'at n = ...' (listed) when the wins are not the smallest n's (e.g. LightGBM over simple only at all people)."""
    wins = [n for n, k, cell, one in rows if cell["brier"][0] < 0 and cell["brier"][2] > k / 2]
    ns = [n for n, *_ in rows]
    if wins == ns:
        return "at every n"
    if not wins:
        return "never"
    if wins == ns[:len(wins)]:
        return f"below n = {ns[len(wins)]}"
    return "at n = " + ", ".join(map(str, wins))


def table(results):
    """One row per n: mean over draws of the paired diff, the spread (sd over draws), and each draw's interval."""
    rows = []
    for n in sorted({k[0] for k in results}, key=lambda n: (n == "all", n if n != "all" else 0)):
        gs = [results[k] for k in sorted((k for k in results if k[0] == n), key=lambda k: k[1]) if results[k]]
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
    print(f"{'n':>5} {'draws':>5}  {'Brier':34} {'DSC':26} {'AUC per category':26}")
    for n, k, cell, one in rows:
        def f(key):
            m, sd, below, above = cell[key]
            if one:
                return f'{m:+.4f} [{one[key]["low"]:+.4f}, {one[key]["high"]:+.4f}]'
            return f"{m:+.4f} sd {sd:.4f} ({below} below 0, {above} above)"
        print(f"{n!s:>5} {k:>5}  {f('brier'):34} {f('DSC (discrimination)'):26} {f('AUC mean per category'):26}")


def report(results):
    for name, a, b in COMPARISONS:
        rows = table({k: g for k, g in results[name].items() if g})
        print(f"\n{name}  (Brier, DSC, AUC per category: {name} on all test people; mean over draws)")
        show(rows)
        if rows:
            print(f"{name.split(' - ')[0]} beats {name.split(' - ')[1]}: {beats(rows)}")
    # the M2 line (omega-talp, 3 Dec): the LLM against the better small-data bar at each n, chosen by the mean Brier over
    # draws of LightGBM - simple (> 0: simple is the better bar). Later folders win in pairs() (0653/0654 replace 0644/0649).
    bar = {n: cell["brier"][0] > 0 for n, k, cell, one in table({k: g for k, g in results["LightGBM - simple"].items() if g})}
    vs = {True: table({k: g for k, g in results["LLM - simple"].items() if g}),
          False: table({k: g for k, g in results["LLM - LightGBM"].items() if g})}
    rows = [r for r in vs[False] if r[0] in bar and not bar[r[0]]] + [r for r in vs[True] if r[0] in bar and bar[r[0]]]
    rows.sort(key=lambda r: (r[0] == "all", r[0] if r[0] != "all" else 0))
    print("\nLLM - the better bar at each n (" + ", ".join(f"{n}: {'simple' if s else 'LightGBM'}" for n, s in bar.items()) + ")")
    show(rows)
    if rows:
        print(f"the calibrated LLM beats the better of LightGBM and simple_logit: {beats(rows)}")


if __name__ == "__main__":
    target = importlib.import_module("data.open-ecommerce.load").load("2022-07-01")["target"]
    while True:
        P = pairs()
        results = all_scored(P, target)
        done = all(len(r) >= 18 and all(r.values()) for r in results.values())
        if "--wait" not in sys.argv or done:
            break
        time.sleep(120)
    report(results)
