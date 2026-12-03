"""Does data/company/load.py reproduce today's loaders exactly? (COMPANY-SCHEMA step 1, omega-main, 3 Dec.)
For open-ecommerce at 2022-07-01 and rees46 at 2019-11-01 and 2019-11-15: the same keys and values (people with their
split, categories, history, behaviour, target, target_orders, events, cutoff, period_days, store, publish_rows), then LightGBM
and persistence fitted in-process on both loaders' data: identical predictions and identical test Brier, to the last digit.
Prints only counts and scores (no rows, no IDs). Run: OMP_NUM_THREADS=1 .venv/bin/python -m data.company.check [name]"""
import importlib, sys

import pandas as pd

from data.company.load import load
from model.predictor.lightgbm.predict import predict as lightgbm
from model.predictor.persistence.predict import predict as persistence

CASES = [("open-ecommerce", "2022-07-01"), ("rees46", "2019-11-01"), ("rees46", "2019-11-15")]
FRAMES = ["people", "history", "behaviour", "target", "target_orders", "events"]


def brier(pred, data) -> float:
    test = data["people"].loc[data["people"]["split"] == "test", "person"]
    m = data["target"][data["target"]["person"].isin(test)].merge(pred, on=["person", "category"], how="left")
    return float(((m["probability"] - m["bought"]) ** 2).mean())


def same(name, cutoff) -> list:
    old = importlib.import_module(f"data.{name}.load").load(cutoff)
    new = load(name, cutoff)
    problems = [f"key {k} missing in the new loader" for k in old if k not in new]
    extra = [k for k in new if k not in old]
    if extra and not (extra == ["publish_rows"] and new["publish_rows"] is True):  # absent = true in run.py
        problems.append(f"extra keys {extra}")
    for k in old:
        if k not in new:
            continue
        if k in FRAMES:
            try:
                pd.testing.assert_frame_equal(old[k], new[k], check_exact=True)
            except AssertionError as e:
                problems.append(f"{k}: {str(e).splitlines()[0][:200]}")
        elif old[k] != new[k]:
            problems.append(f"{k} differs")
    split = old["people"]["split"].value_counts().to_dict()
    print(f"{name} {cutoff}: {len(old['people'])} people {split}, {len(old['categories'])} categories, "
          f"{len(old['history'])} history rows, {len(old.get('behaviour', []))} behaviour rows, "
          f"base rate {old['target']['bought'].mean():.4f}: {'same' if not problems else 'DIFFERENT'}")
    for model, fit in [("lightgbm", lightgbm), ("persistence", persistence)]:
        a = fit({k: v for k, v in old.items() if k not in ("target", "target_orders")})
        b = fit({k: v for k, v in new.items() if k not in ("target", "target_orders")})
        try:
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        except AssertionError as e:
            problems.append(f"{model} predictions: {str(e).splitlines()[0][:200]}")
        ba, bb = brier(a, old), brier(b, new)
        print(f"  {model:12s} test Brier {ba!r} (today) {bb!r} (company): {'same' if ba == bb else 'DIFFERENT'}")
        if ba != bb:
            problems.append(f"{model} Brier {ba!r} vs {bb!r}")
    return [f"{name} {cutoff}: {p}" for p in problems]


if __name__ == "__main__":
    picked = [c for c in CASES if len(sys.argv) < 2 or c[0] == sys.argv[1]]
    problems = [p for name, cutoff in picked for p in same(name, cutoff)]
    print("\n".join(problems) if problems else f"all {len(picked)} cases reproduce exactly")
    sys.exit(1 if problems else 0)
