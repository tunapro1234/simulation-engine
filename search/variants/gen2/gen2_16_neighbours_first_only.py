"""Neighbours as v10 but the similar-shopper share is shown only on never-bought categories, keeping repeat lines clean; parent v10."""
import numpy as np
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
K = 30


def vectors(h, categories, end):
    w = h[(h["date"] < end) & (h["date"] >= end - pd.Timedelta(days=365)) & h["category"].isin(categories)]
    return w.groupby(["person", "category"]).size().unstack(fill_value=0).reindex(columns=categories, fill_value=0)


def prepare(history_all, categories, cutoff):
    past = cutoff - pd.Timedelta(days=DAYS)
    X = vectors(history_all, categories, past)
    after = history_all[(history_all["date"] >= past) & (history_all["date"] < cutoff)]
    Y = after.groupby(["person", "category"]).size().unstack(fill_value=0).reindex(index=X.index, columns=categories, fill_value=0) > 0
    Xn = np.log1p(X.to_numpy(float))
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-9
    return {"X": Xn, "Y": Y.to_numpy(float)}


def write(history, categories, cutoff, context=None):
    v = np.log1p(vectors(history, categories, cutoff).reindex(columns=categories, fill_value=0).to_numpy(float).sum(axis=0))
    groups = by_category(history, categories)
    rows = [counts_line(c, h, cutoff) for c, h in groups.items()]
    if context is not None and v.sum() > 0:
        sim = context["X"] @ (v / np.linalg.norm(v))
        share = context["Y"][np.argsort(-sim)[:K]].mean(axis=0)
        rows = [r + (f"; similar shoppers bought it within {DAYS} days: {s:.0%}" if len(h) == 0 else "")
                for r, s, h in zip(rows, share, groups.values())]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
