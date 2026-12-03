"""Neighbours: counts plus, per category, how often the 30 open people with the most similar past buying (cosine on
last-year counts per category, measured 84 days before the cutoff) bought it in the 84 days after that point. Every
number comes from history before the cutoff."""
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
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    if context is not None and v.sum() > 0:
        sim = context["X"] @ (v / np.linalg.norm(v))
        share = context["Y"][np.argsort(-sim)[:K]].mean(axis=0)
        rows = [r + f"; similar shoppers bought it within {DAYS} days: {s:.0%}" for r, s in zip(rows, share)]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
