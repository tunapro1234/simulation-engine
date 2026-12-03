"""Neighbours as v10 but similarity uses the person's buying in all product categories (top 150 plus the 20), for richer matches; parent v10."""
import numpy as np
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
K, COLS = 30, 150


def vectors(h, cols, end):
    w = h[(h["date"] < end) & (h["date"] >= end - pd.Timedelta(days=365)) & h["category"].isin(cols)]
    return w.groupby(["person", "category"]).size().unstack(fill_value=0).reindex(columns=cols, fill_value=0)


def prepare(history_all, categories, cutoff):
    past = cutoff - pd.Timedelta(days=DAYS)
    top = list(history_all.loc[history_all["date"] < past, "category"].value_counts().index[:COLS])
    cols = list(dict.fromkeys(list(categories) + top))
    X = vectors(history_all, cols, past)
    after = history_all[(history_all["date"] >= past) & (history_all["date"] < cutoff)]
    Y = after.groupby(["person", "category"]).size().unstack(fill_value=0).reindex(index=X.index, columns=categories, fill_value=0) > 0
    Xn = np.log1p(X.to_numpy(float))
    Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-9
    return {"cols": cols, "X": Xn, "Y": Y.to_numpy(float)}


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    if context is not None:
        v = np.log1p(vectors(history, context["cols"], cutoff).reindex(columns=context["cols"], fill_value=0).to_numpy(float).sum(axis=0))
        if v.sum() > 0:
            share = context["Y"][np.argsort(-(context["X"] @ (v / np.linalg.norm(v))))[:K]].mean(axis=0)
            rows = [r + f"; similar shoppers bought it within {DAYS} days: {s:.0%}" for r, s in zip(rows, share)]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
