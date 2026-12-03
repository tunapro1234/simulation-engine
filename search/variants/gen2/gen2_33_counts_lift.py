"""Counts plus, on never-bought cells, the strongest learned lead-in: among open people who bought a category the person bought, how many started this one; parent v00."""
import numpy as np
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
FEAT, MIN = 80, 30


def prepare(history_all, categories, cutoff):
    past = cutoff - pd.Timedelta(days=DAYS)
    before = history_all[history_all["date"] < past]
    year = before[before["date"] >= past - pd.Timedelta(days=365)]
    feats = list(year["category"].value_counts().index[:FEAT])
    people = before["person"].unique()
    A = (pd.crosstab(year["person"], year["category"]).reindex(index=people, columns=feats, fill_value=0).to_numpy() > 0).astype(float)
    had = pd.crosstab(before["person"], before["category"]).reindex(index=people, columns=categories, fill_value=0).to_numpy() > 0
    w = history_all[(history_all["date"] >= past) & (history_all["date"] < cutoff)]
    got = pd.crosstab(w["person"], w["category"]).reindex(index=people, columns=categories, fill_value=0).to_numpy() > 0
    N, B = (~had).astype(float), (got & ~had).astype(float)
    den, num = A.T @ N, A.T @ B
    rate = np.where(den >= MIN, num / np.maximum(den, 1), np.nan)
    return {"feats": feats, "rate": rate, "base": B.sum(axis=0) / np.maximum(N.sum(axis=0), 1)}


def lead_in(j, have, context) -> str:
    idx = [i for i, f in enumerate(context["feats"]) if f in have]
    if not idx:
        return ""
    vals = context["rate"][idx, j]
    if np.isnan(vals).all():
        return ""
    k = int(np.nanargmax(vals))
    r, b = vals[k], context["base"][j]
    if r <= b:
        return ""
    return (f"; among shoppers who bought {context['feats'][idx[k]]} but never this, {r:.0%} started it within {DAYS} days "
            f"(all such shoppers {b:.0%})")


def write(history, categories, cutoff, context=None):
    have = set(history.loc[history["date"] >= cutoff - pd.Timedelta(days=365), "category"])
    rows = []
    for j, (c, h) in enumerate(by_category(history, categories).items()):
        row = counts_line(c, h, cutoff)
        if len(h) == 0 and context is not None:
            row += lead_in(j, have, context)
        rows.append(row)
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
