"""Counts with learned lead-in categories on never-bought cells (gen2_33) plus life-stage hints (v38); parents gen2_33 and v38."""
import numpy as np
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
FEAT, MIN = 80, 30
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", "cat ", "kitten", "pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", "rug", "bed frame"],
          "fitness": ["workout", "yoga", "gym", "dumbbell", "protein", "running"],
          "school or office": ["notebook", "pencil", "office", "desk", "binder", "printer"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", "mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", "nail", "shampoo"]}


def hints(history, cutoff) -> list:
    history = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
    if len(history) == 0:
        return []
    title = history["title"].fillna("").str.lower()
    out = []
    for theme, words in THEMES.items():
        hit = history[title.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= 2:
            out.append(f"{theme} ({len(hit)} items, last {hit['date'].max():%Y-%m-%d})")
    return ["Household and life-stage hints from item titles in the last year: " + "; ".join(out)] if out else []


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
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows + hints(history, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
