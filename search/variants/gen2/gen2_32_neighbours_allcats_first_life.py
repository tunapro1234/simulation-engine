"""Neighbours matched on all product categories (not only the 20), shown on never-bought cells, plus life-stage hints; parents v10 and v38."""
import numpy as np
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
K, COLS = 30, 150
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
    groups = by_category(history, categories)
    rows = [counts_line(c, h, cutoff) for c, h in groups.items()]
    if context is not None:
        v = np.log1p(vectors(history, context["cols"], cutoff).reindex(columns=context["cols"], fill_value=0).to_numpy(float).sum(axis=0))
        if v.sum() > 0:
            share = context["Y"][np.argsort(-(context["X"] @ (v / np.linalg.norm(v))))[:K]].mean(axis=0)
            rows = [r + (f"; similar shoppers bought it within {DAYS} days: {s:.0%}" if len(h) == 0 else "")
                    for r, s, h in zip(rows, share, groups.values())]
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows + hints(history, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
