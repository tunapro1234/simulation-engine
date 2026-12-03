"""Neighbours (v10: counts plus what the 30 most similar open people bought next) plus life-stage hints (v38); parents v10 and v38."""
import numpy as np
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
K = 30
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
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows + hints(history, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
