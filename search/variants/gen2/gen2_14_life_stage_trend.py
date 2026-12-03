"""Counts lines with the recent-against-usual rate (v12) appended, plus life-stage hints (v38); parents v38 and v12."""
import pandas as pd
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, by_category, counts_line, overall

FORMAT = "probs-json"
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


def write(history, categories, cutoff, context=None):
    d, rows = pd.Timedelta(days=DAYS), []
    for c, h in by_category(history, categories).items():
        row = counts_line(c, h, cutoff)
        if len(h):
            last = (h["date"] >= cutoff - d).sum()
            before = ((h["date"] >= cutoff - d - pd.Timedelta(days=365)) & (h["date"] < cutoff - d)).sum() * DAYS / 365
            row += f"; {last} in the last {DAYS} days against {before:.1f} per {DAYS} days in the year before"
        rows.append(row)
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows + hints(history, cutoff)
    return write_prompt("\n".join(lines), categories, cutoff, DAYS)
