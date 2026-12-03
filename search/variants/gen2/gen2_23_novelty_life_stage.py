"""Counts, life-stage hints (v38) and the novelty rate of new categories per 84-day period; parents v38 and gen2_21."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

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


def novelty(history, cutoff) -> list:
    if len(history) == 0:
        return []
    d = pd.Timedelta(days=DAYS)
    first = history.groupby("category")["date"].min()
    per = [int(((first >= cutoff - (i + 1) * d) & (first < cutoff - i * d)).sum()) for i in range(4)][::-1]
    lines = [f"Categories of any kind bought for the first time in each of the last four {DAYS}-day periods, oldest first: "
             + ", ".join(map(str, per)) + f" (distinct categories ever: {len(first)})"]
    new = first[first >= cutoff - d].sort_values().tail(15)
    if len(new):
        lines.append(f"Categories first bought in the last {DAYS} days: " + ", ".join(f"{c} ({t:%Y-%m-%d})" for c, t in new.items()))
    return lines


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + hints(history, cutoff) + novelty(history, cutoff)), categories, cutoff, DAYS)
