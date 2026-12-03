"""Raw timeline of the last 40 purchases (v24) plus life-stage hints (v38), no counts; parents v24 and v38."""
import pandas as pd
from search.seedlib import overall, prompt, short

FORMAT = "probs-json"
N = 40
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
    h = history.sort_values("date").tail(N)
    rows = [f"{r.date:%Y-%m-%d} {r.category} ${r.price:.2f} {short(r.title, 60)}" for r in h.itertuples()]
    lines = overall(history)[:3] + [f"The last {len(rows)} purchases, oldest first:"] + rows + hints(history, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
