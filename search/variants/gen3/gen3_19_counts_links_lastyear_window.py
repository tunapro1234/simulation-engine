"""gen2_30 plus which asked categories they bought in the same 84-day window one year earlier (seasonal firsts and repeats); parents gen2_30, gen2_13."""
import pandas as pd
from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", "cat ", "kitten", "pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", "rug", "bed frame"],
          "fitness": ["workout", "yoga", "gym", "dumbbell", "protein", "running"],
          "school or office": ["notebook", "pencil", "office", "desk", "binder", "printer"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", "mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", "nail", "shampoo"]}
LINKS = {"baby": "TOYS_AND_GAMES, HEALTH_PERSONAL_CARE, HOME", "kids": "TOYS_AND_GAMES, SHIRT, PANTS, SHOES, SOCKS",
         "pets": "HOME", "new home": "HOME, BATTERY, ELECTRONIC_CABLE, DRINKING_CUP",
         "fitness": "NUTRITIONAL_SUPPLEMENT, SHOES, SOCKS, HEADPHONES, DRINKING_CUP",
         "school or office": "ELECTRONIC_CABLE, CHARGING_ADAPTER, ABIS_BOOK, HEADPHONES",
         "health": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT", "beauty": "BEAUTY, SKIN_MOISTURIZER, HEALTH_PERSONAL_CARE"}


def hints(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
    if len(h) == 0:
        return []
    title = h["title"].fillna("").str.lower()
    out = []
    for theme, words in THEMES.items():
        hit = h[title.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= 2:
            out.append(f"- {theme}: {len(hit)} items, last {hit['date'].max():%Y-%m-%d}; often goes with {LINKS[theme]}")
    return ["Household and life-stage hints from item titles in the last year:"] + out if out else []


def last_year(history, categories, cutoff) -> list:
    start = cutoff - pd.Timedelta(days=365)
    if len(history) == 0 or history["date"].min() > start:
        return []
    end = start + pd.Timedelta(days=DAYS)
    w = history[(history["date"] >= start) & (history["date"] < end) & history["category"].isin(categories)]
    cats = sorted(w["category"].unique())
    return [f"Asked categories bought in the same {DAYS} days one year earlier ({start:%Y-%m-%d} to {end:%Y-%m-%d}): "
            + (", ".join(cats) if cats else "none")]


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    lines = (overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows
             + last_year(history, categories, cutoff) + hints(history, cutoff))
    return prompt("\n".join(lines), categories, cutoff)
