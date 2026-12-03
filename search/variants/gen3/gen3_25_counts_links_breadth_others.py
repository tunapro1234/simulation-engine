"""gen3_01 plus a breadth line (categories ever, in the last year, newly started in the last year); parents gen2_30, gen2_38, gen2_29."""
import pandas as pd
from search.seedlib import by_category, counts_line, overall, prompt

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


def others(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - pd.Timedelta(days=365)) & ~history["category"].isin(categories)]
    if len(h) == 0:
        return []
    g = h.groupby("category")["date"].agg(["size", "max"]).sort_values(["size", "max"], ascending=False).head(12)
    items = [f"{c} ({int(r['size'])}, last {r['max']:%Y-%m-%d})" for c, r in g.iterrows()]
    return ["Other product categories bought in the last year (items, last date): " + "; ".join(items)]


def breadth(history, cutoff) -> list:
    if len(history) == 0:
        return []
    start = cutoff - pd.Timedelta(days=365)
    year = history[history["date"] >= start]
    new = int((history.groupby("category")["date"].min() >= start).sum())
    return [f"Breadth: bought in {history['category'].nunique()} product categories overall, {year['category'].nunique()} "
            f"in the last year, {new} of them for the first time in the last year."]


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    lines = (overall(history) + breadth(history, cutoff) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows
             + hints(history, cutoff) + others(history, categories, cutoff))
    return prompt("\n".join(lines), categories, cutoff)
