"""Counts lines split into bought and never-bought sections, never-bought ones tagged with fitting life-stage themes; parents gen2_30, gen2_38."""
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


def theme_hits(history, cutoff) -> dict:
    h = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
    if len(h) == 0:
        return {}
    title = h["title"].fillna("").str.lower()
    hits = {}
    for theme, words in THEMES.items():
        k = int(title.apply(lambda t: any(w in t for w in words)).sum())
        if k >= 2:
            hits[theme] = k
    return hits


def others(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - pd.Timedelta(days=365)) & ~history["category"].isin(categories)]
    if len(h) == 0:
        return []
    g = h.groupby("category")["date"].agg(["size", "max"]).sort_values(["size", "max"], ascending=False).head(12)
    items = [f"{c} ({int(r['size'])}, last {r['max']:%Y-%m-%d})" for c, r in g.iterrows()]
    return ["Other product categories bought in the last year (items, last date): " + "; ".join(items)]


def write(history, categories, cutoff, context=None):
    hits = theme_hits(history, cutoff)
    bought, never = [], []
    for c, h in by_category(history, categories).items():
        if len(h):
            bought.append(counts_line(c, h, cutoff))
        else:
            signs = [f"{t} items ({k} in the last year)" for t, k in hits.items() if c in LINKS[t].split(", ")]
            never.append(f"- {c}" + (f": fits their {', '.join(signs)}" if signs else ""))
    lines = (overall(history) + [f"Asked categories bought before {cutoff:%Y-%m-%d}:"] + (bought or ["- none"])
             + ["Asked categories never bought (a first purchase would be new):"] + (never or ["- none"])
             + others(history, categories, cutoff))
    return prompt("\n".join(lines), categories, cutoff)
