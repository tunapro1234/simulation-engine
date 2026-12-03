"""Counts lines plus a plain-English household profile sentence built from the life-stage themes, and other categories; parents gen2_30, gen2_38."""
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
PROFILE = {"baby": "may have a baby or toddler at home", "kids": "seems to shop for children",
           "pets": "likely has a pet", "new home": "may be furnishing or setting up a home",
           "fitness": "seems into fitness and exercise", "school or office": "buys school or office supplies (a student or home office)",
           "health": "pays attention to health and wellness", "beauty": "buys beauty and grooming products"}
LINKS = {"baby": "TOYS_AND_GAMES, HEALTH_PERSONAL_CARE, HOME", "kids": "TOYS_AND_GAMES, SHIRT, PANTS, SHOES, SOCKS",
         "pets": "HOME", "new home": "HOME, BATTERY, ELECTRONIC_CABLE, DRINKING_CUP",
         "fitness": "NUTRITIONAL_SUPPLEMENT, SHOES, SOCKS, HEADPHONES, DRINKING_CUP",
         "school or office": "ELECTRONIC_CABLE, CHARGING_ADAPTER, ABIS_BOOK, HEADPHONES",
         "health": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT", "beauty": "BEAUTY, SKIN_MOISTURIZER, HEALTH_PERSONAL_CARE"}


def profile(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
    if len(h) == 0:
        return []
    title = h["title"].fillna("").str.lower()
    found = [t for t, words in THEMES.items() if title.apply(lambda s: any(w in s for w in words)).sum() >= 2]
    if not found:
        return ["Profile: no clear household or life-stage signs in the item titles of the last year."]
    linked = []
    for t in found:
        linked += [c for c in LINKS[t].split(", ") if c not in linked]
    return ["Profile from the items bought in the last year: this customer " + "; ".join(PROFILE[t] for t in found) + ".",
            "Categories such customers often buy: " + ", ".join(linked)]


def others(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - pd.Timedelta(days=365)) & ~history["category"].isin(categories)]
    if len(h) == 0:
        return []
    g = h.groupby("category")["date"].agg(["size", "max"]).sort_values(["size", "max"], ascending=False).head(12)
    items = [f"{c} ({int(r['size'])}, last {r['max']:%Y-%m-%d})" for c, r in g.iterrows()]
    return ["Other product categories bought in the last year (items, last date): " + "; ".join(items)]


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    lines = (overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows
             + profile(history, cutoff) + others(history, categories, cutoff))
    return prompt("\n".join(lines), categories, cutoff)
