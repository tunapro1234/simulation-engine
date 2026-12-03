"""gen2_30 plus other (not asked) categories of the last year whose names point to asked ones (PHONE -> cases, PET -> HOME); parents gen2_30, gen2_38."""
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
NAME_LINKS = {"PHONE": "CELLULAR_PHONE_CASE, SCREEN_PROTECTOR, CHARGING_ADAPTER", "TABLET": "PORTABLE_ELECTRONIC_DEVICE_COVER",
              "COMPUTER": "ELECTRONIC_CABLE, CHARGING_ADAPTER, HEADPHONES", "BABY": "TOYS_AND_GAMES, HEALTH_PERSONAL_CARE",
              "PET": "HOME", "KITCHEN": "DRINKING_CUP, HOME", "VITAMIN": "NUTRITIONAL_SUPPLEMENT", "HAIR": "BEAUTY",
              "SKIN": "SKIN_MOISTURIZER, BEAUTY", "COSMETIC": "BEAUTY", "DRESS": "SHIRT, SHOES", "UNDERPANTS": "SOCKS, PANTS",
              "SPORT": "SHOES, SOCKS, DRINKING_CUP", "OUTDOOR": "DRINKING_CUP, SHOES", "TOY": "TOYS_AND_GAMES",
              "GAME": "TOYS_AND_GAMES, HEADPHONES", "SPEAKER": "HEADPHONES, ELECTRONIC_CABLE", "CAMERA": "BATTERY"}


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


def name_links(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - pd.Timedelta(days=365)) & ~history["category"].isin(categories)]
    out = []
    for c, g in h.groupby("category"):
        tokens = str(c).split("_")
        linked = [v for k, v in NAME_LINKS.items() if k in tokens or k + "S" in tokens]
        if linked:
            out.append(f"- {c} ({len(g)} items, last {g['date'].max():%Y-%m-%d}): often goes with {'; '.join(linked)}")
    return ["Other categories bought in the last year that relate to the asked ones:"] + out if out else []


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    lines = (overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows
             + hints(history, cutoff) + name_links(history, categories, cutoff))
    return prompt("\n".join(lines), categories, cutoff)
