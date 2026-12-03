"""gen2_30 with extra life-event themes (wedding, pregnancy, college, teen, senior, home improvement, garden) each linked to asked categories; parent gen2_30."""
import pandas as pd
from search.seedlib import by_category, counts_line, overall, prompt

FORMAT = "probs-json"
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", " cat ", "kitten", " pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", " rug", "bed frame"],
          "fitness": ["workout", "yoga", " gym", "dumbbell", "protein", "running"],
          "school or office": ["notebook", "pencil", "office", " desk", "binder", "printer"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", " mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", " nail", "shampoo"],
          "wedding": ["wedding", "bridal", " bride", "engagement"],
          "pregnancy": ["pregnancy", "maternity", "prenatal", "nursing"],
          "college or dorm": ["college", " dorm", "student", "textbook"],
          "teen": [" teen", "tween"],
          "older adult": ["senior", "elderly", "hearing aid", "reading glasses", "pill organizer", " cane "],
          "home improvement": [" drill", "screwdriver", " paint", "toolbox", " tool "],
          "garden": ["garden", " plant", " seeds", " hose", "planter"]}
LINKS = {"baby": "TOYS_AND_GAMES, HEALTH_PERSONAL_CARE, HOME", "kids": "TOYS_AND_GAMES, SHIRT, PANTS, SHOES, SOCKS",
         "pets": "HOME", "new home": "HOME, BATTERY, ELECTRONIC_CABLE, DRINKING_CUP",
         "fitness": "NUTRITIONAL_SUPPLEMENT, SHOES, SOCKS, HEADPHONES, DRINKING_CUP",
         "school or office": "ELECTRONIC_CABLE, CHARGING_ADAPTER, ABIS_BOOK, HEADPHONES",
         "health": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT", "beauty": "BEAUTY, SKIN_MOISTURIZER, HEALTH_PERSONAL_CARE",
         "wedding": "HOME, GIFT_CARD, BEAUTY", "pregnancy": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT, SKIN_MOISTURIZER",
         "college or dorm": "HOME, ELECTRONIC_CABLE, CHARGING_ADAPTER, HEADPHONES, ABIS_BOOK",
         "teen": "CELLULAR_PHONE_CASE, HEADPHONES, BEAUTY, SHIRT", "older adult": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT",
         "home improvement": "HOME, BATTERY", "garden": "HOME"}


def hints(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
    if len(h) == 0:
        return []
    title = " " + h["title"].fillna("").str.lower() + " "
    out = []
    for theme, words in THEMES.items():
        hit = h[title.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= 2:
            out.append(f"- {theme}: {len(hit)} items, last {hit['date'].max():%Y-%m-%d}; often goes with {LINKS[theme]}")
    return ["Household, life-stage and life-event hints from item titles in the last year:"] + out if out else []


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows + hints(history, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
