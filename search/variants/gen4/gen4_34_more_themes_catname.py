"""gen3_06 with 22 linked themes matched on item titles and category names; parent gen3_06."""
import pandas as pd
from search.seedlib import by_category, overall, prompt

FORMAT = "probs-json"
YEAR = pd.Timedelta(days=365)
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", " cat ", "kitten", " pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", " rug", "bed frame"],
          "fitness": ["workout", "yoga", " gym", "dumbbell", "protein", "running"],
          "school or office": ["notebook", "pencil", "office", " desk", "binder", "printer"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", " mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", " nail", "shampoo"],
          "phone and tablet": ["iphone", "galaxy", "ipad", "kindle", "airpods", " pixel"],
          "gaming": ["nintendo", "xbox", "playstation", " ps5", " ps4", "gaming"],
          "kitchen": ["kitchen", "coffee", " mug", "tumbler", "cooking", "water bottle"],
          "travel and outdoor": ["travel", "camping", "hiking", "outdoor", "luggage", "backpack"],
          "women's clothing": [" women", " dress", " bra ", "leggings", "blouse"],
          "men's clothing": [" men's", " mens ", " men "],
          "gifts and holidays": [" gift", "christmas", "birthday", "halloween", " party"],
          "audio and music": ["headphone", "earbud", "speaker", "guitar", "microphone", " vinyl"],
          "reading": [" book", " novel", "paperback", "hardcover", "bookmark", "journal"],
          "car": [" car ", "vehicle", " truck", "automotive", "dash cam", " tire"],
          "crafts": ["craft", " yarn", "sewing", "acrylic paint", "sticker", "glue"],
          "cleaning": ["cleaner", "detergent", "trash bag", "paper towel", "sponge", "wipes"],
          "skin care": ["lotion", "sunscreen", "face wash", "cleanser", "retinol", "body wash"],
          "computer": ["laptop", "macbook", " usb", "keyboard", " mouse", "monitor"]}
LINKS = {"baby": "TOYS_AND_GAMES, HEALTH_PERSONAL_CARE, HOME", "kids": "TOYS_AND_GAMES, SHIRT, PANTS, SHOES, SOCKS",
         "pets": "HOME", "new home": "HOME, BATTERY, ELECTRONIC_CABLE, DRINKING_CUP",
         "fitness": "NUTRITIONAL_SUPPLEMENT, SHOES, SOCKS, HEADPHONES, DRINKING_CUP",
         "school or office": "ELECTRONIC_CABLE, CHARGING_ADAPTER, ABIS_BOOK, HEADPHONES",
         "health": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT", "beauty": "BEAUTY, SKIN_MOISTURIZER, HEALTH_PERSONAL_CARE",
         "phone and tablet": "CELLULAR_PHONE_CASE, SCREEN_PROTECTOR, CHARGING_ADAPTER, ELECTRONIC_CABLE, "
                             "PORTABLE_ELECTRONIC_DEVICE_COVER",
         "gaming": "HEADPHONES, TOYS_AND_GAMES, ELECTRONIC_CABLE, BATTERY", "kitchen": "DRINKING_CUP, HOME",
         "travel and outdoor": "DRINKING_CUP, BATTERY, CHARGING_ADAPTER, SOCKS, SHOES",
         "women's clothing": "SHIRT, PANTS, SHOES, SOCKS, BEAUTY", "men's clothing": "SHIRT, PANTS, SHOES, SOCKS",
         "gifts and holidays": "GIFT_CARD, TOYS_AND_GAMES",
         "audio and music": "HEADPHONES, ELECTRONIC_CABLE, BATTERY, CHARGING_ADAPTER", "reading": "ABIS_BOOK, GIFT_CARD",
         "car": "CHARGING_ADAPTER, ELECTRONIC_CABLE, BATTERY, DRINKING_CUP", "crafts": "TOYS_AND_GAMES, HOME, ABIS_BOOK",
         "cleaning": "HOME, HEALTH_PERSONAL_CARE", "skin care": "SKIN_MOISTURIZER, BEAUTY, HEALTH_PERSONAL_CARE",
         "computer": "ELECTRONIC_CABLE, CHARGING_ADAPTER, PORTABLE_ELECTRONIC_DEVICE_COVER, HEADPHONES, SCREEN_PROTECTOR"}


def hints(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - YEAR]
    if len(h) == 0:
        return []
    text = h["title"].fillna("").astype(str) + " " + h["category"].astype(str).str.replace("_", " ")
    text = " " + text.str.lower() + " "
    out = []
    for theme, words in THEMES.items():
        hit = h[text.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= 2:
            out.append(f"- {theme}: {len(hit)} items, last {hit['date'].max():%Y-%m-%d}; often goes with {LINKS[theme]}")
    return ["Household, device and life-stage hints from item titles and categories in the last year:"] + out if out else []


def others(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - YEAR) & ~history["category"].isin(categories)]
    if len(h) == 0:
        return []
    g = h.groupby("category")["date"].agg(["size", "max"]).sort_values(["size", "max"], ascending=False).head(12)
    items = [f"{c} ({int(r['size'])}, last {r['max']:%Y-%m-%d})" for c, r in g.iterrows()]
    return ["Other product categories bought in the last year (items, last date): " + "; ".join(items)]


def write(history, categories, cutoff, context=None):
    rows = ["Days since the last purchase per category:"]
    for c, h in by_category(history, categories).items():
        rows.append(f"- {c}: " + ("never bought" if len(h) == 0 else f"last bought {(cutoff - h['date'].max()).days} days ago"))
    lines = overall(history) + rows + hints(history, cutoff) + others(history, categories, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
