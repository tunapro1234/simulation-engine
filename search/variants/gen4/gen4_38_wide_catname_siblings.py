"""gen3_06 with themes matched on titles and category names plus per-category related non-asked categories; parents gen3_06, gen4 ideas 03 and 17."""
import pandas as pd
from search.seedlib import by_category, overall, prompt

FORMAT = "probs-json"
YEAR = pd.Timedelta(days=365)
SIBLINGS = {"SHOES": ["BOOT", "SANDAL", "SNEAKER", "SLIPPER", "SHOE"], "SOCKS": ["UNDERPANTS", "HOSIERY", "UNDERWEAR", "BRA"],
            "SHIRT": ["DRESS", "SWEATER", "SWEATSHIRT", "COAT", "BLOUSE", "SHORTS", "SKIRT", "JACKET"],
            "PANTS": ["SHORTS", "JEANS", "LEGGINGS", "SKIRT", "UNDERPANTS", "OVERALLS"],
            "CELLULAR_PHONE_CASE": ["CELLULAR_PHONE", "SMARTPHONE"], "SCREEN_PROTECTOR": ["CELLULAR_PHONE", "TABLET", "WATCH"],
            "PORTABLE_ELECTRONIC_DEVICE_COVER": ["TABLET", "COMPUTER", "EBOOK", "CAMERA", "KEYBOARD"],
            "CHARGING_ADAPTER": ["POWER", "CHARGER", "CELLULAR_PHONE", "TABLET"],
            "ELECTRONIC_CABLE": ["COMPUTER", "ADAPTER", "TELEVISION", "MONITOR", "HUB", "ROUTER"],
            "HEADPHONES": ["SPEAKER", "AUDIO", "MICROPHONE"], "BATTERY": ["FLASHLIGHT", "REMOTE", "SMOKE", "CAMERA"],
            "DRINKING_CUP": ["BOTTLE", "MUG", "KITCHEN", "COFFEE", "TEA", "DRINKWARE"],
            "BEAUTY": ["MAKEUP", "NAIL", "HAIR", "COSMETIC", "LIPSTICK", "MASCARA", "FRAGRANCE"],
            "SKIN_MOISTURIZER": ["SKIN", "SUNSCREEN", "LOTION", "CLEANSER", "SERUM"],
            "HEALTH_PERSONAL_CARE": ["MEDICATION", "VITAMIN", "TOOTH", "SHAVE", "RAZOR", "BANDAGE", "DRUG"],
            "NUTRITIONAL_SUPPLEMENT": ["VITAMIN", "PROTEIN", "NUTRITION", "FOOD", "SNACK"],
            "TOYS_AND_GAMES": ["TOY", "PUZZLE", "GAME", "DOLL", "BABY", "CRAFT"], "ABIS_BOOK": ["BOOK", "MUSIC", "DVD", "VIDEO"],
            "HOME": ["FURNITURE", "BED", "PILLOW", "STORAGE", "DECOR", "LAMP", "CURTAIN", "BLANKET"], "GIFT_CARD": ["GIFT"]}
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", " cat ", "kitten", " pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", " rug", "bed frame"],
          "fitness": ["workout", "yoga", " gym", "dumbbell", "protein", "running"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", " mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", " nail", "shampoo"],
          "phone and tablet": ["iphone", "galaxy", "ipad", "kindle", "airpods", " pixel"],
          "gaming": ["nintendo", "xbox", "playstation", " ps5", " ps4", "gaming"],
          "travel and outdoor": ["travel", "camping", "hiking", "outdoor", "luggage", "backpack"],
          "women's clothing": [" women", " dress", " bra ", "leggings", "blouse"],
          "men's clothing": [" men's", " mens ", " men "],
          "gifts and holidays": [" gift", "christmas", "birthday", "halloween", " party"]}
LINKS = {"baby": "TOYS_AND_GAMES, HEALTH_PERSONAL_CARE, HOME", "kids": "TOYS_AND_GAMES, SHIRT, PANTS, SHOES, SOCKS",
         "pets": "HOME", "new home": "HOME, BATTERY, ELECTRONIC_CABLE, DRINKING_CUP",
         "fitness": "NUTRITIONAL_SUPPLEMENT, SHOES, SOCKS, HEADPHONES, DRINKING_CUP",
         "health": "HEALTH_PERSONAL_CARE, NUTRITIONAL_SUPPLEMENT", "beauty": "BEAUTY, SKIN_MOISTURIZER, HEALTH_PERSONAL_CARE",
         "phone and tablet": "CELLULAR_PHONE_CASE, SCREEN_PROTECTOR, CHARGING_ADAPTER, ELECTRONIC_CABLE, "
                             "PORTABLE_ELECTRONIC_DEVICE_COVER",
         "gaming": "HEADPHONES, TOYS_AND_GAMES, ELECTRONIC_CABLE, BATTERY",
         "travel and outdoor": "DRINKING_CUP, BATTERY, CHARGING_ADAPTER, SOCKS, SHOES",
         "women's clothing": "SHIRT, PANTS, SHOES, SOCKS, BEAUTY", "men's clothing": "SHIRT, PANTS, SHOES, SOCKS",
         "gifts and holidays": "GIFT_CARD, TOYS_AND_GAMES"}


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


def siblings(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - YEAR) & ~history["category"].isin(categories)]
    counts = h["category"].astype(str).value_counts()
    out = []
    for c in categories:
        hits = [f"{o} ({k})" for o, k in counts.items() if any(w in o for w in SIBLINGS.get(c, []))][:4]
        if hits:
            out.append(f"- {c}: related {', '.join(hits)}")
    return ["Related other categories bought in the last year (items), per asked category:"] + out if out else []


def write(history, categories, cutoff, context=None):
    rows = ["Days since the last purchase per category:"]
    for c, h in by_category(history, categories).items():
        rows.append(f"- {c}: " + ("never bought" if len(h) == 0 else f"last bought {(cutoff - h['date'].max()).days} days ago"))
    lines = overall(history) + rows + hints(history, cutoff) + siblings(history, categories, cutoff)
    return prompt("\n".join(lines), categories, cutoff)
