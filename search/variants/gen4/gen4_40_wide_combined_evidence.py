"""gen3_06 with category-name themes, example titles, linked categories marked bought/never, and the last 10 titles; parents gen3_06, gen3_20."""
import pandas as pd
from search.seedlib import by_category, overall, prompt, short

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
          "gifts and holidays": [" gift", "christmas", "birthday", "halloween", " party"]}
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
         "gifts and holidays": "GIFT_CARD, TOYS_AND_GAMES"}


def hints(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - YEAR].sort_values("date")
    if len(h) == 0:
        return []
    bought = set(history["category"])
    text = h["title"].fillna("").astype(str) + " " + h["category"].astype(str).str.replace("_", " ")
    text = " " + text.str.lower() + " "
    out = []
    for theme, words in THEMES.items():
        hit = h[text.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= 2:
            example = short(hit["title"].iloc[-1], 50)
            linked = ", ".join(c if c in bought else f"{c} (never bought)" for c in LINKS[theme].split(", "))
            out.append(f'- {theme}: {len(hit)} items, last {hit["date"].max():%Y-%m-%d}, e.g. "{example}"; '
                       f"often goes with {linked}")
    return ["Household, device and life-stage hints from item titles and categories in the last year:"] + out if out else []


def others(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - YEAR) & ~history["category"].isin(categories)]
    if len(h) == 0:
        return []
    g = h.groupby("category")["date"].agg(["size", "max"]).sort_values(["size", "max"], ascending=False).head(12)
    items = [f"{c} ({int(r['size'])}, last {r['max']:%Y-%m-%d})" for c, r in g.iterrows()]
    return ["Other product categories bought in the last year (items, last date): " + "; ".join(items)]


def timeline(history, k=10) -> list:
    last = history.sort_values("date").tail(k)
    recent = [f"- {r.date:%Y-%m-%d} {r.category}: {short(r.title, 60)}" for r in last.itertuples()]
    return ["The last items bought, oldest first:"] + recent if recent else []


def write(history, categories, cutoff, context=None):
    rows = ["Days since the last purchase per category:"]
    for c, h in by_category(history, categories).items():
        rows.append(f"- {c}: " + ("never bought" if len(h) == 0 else f"last bought {(cutoff - h['date'].max()).days} days ago"))
    lines = (overall(history) + rows + hints(history, cutoff) + others(history, categories, cutoff)
             + timeline(history))
    return prompt("\n".join(lines), categories, cutoff)
