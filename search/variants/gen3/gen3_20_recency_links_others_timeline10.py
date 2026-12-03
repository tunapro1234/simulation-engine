"""gen3_03 (recency, linked life stage, other categories) plus the last 10 item titles; parents gen2_38, gen2_30, v24."""
import pandas as pd
from search.seedlib import by_category, overall, prompt, short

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


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        rows.append(f"- {c}: " + ("never bought" if len(h) == 0 else f"last bought {(cutoff - h['date'].max()).days} days ago"))
    last = history.sort_values("date").tail(10)
    recent = [f"- {r.date:%Y-%m-%d} {r.category}: {short(r.title, 60)}" for r in last.itertuples()]
    lines = (overall(history) + ["Days since the last purchase per category:"] + rows
             + hints(history, cutoff) + others(history, categories, cutoff)
             + (["The last items bought, oldest first:"] + recent if recent else []))
    return prompt("\n".join(lines), categories, cutoff)
