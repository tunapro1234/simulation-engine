"""Counts, life-stage hints (v38) and devices the person seems to own (for cases, screen protectors, covers, cables); parents v38 and gen2_11."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, short

FORMAT = "probs-json"
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", "cat ", "kitten", "pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", "rug", "bed frame"],
          "fitness": ["workout", "yoga", "gym", "dumbbell", "protein", "running"],
          "school or office": ["notebook", "pencil", "office", "desk", "binder", "printer"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", "mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", "nail", "shampoo"]}
DEVICES = {"iPhone": ["iphone"], "Samsung Galaxy": ["galaxy"], "Google Pixel": ["google pixel", "pixel 7", "pixel 8"],
           "iPad": ["ipad"], "Kindle or Fire tablet": ["kindle", "fire hd", "fire tablet"], "Apple Watch": ["apple watch"],
           "AirPods": ["airpods"], "MacBook or laptop": ["macbook", "laptop"],
           "game console": ["nintendo switch", "playstation", "ps5", "xbox"]}


def hints(history, cutoff) -> list:
    history = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
    if len(history) == 0:
        return []
    title = history["title"].fillna("").str.lower()
    out = []
    for theme, words in THEMES.items():
        hit = history[title.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= 2:
            out.append(f"{theme} ({len(hit)} items, last {hit['date'].max():%Y-%m-%d})")
    return ["Household and life-stage hints from item titles in the last year: " + "; ".join(out)] if out else []


def devices(history) -> list:
    if len(history) == 0:
        return []
    title = history["title"].fillna("").str.lower()
    out = []
    for name, words in DEVICES.items():
        hit = history[title.apply(lambda t: any(w in t for w in words))].sort_values("date")
        if len(hit):
            last = hit.iloc[-1]
            out.append(f"- {name}: {len(hit)} related items, last {last['date']:%Y-%m-%d}, e.g. \"{short(last['title'], 60)}\"")
    return ["Devices this customer seems to own or use (from item titles):"] + out if out else []


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + hints(history, cutoff) + devices(history)), categories, cutoff, DAYS)
