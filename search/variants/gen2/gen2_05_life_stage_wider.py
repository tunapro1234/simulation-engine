"""Counts plus a wider set of life-stage and interest themes from titles (gaming, devices, travel, cooking, gifts...); parent v38."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"
THEMES = {"baby": ["baby", "infant", "newborn", "toddler", "diaper", "pacifier"],
          "kids": ["kids", "children", "boys", "girls", "lego", "crayon"],
          "pets": ["dog", "puppy", "cat ", "kitten", "pet ", "litter"],
          "new home": ["furniture", "curtain", "mattress", "shelf", "rug", "bed frame"],
          "fitness": ["workout", "yoga", "gym", "dumbbell", "protein", "running"],
          "school or office": ["notebook", "pencil", "office", "desk", "binder", "printer"],
          "health": ["vitamin", "supplement", "pain relief", "thermometer", "mask", "allergy"],
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", "nail", "shampoo"],
          "gaming": ["xbox", "playstation", "nintendo", "gaming", "controller"],
          "phone or tablet": ["iphone", "galaxy", "ipad", "tablet", "phone"],
          "travel": ["travel", "luggage", "suitcase", "passport", "neck pillow"],
          "cooking": ["kitchen", "cooking", "baking", "skillet", "knife"],
          "outdoor and garden": ["garden", "camping", "hiking", "outdoor", "plant"],
          "gifts and holidays": ["gift", "christmas", "birthday", "wrapping", "halloween"],
          "coffee and drinks": ["coffee", "tea ", "tumbler", "mug", "water bottle"],
          "car": ["car ", "vehicle", "automotive", "tire", "dash cam"],
          "reading": ["paperback", "hardcover", "novel", "kindle"],
          "music and audio": ["speaker", "earbuds", "bluetooth", "audio", "headphone"]}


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
    return ["Household, life-stage and interest hints from item titles in the last year: " + "; ".join(out)] if out else []


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + hints(history, cutoff)), categories, cutoff, DAYS)
