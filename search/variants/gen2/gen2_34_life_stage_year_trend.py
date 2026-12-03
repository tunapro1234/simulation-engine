"""Life-stage hints as v38 but counted in the last year against the year before, to show a household that is changing; parent v38."""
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
          "beauty": ["makeup", "lipstick", "serum", "moisturizer", "nail", "shampoo"]}


def hints(history, cutoff) -> list:
    history = history[history["date"] >= cutoff - pd.Timedelta(days=730)]
    if len(history) == 0:
        return []
    title = history["title"].fillna("").str.lower()
    split = cutoff - pd.Timedelta(days=365)
    out = []
    for theme, words in THEMES.items():
        hit = history[title.apply(lambda t: any(w in t for w in words))]
        recent = int((hit["date"] >= split).sum())
        if recent >= 1 and len(hit) >= 2:
            out.append(f"{theme} ({recent} items in the last year, {len(hit) - recent} in the year before, "
                       f"last {hit['date'].max():%Y-%m-%d})")
    return ["Household and life-stage hints from item titles: " + "; ".join(out)] if out else []


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + hints(history, cutoff)), categories, cutoff, DAYS)
