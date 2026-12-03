"""Counts plus life-stage hints (v38) plus the holidays in the forecast window and what was bought in the same window a year ago; parent v38."""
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


def nth_weekday(year, month, weekday, nth):
    d = pd.Timestamp(year, month, 1)
    d += pd.Timedelta(days=(weekday - d.weekday()) % 7)
    return d + pd.Timedelta(days=7 * (nth - 1))


def season(history, categories, cutoff) -> list:
    end = cutoff + pd.Timedelta(days=DAYS)
    found = []
    for y in (cutoff.year, cutoff.year + 1):
        days = {"Valentine's Day": pd.Timestamp(y, 2, 14), "Mother's Day": nth_weekday(y, 5, 6, 2),
                "Father's Day": nth_weekday(y, 6, 6, 3), "back to school": pd.Timestamp(y, 8, 15),
                "Halloween": pd.Timestamp(y, 10, 31), "Black Friday": nth_weekday(y, 11, 3, 4) + pd.Timedelta(days=1),
                "Christmas": pd.Timestamp(y, 12, 25)}
        found += [f"{k} ({v:%B %d})" for k, v in days.items() if cutoff <= v < end]
    lines = [f"The forecast window runs {cutoff:%B %d} to {end - pd.Timedelta(days=1):%B %d, %Y} and includes: "
             + (", ".join(found) if found else "no major gift holidays")]
    start = cutoff - pd.Timedelta(days=365)
    h = history[(history["date"] >= start) & (history["date"] < start + pd.Timedelta(days=DAYS))]
    asked = h[h["category"].isin(categories)]["category"].value_counts()
    bought = ", ".join(f"{c} ({k})" for c, k in asked.items()) or "none of the asked categories"
    lines.append(f"In the same {DAYS} days one year earlier this customer bought {len(h)} items: {bought}")
    return lines


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    extra = hints(history, cutoff) + season(history, categories, cutoff)
    return write_prompt("\n".join([persona] + extra), categories, cutoff, DAYS)
