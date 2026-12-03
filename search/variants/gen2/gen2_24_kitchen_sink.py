"""Counts plus every first-purchase signal: life-stage hints (v38), devices, other categories and novelty rate; parent v38."""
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
DEVICES = {"iPhone": ["iphone"], "Samsung Galaxy": ["galaxy"], "iPad": ["ipad"], "Kindle or Fire tablet": ["kindle", "fire hd"],
           "Apple Watch": ["apple watch"], "AirPods": ["airpods"], "laptop": ["macbook", "laptop"],
           "game console": ["nintendo switch", "playstation", "ps5", "xbox"]}


def matches(history, groups, label, minimum) -> list:
    title = history["title"].fillna("").str.lower()
    out = []
    for name, words in groups.items():
        hit = history[title.apply(lambda t: any(w in t for w in words))]
        if len(hit) >= minimum:
            out.append(f"{name} ({len(hit)} items, last {hit['date'].max():%Y-%m-%d})")
    return [label + "; ".join(out)] if out else []


def others(history, categories, cutoff) -> list:
    h = history[(history["date"] >= cutoff - pd.Timedelta(days=365)) & ~history["category"].isin(categories)]
    if len(h) == 0:
        return []
    g = h.groupby("category")["date"].agg(["size", "max"]).sort_values(["size", "max"], ascending=False).head(10)
    return ["Other product categories bought in the last year (items): " + "; ".join(f"{c} ({int(r['size'])})" for c, r in g.iterrows())]


def novelty(history, cutoff) -> list:
    d = pd.Timedelta(days=DAYS)
    first = history.groupby("category")["date"].min()
    per = [int(((first >= cutoff - (i + 1) * d) & (first < cutoff - i * d)).sum()) for i in range(4)][::-1]
    return [f"Categories of any kind bought for the first time in each of the last four {DAYS}-day periods, oldest first: "
            + ", ".join(map(str, per))]


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    extra = []
    if len(history):
        year = history[history["date"] >= cutoff - pd.Timedelta(days=365)]
        if len(year):
            extra += matches(year, THEMES, "Household and life-stage hints from item titles in the last year: ", 2)
        extra += matches(history, DEVICES, "Devices this customer seems to own (from item titles): ", 1)
        extra += others(history, categories, cutoff) + novelty(history, cutoff)
    return write_prompt("\n".join([persona] + extra), categories, cutoff, DAYS)
