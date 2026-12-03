"""Counts (v00) plus devices the person seems to own (iPhone, Galaxy, iPad, Kindle...) from titles, for cases, covers, cables; parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, short

FORMAT = "probs-json"
DEVICES = {"iPhone": ["iphone"], "Samsung Galaxy": ["galaxy"], "Google Pixel": ["pixel 6", "pixel 7", "pixel 8", "google pixel"],
           "iPad": ["ipad"], "Kindle or Fire tablet": ["kindle", "fire hd", "fire tablet"], "Apple Watch": ["apple watch", "iwatch"],
           "AirPods": ["airpods"], "MacBook or laptop": ["macbook", "laptop"], "Nintendo Switch": ["nintendo switch"],
           "PlayStation or Xbox": ["playstation", "ps5", "ps4", "xbox"], "Fitbit or Garmin": ["fitbit", "garmin"]}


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
    return write_prompt("\n".join([persona] + devices(history)), categories, cutoff, DAYS)
