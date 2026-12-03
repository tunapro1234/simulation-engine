"""Counts (v00) with, per asked category, how many items in other categories have related title words (iphone -> case); parent v00."""
import pandas as pd
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, by_category, counts_line, overall

FORMAT = "probs-json"
RELATED = {"ABIS_BOOK": ["book", "novel", "paperback", "kindle"],
           "BATTERY": ["remote", "flashlight", "batteries", "smoke detector", "aaa"],
           "BEAUTY": ["makeup", "nail", "lipstick", "mascara", "hair"],
           "CELLULAR_PHONE_CASE": ["iphone", "galaxy", "pixel", "phone"],
           "CHARGING_ADAPTER": ["charger", "usb", "iphone", "ipad", "phone"],
           "DRINKING_CUP": ["coffee", "tea ", "tumbler", "mug", "water bottle"],
           "ELECTRONIC_CABLE": ["usb", "hdmi", "charger", "lightning", "monitor"],
           "GIFT_CARD": ["gift", "birthday", "christmas", "greeting card"],
           "HEADPHONES": ["bluetooth", "audio", "earbuds", "music", "gaming"],
           "HEALTH_PERSONAL_CARE": ["vitamin", "toothbrush", "razor", "soap", "medicine"],
           "HOME": ["kitchen", "storage", "decor", "towel", "bedding", "furniture"],
           "NUTRITIONAL_SUPPLEMENT": ["vitamin", "protein", "supplement", "gummies", "workout"],
           "PANTS": ["jeans", "shirt", "shorts", "leggings", "clothing"],
           "PORTABLE_ELECTRONIC_DEVICE_COVER": ["ipad", "tablet", "kindle", "laptop", "airpods"],
           "SCREEN_PROTECTOR": ["iphone", "galaxy", "ipad", "phone case", "tablet"],
           "SHIRT": ["t-shirt", "pants", "jeans", "shorts", "dress"],
           "SHOES": ["sneaker", "socks", "running", "boots", "sandals"],
           "SKIN_MOISTURIZER": ["lotion", "serum", "skin", "cream", "sunscreen"],
           "SOCKS": ["shoes", "sneaker", "underwear", "boots"],
           "TOYS_AND_GAMES": ["kids", "toddler", "baby", "puzzle", "lego", "board game"]}


def related(c, history) -> str:
    words = RELATED.get(c, [])
    other = history[history["category"] != c]
    if not words or len(other) == 0:
        return ""
    title = other["title"].fillna("").str.lower()
    hit = other[title.apply(lambda t: any(w in t for w in words))]
    return f"; related items bought in other categories: {len(hit)}, last {hit['date'].max():%Y-%m-%d}" if len(hit) else ""


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) + related(c, history) for c, h in by_category(history, categories).items()]
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows
    return write_prompt("\n".join(lines), categories, cutoff, DAYS)
