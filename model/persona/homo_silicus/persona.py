"""Homo silicus-style persona: a "you are a human" preamble + one sentence endowing the person (Horton 2023;
Manning et al. 2025). Input: person (Open E-Commerce survey columns), history (unused). Output: two sentences.
The games' social preference types are not in this data; here the one sentence is built from age, gender, state, income and order frequency."""
import pandas as pd

PREAMBLE = "You are a human being with all the cognitive biases and heuristics that come with it."
PARTS = {  # column -> sentence part; an empty or "prefer not" answer drops the part
    "Q-demos-age": "aged {}",
    "Q-demos-state": "living in {}",
    "Q-demos-income": "with a household income of {} a year",
    "Q-amazon-use-how-oft": "whose household orders from Amazon {}",
}


def write(person, history, data=None) -> str:
    gender = str(person.get("Q-demos-gender", "")).lower()
    opening = f"You are a {gender} American Amazon customer" if gender in ("female", "male") else \
        "You are an American Amazon customer"
    parts = [t.format(str(person[c]).lower() if c == "Q-amazon-use-how-oft" else person[c])
             for c, t in PARTS.items()
             if c in person and not pd.isna(person[c]) and not str(person[c]).lower().startswith("prefer not")]
    return f"{PREAMBLE} {', '.join([opening] + parts)}."
