"""Argyle "silicon sampling" persona: turns survey answers into short first-person sentences (Argyle et al. 2023).
Input: person (Open E-Commerce survey columns, e.g. Q-demos-age), history (unused). Output: a "Racially, I am ..."
style self-description inside a role frame. An empty, "No" or "prefer not" answer drops the sentence (as in the paper)."""
import re

import pandas as pd

SENTENCE = {  # column -> sentence; without "{}" the sentence is written only if the answer is "Yes"
    "Q-demos-race": "Racially, I am {}.",
    "Q-demos-hispanic": "I am of Hispanic, Latino or Spanish origin.",
    "Q-demos-gender": "I describe my gender as {}.",
    "Q-demos-age": "My age group is {}.",
    "Q-demos-state": "I live in {}.",
    "Q-demos-education": "The highest education I completed is: {}.",
    "Q-demos-income": "My household income before taxes last year was {}.",
    "Q-amazon-use-hh-size": "The number of people in my household is {}.",
    "Q-amazon-use-howmany": "The number of people who order with my Amazon account is {}.",
    "Q-amazon-use-how-oft": "We order Amazon deliveries {}.",
    "Q-personal-diabetes": "Someone in my household has diabetes.",
    "Q-personal-wheelchair": "Someone in my household uses a wheelchair.",
    "Q-substance-use-cigarettes": "Someone in my household smokes cigarettes regularly.",
    "Q-substance-use-marijuana": "Someone in my household smokes marijuana regularly.",
    "Q-substance-use-alcohol": "Someone in my household drinks alcohol regularly.",
    "Q-life-changes": "In 2021, my household went through these changes: {}.",
}
LOWERCASE = ("Q-demos-gender", "Q-amazon-use-how-oft")  # lower case in mid-sentence
FRAME = ('In a survey, you described yourself in these words: "{}" You are this person, and you answer every '
         'question the way this person would.')


def sentences(person) -> list:
    out = []
    for column, template in SENTENCE.items():
        v = person.get(column)
        if v is None or pd.isna(v):
            continue
        v = re.sub(r"\s*,\s*(?!\d)", ", ", str(v).strip())
        if v.lower() in ("", "no") or v.lower().startswith("prefer not") or ("{}" not in template and v != "Yes"):
            continue
        v = v.lower() if column in LOWERCASE else v.replace("1 (just me!)", "1")
        out.append(template.format(v))
    return out


def write(person, history, data=None) -> str:
    s = sentences(person)
    return FRAME.format(" ".join(s)) if s else ""
