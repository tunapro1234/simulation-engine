"""Demographic persona: writes the person's survey row as "question: answer" lines (in English).
Input: person (one row of the people table; only the columns in LABELS are written), history (unused).
Output: a profile, line by line (the LLM prompt adds the heading). The survey's 5 data-sharing opinion questions are not demographics, so they are not written."""
import re

import pandas as pd

LABELS = {  # Open E-Commerce 1.0 survey.csv columns (short form of the questions in fields.csv)
    "Q-demos-age": "Age group", "Q-demos-gender": "Gender", "Q-demos-race": "Race",
    "Q-demos-hispanic": "Hispanic, Latino or Spanish origin", "Q-demos-education": "Highest education completed",
    "Q-demos-income": "Household income before taxes, past 12 months", "Q-demos-state": "State",
    "Q-sexual-orientation": "Sexual orientation", "Q-amazon-use-hh-size": "Household size",
    "Q-amazon-use-howmany": "People using this Amazon account",
    "Q-amazon-use-how-oft": "How often the account orders Amazon deliveries",
    "Q-substance-use-cigarettes": "Someone in the household smokes cigarettes",
    "Q-substance-use-marijuana": "Someone in the household smokes marijuana",
    "Q-substance-use-alcohol": "Someone in the household drinks alcohol regularly",
    "Q-personal-diabetes": "Someone in the household has diabetes",
    "Q-personal-wheelchair": "Someone in the household uses a wheelchair",
    "Q-life-changes": "Life changes in 2021",
}


def write(person, history, data=None) -> str:
    lines = []
    for column, label in LABELS.items():
        value = person.get(column)
        if pd.isna(value) or str(value).strip() == "":
            continue
        value = re.sub(r"\s*,\s*(?!\d)", ", ", str(value).strip())  # multiple choice "a,b" -> "a, b"; "$25,000" stays
        lines.append(f"- {label}: {value}")
    return "\n".join(lines)
