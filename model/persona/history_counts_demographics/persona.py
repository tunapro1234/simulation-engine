"""Counts plus demographics (B10): the history_counts persona plus the person's demographics from the survey, as
"label: answer" lines. Only demographics are written (age, gender, race, Hispanic origin, education, income, state, household
size, people on the account): not health, substance use, sexual orientation or life events (sensitive, and not demographics),
and not how often the account orders (a statement about buying, given after the cutoff). The survey was filled in late 2022,
after the cutoff; these answers change slowly.
Input: person (row of the people table), history (that person's purchases before the cutoff), data. Output: English text."""
from model.persona.demographic.persona import write as survey_lines
from model.persona.history_counts.persona import write as counts_text

KEEP = ["Q-demos-age", "Q-demos-gender", "Q-demos-race", "Q-demos-hispanic", "Q-demos-education", "Q-demos-income",
        "Q-demos-state", "Q-amazon-use-hh-size", "Q-amazon-use-howmany"]


def write(person, history, data=None) -> str:
    lines = survey_lines(person[[c for c in KEEP if c in person.index]], history, data)
    return counts_text(person, history, data) + ("\nAbout the customer (from a survey):\n" + lines if lines else "")
