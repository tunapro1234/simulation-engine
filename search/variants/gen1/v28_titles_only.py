"""Titles only: the 60 most recent product titles (no categories, no dates) so the model infers the household and
its needs, then the usual question."""
from search.seedlib import prompt, short

FORMAT = "probs-json"
N = 60


def write(history, categories, cutoff, context=None):
    titles = history.sort_values("date")["title"].dropna().tail(N).iloc[::-1]
    persona = "Products this customer bought most recently (newest first):\n" + "\n".join(f"- {short(t, 80)}" for t in titles)
    return prompt(persona if len(titles) else "", categories, cutoff)
