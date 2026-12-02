"""Neighbours on the counts persona: the history_counts persona plus the same K similar OPEN people and what they bought
next as the neighbours persona (model/persona/neighbours; history only, never the target).
Input: person (row with person id), history (that person's purchases before the cutoff), data. Output: English text."""
from model.persona.history_counts.persona import write as counts_text
from model.persona.neighbours.persona import lines


def write(person, history, data=None) -> str:
    return counts_text(person, history, data) + lines(person, history, data)
