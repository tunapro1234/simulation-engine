"""Format + titles: the titles persona (v04) asked for a ranking."""
from search.seedlib import prompt
from search.variants.gen1.v04_titles_last import write as titles_prompt

FORMAT = "rank"


def write(history, categories, cutoff, context=None):
    persona = titles_prompt(history, categories, cutoff).split("\n\n")[0].removeprefix("About this customer:\n")
    return prompt(persona, categories, cutoff, "rank")
