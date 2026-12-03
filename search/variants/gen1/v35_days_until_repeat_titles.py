"""Format + replenishment: the re-ordered items persona (v30), asked for days until the next purchase."""
from search.seedlib import prompt
from search.variants.gen1.v30_repeat_titles import write as repeat_prompt

FORMAT = "days-until"


def write(history, categories, cutoff, context=None):
    persona = repeat_prompt(history, categories, cutoff).split("\n\n")[0].removeprefix("About this customer:\n")
    return prompt(persona, categories, cutoff, "days-until")
