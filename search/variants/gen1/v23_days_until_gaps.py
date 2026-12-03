"""Format + gaps: the typical-gap persona (v02_gaps), asked for days until the next purchase (a gap question gets a gap answer)."""
from search.seedlib import prompt
from search.variants.gen1.v02_gaps import write as gaps_prompt

FORMAT = "days-until"


def write(history, categories, cutoff, context=None):
    persona = gaps_prompt(history, categories, cutoff).split("\n\n")[0].removeprefix("About this customer:\n")
    return prompt(persona, categories, cutoff, "days-until")
