"""Question wording: typical-gap persona; the question asks to compare the time since the last purchase with the
person's usual gap for each category before giving the probability."""
from search.seedlib import prompt
from search.variants.gen1.v02_gaps import write as gaps_prompt

FORMAT = "probs-json"
WORDING = ("For each category, compare how long ago it was last bought with this customer's usual gap: a category due or "
           "overdue is likely, one bought once long ago is unlikely. Then give the probability (0 to 1) that this customer "
           "buys at least one item in it on Amazon.com during the {days} days starting {start}.")


def write(history, categories, cutoff, context=None):
    persona = gaps_prompt(history, categories, cutoff).split("\n\n")[0].removeprefix("About this customer:\n")
    return prompt(persona, categories, cutoff, wording=WORDING)
