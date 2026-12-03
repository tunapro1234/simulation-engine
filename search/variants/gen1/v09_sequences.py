"""Cross-category sequences: counts plus, for each asked category, which category this person most often bought in the
30 days before it (their own sequences), and whether that lead category was bought in the last 30 days."""
import pandas as pd

from search.seedlib import by_category, counts_line, overall, prompt

FORMAT = "probs-json"
LEAD = pd.Timedelta(days=30)


def write(history, categories, cutoff, context=None):
    rows, recent = [], set(history.loc[history["date"] >= cutoff - LEAD, "category"])
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff)
        before = [history[(history["date"] < d) & (history["date"] >= d - LEAD) & (history["category"] != c)]["category"]
                  for d in h["date"].drop_duplicates()]
        if before:
            lead = pd.concat(before).value_counts().head(1)
            if len(lead):
                line += f"; usually preceded by {lead.index[0]} (bought in the last 30 days: {'yes' if lead.index[0] in recent else 'no'})"
        rows.append(line)
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
