"""History titles persona (B5): the history_counts persona plus item titles, which LightGBM never sees: the most recent
items and the items bought more than once (brand and pack size hint at refill cycles). Titles are cut to TITLE_CHARS.
Input: person (unused), history (that person's purchases before the cutoff; needs the title column), data (categories, cutoff).
Output: English text."""
from model.persona.history_counts.persona import write as counts

RECENT_N = 10      # most recent items listed
REPEATED_N = 10    # items bought on more than one day, most days first
TITLE_CHARS = 70


def short(title) -> str:
    t = " ".join(str(title).split())
    return t if len(t) <= TITLE_CHARS else t[:TITLE_CHARS - 3] + "..."


def write(person, history, data=None) -> str:
    text = counts(person, history, data)
    h = history.dropna(subset=["title"]).sort_values("date", ascending=False)
    if len(h) == 0:
        return text
    recent = [f"- {r.date:%Y-%m-%d} {r.category}: {short(r.title)}" for r in h.head(RECENT_N).itertuples()]
    days = h.groupby("title")["date"].agg(["nunique", "max"])
    days = days[days["nunique"] > 1].sort_values(["nunique", "max"], ascending=False).head(REPEATED_N)
    repeated = [f"- {short(t)}: on {r['nunique']} days, last {r['max']:%Y-%m-%d}" for t, r in days.iterrows()]
    return "\n".join([text, "Most recent items:"] + recent + ["Items bought on more than one day:"] + (repeated or ["- none"]))
