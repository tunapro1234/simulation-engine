"""History summary persona: summarises the person's Amazon purchases before the cutoff in a few lines (in English).
Input: person (unused), history (that person's purchases; columns category, date, price, and quantity if present).
Output: how many purchases, over what span, how many a month, total spend, most bought categories and the latest purchases."""

TOP_N = 8     # how many categories are counted
RECENT_N = 5  # how many recent purchases are written


def write(person, history) -> str:
    if len(history) == 0:
        return "Amazon purchase history: no purchases on record."
    h = history.sort_values("date")
    first, last = h["date"].iloc[0], h["date"].iloc[-1]
    months = max((last - first).days / 30.4, 1)
    spend = (h["price"] * h.get("quantity", 1)).sum()
    counts = h["category"].value_counts().head(TOP_N)
    recent = h.tail(RECENT_N).iloc[::-1]
    return "\n".join([
        "Amazon purchase history:",
        f"- {len(h)} purchases on {h['date'].dt.date.nunique()} different days from {first:%Y-%m-%d} to {last:%Y-%m-%d}"
        f" (about {len(h) / months:.1f} purchases a month)",
        f"- total spend ${spend:,.0f}, median item price ${h['price'].median():.2f}",
        "- most bought categories: " + ", ".join(f"{c} ({n})" for c, n in counts.items()),
        "- most recent purchases: " + "; ".join(
            f"{r.date:%Y-%m-%d} {r.category} ${r.price:.2f}" for r in recent.itertuples()),
    ])
