"""World model: applies business constraints to people's wishes (demand); no LLM, all arithmetic.
Input: demand (person, category, probability), constraints (a dict; if empty the demand comes back unchanged), data (needed by
constraints computed from the history: season). Output: the same table, probability = probability of a purchase that really happens.
The season factor may raise a probability (capped at 1); every other constraint shrinks it by a factor in [0,1].
Order (CONSTRAINTS order): season -> price floor -> budget -> stock -> shipping -> returns (first the person wants, then the seller
delivers, last it is sent back). The time side (season factor, Prime Day, weekly order forecast) is season.py.
constraints_from_data(data) gives only the parameters that really come from the history; everything else is openly an assumption."""
import pandas as pd
from model.world.season import season_factor

# Table shown on the site: constraint | what it does | where the parameter comes from | simplification | testable with the data
CONSTRAINTS = {
    "season": {
        "what": "All probabilities are multiplied by the change in buyers seen at the same calendar date in earlier years (capped at 1).",
        "parameter": "season \"all_years\": FROM DATA (mean over earlier years of buyers in the period after / before that date).",
        "simplification": "One factor for every category and person; years differ (2020 pandemic, Prime Day moving between June and October).",
        "testable": "Yes: category buyer shares (share_error)."},
    "events": {
        "what": "Prime Day adds orders to its week in the weekly order forecast (season.weekly); the 84-day yes/no table is unchanged.",
        "parameter": "events \"prime_day\": dates FROM THE CALENDAR (data events), lift FROM DATA (earlier Prime Day weeks).",
        "simplification": "One lift for every Prime Day; only Prime Day so far.",
        "testable": "Yes: weekly order totals (weekly_error)."},
    "price_floor": {
        "what": "If the category's floor price is above its mean unit price, the probability drops by price/floor.",
        "parameter": "price_floor {category: $}: ASSUMPTION (scenario). category_price: FROM DATA (mean unit price).",
        "simplification": "Unit elasticity: the person sets aside the same money for the category; the category counts as having one price.",
        "testable": "No: the data has no floor price policy, only prices."},
    "budget": {
        "what": "If the person's expected spend exceeds their budget, all their probabilities shrink by the same ratio.",
        "parameter": "budget {person: $} and category_spend {category: $}: FROM DATA (mean over past windows of the period length).",
        "simplification": "Budget proxy = past mean spend; income/credit unknown; a person with no known budget is unconstrained.",
        "testable": "Partly: we can check whether applying it improves the score (without seeing the target)."},
    "stock": {
        "what": "If the expected number of buyers in a category exceeds stock, everyone's probability in that category shrinks by the same ratio.",
        "parameter": "stock {category: units}: ASSUMPTION; no constraint if not given.",
        "simplification": "Who comes first is unknown; one unit per buyer.",
        "testable": "No: the data has no stock records."},
    "shipping": {
        "what": "If total expected deliveries in the period exceed capacity, everyone's probability shrinks by the same ratio.",
        "parameter": "shipping (one number, deliveries): ASSUMPTION; no constraint if not given.",
        "simplification": "One parcel per person × category; capacity is a period total, not per day or per state.",
        "testable": "No: the data has no capacity or delivery times."},
    "returns": {
        "what": "Net purchase = purchase × (1 - return rate); the probability drops by the return rate.",
        "parameter": "returns {category: rate 0-1}: ASSUMPTION; no constraint if not given.",
        "simplification": "One purchase per cell is assumed (with several purchases, 'at least one is kept' would be more likely).",
        "testable": "No: the data is an order history with no return records; the target is gross purchases. Keep it off when scoring."},
}


def constraints_from_data(data) -> dict:
    """What comes from the history: mean unit price per category, category spend per buyer over one period (period_days), person budget."""
    days, h = data["period_days"], data["history"][data["history"]["category"].isin(data["categories"])]
    h = h.assign(amount=h["price"] * h.get("quantity", 1), window=(h["date"] - h["date"].min()).dt.days // days)
    cell = h.groupby(["person", "category", "window"])["amount"].sum()  # one person's spend in a category in one window
    n_windows = (h["date"].max() - h["date"].min()).days / days
    return {"category_price": h.groupby("category")["price"].mean().round(2).to_dict(),
            "category_spend": cell.groupby("category").mean().round(2).to_dict(),
            "budget": (h.groupby("person")["amount"].sum() / max(n_windows, 1)).round(2).to_dict()}


def apply(demand: pd.DataFrame, constraints: dict, data=None) -> pd.DataFrame:
    result = demand.copy()
    category, p = result["category"], "probability"

    if constraints.get("season") == "all_years":  # 0. season: may raise a probability, capped at 1
        result[p] = (result[p] * season_factor(data, "buyers")).clip(upper=1)

    for cat, floor in constraints.get("price_floor", {}).items():  # 1. price floor
        price = constraints["category_price"][cat]
        if floor > price:
            result.loc[category == cat, p] *= price / floor

    if "budget" in constraints:  # 2. budget: expected spend = sum(probability × category spend)
        spend = (category.map(constraints["category_spend"]).fillna(0) * result[p]).groupby(result["person"]).transform("sum")
        result[p] *= (result["person"].map(constraints["budget"]) / spend).clip(upper=1).fillna(1)

    for cat, units in constraints.get("stock", {}).items():  # 3. stock
        expected = result.loc[category == cat, p].sum()
        if expected > units:
            result.loc[category == cat, p] *= max(units, 0) / expected

    if "shipping" in constraints and result[p].sum() > constraints["shipping"]:  # 4. shipping capacity
        result[p] *= max(constraints["shipping"], 0) / result[p].sum()

    for cat, rate in constraints.get("returns", {}).items():  # 5. returns: net purchase
        result.loc[category == cat, p] *= 1 - min(max(rate, 0), 1)
    return result
