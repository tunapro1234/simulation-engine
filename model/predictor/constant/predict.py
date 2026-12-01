"""Constant predictor: gives everyone the same probability in every category.
Input: data (the load() dict; reads only people, history, categories, cutoff, period_days), write_persona (unused).
Output: person × category grid, columns: person, category, probability.
The number is the share of person × category cells with "at least one purchase" in the last period_days days before the cutoff (a window as long as the target period).
If people has a `split` column, the rate is measured on `open` people only (test people are not used for tuning); the prediction goes to everyone."""
import pandas as pd


def predict(data, write_persona=None) -> pd.DataFrame:
    p, history, categories = data["people"], data["history"], data["categories"]
    people = p["person"]
    open_people = p.loc[p["split"] == "open", "person"] if "split" in p else people
    recent = history[history["date"] >= data["cutoff"] - pd.Timedelta(days=data["period_days"])]
    recent = recent[recent["category"].isin(categories) & recent["person"].isin(open_people)]
    bought_cells = recent[["person", "category"]].drop_duplicates().shape[0]
    rate = bought_cells / (len(open_people) * len(categories))
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    return grid.to_frame(index=False).assign(probability=rate)
