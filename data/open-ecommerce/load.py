"""Open E-Commerce 1.0 (Berke et al. 2024): 2018-2022 purchases and survey of 5,027 US Amazon customers.
Input: ham/amazon-purchases.csv and ham/survey.csv (download: README.md).
Output: load(cutoff=None) -> {people, history, target, target_orders, events, categories, cutoff, period_days}. people["split"]: open or test (fixed by ID). Question: did the person buy from this category in the 84 days after the cutoff?
"""
import hashlib
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parent / "ham"
CUTOFF = "2022-07-01"               # default cutoff; everything before it is history
PERIOD_DAYS = 84                    # target window: 12 weeks after the cutoff
N_CATEGORIES = 20                   # the categories bought by the most distinct people in the history

PURCHASE_COLUMNS = {"Survey ResponseID": "person", "Order Date": "date", "Category": "category", "Title": "title",
                    "Purchase Price Per Unit": "price", "Quantity": "quantity"}

# Dated real events (from the calendar, not the data; sources checked on 2 Dec 2026). Those after the cutoff were announced in advance.
CNBC, PRESS = "https://www.cnbc.com/", "https://press.aboutamazon.com/"
BLACK_FRIDAY = "Thanksgiving (4th Thursday of November, 5 U.S.C. 6103) + 1 day"
EVENTS = [
    ("2018-07-16", "Amazon Prime Day (36 hours)", CNBC + "2018/06/26/amazon-prime-day-kick-off-july-16.html"),
    ("2019-07-15", "Amazon Prime Day (2 days)", PRESS + "2019/6/alexa-when-is-prime-day-july-15-16-will-be-a-two-day-parade-of-epic-deals"),
    ("2020-03-13", "COVID-19: US national emergency declared (Proclamation 9994)",
     "https://www.federalregister.gov/documents/2020/03/18/2020-05794"),
    ("2020-10-13", "Amazon Prime Day (2 days, moved to October because of the pandemic)", CNBC + "2020/09/28/amazon-prime-day-is-october-13-and-14.html"),
    ("2021-06-21", "Amazon Prime Day (2 days)", PRESS + "2021/6/prime-day-arrives-on-june-21-22-two-days-of-epic-savings-on-more-than-2-million-deals-globally"),
    ("2022-07-12", "Amazon Prime Day (2 days)", CNBC + "2022/06/16/amazon-prime-day-2022-runs-july-12-and-13.html"),
    ("2022-10-11", "Prime Early Access Sale (2 days, second Prime sale)",
     "https://techcrunch.com/2022/09/26/amazon-is-holding-a-prime-early-access-sale-on-october-11-and-12/"),
] + [(d, "Black Friday", BLACK_FRIDAY) for d in ["2018-11-23", "2019-11-29", "2020-11-27", "2021-11-26", "2022-11-25"]]


def load(cutoff=None):
    cutoff = pd.Timestamp(cutoff or CUTOFF)
    purchases = pd.read_csv(RAW / "amazon-purchases.csv", usecols=list(PURCHASE_COLUMNS), parse_dates=["Order Date"]).rename(columns=PURCHASE_COLUMNS)
    purchases = purchases.dropna(subset=["category"])  # 5% of rows have no category
    end = cutoff + pd.Timedelta(days=PERIOD_DAYS)

    # Fully observed people: exported their data after the window ended (last purchase on or after the end)
    # and have at least one purchase before the cutoff. Otherwise "did not buy" and "data cut off" look the same.
    last, first = purchases.groupby("person")["date"].max(), purchases.groupby("person")["date"].min()
    complete = last.index[(last >= end) & (first < cutoff)]
    purchases = purchases[purchases["person"].isin(complete)]

    # Survey columns keep their raw names (Q-demos-age ...); the survey was filled in after the cutoff, in late 2022.
    people = pd.read_csv(RAW / "survey.csv").rename(columns={"Survey ResponseID": "person"})
    people = people[people["person"].isin(complete)].sort_values("person").reset_index(drop=True)
    # The split comes from a hash of the person ID: the same person stays in the same split if the cutoff or the people change.
    people["split"] = ["test" if hashlib.md5(p.encode()).digest()[0] % 2 else "open" for p in people["person"]]

    history = purchases[purchases["date"] < cutoff].sort_values(["person", "date"]).reset_index(drop=True)
    categories = sorted(history.groupby("category")["person"].nunique().nlargest(N_CATEGORIES).index)

    window = purchases[(purchases["date"] >= cutoff) & (purchases["date"] < end)]
    buyers = set(zip(window["person"], window["category"]))
    target = pd.MultiIndex.from_product([people["person"], categories], names=["person", "category"]).to_frame(index=False)
    target["bought"] = [int(pair in buyers) for pair in zip(target["person"], target["category"])]
    # Real orders in the window, for weekly totals. No order id: one row per person, day and category (all categories).
    target_orders = window[["person", "date", "category"]].drop_duplicates().sort_values(["date", "person", "category"]).reset_index(drop=True)

    events = pd.DataFrame(EVENTS, columns=["date", "event", "source"]).sort_values("date").reset_index(drop=True)
    events["date"] = pd.to_datetime(events["date"])
    return {"people": people, "history": history, "target": target, "target_orders": target_orders, "events": events,
            "categories": categories, "cutoff": cutoff, "period_days": PERIOD_DAYS}


if __name__ == "__main__":
    for name, value in load().items():
        print(f"\n{name}:", f"{value.shape}\n{value.head(3).to_string()}" if isinstance(value, pd.DataFrame) else value)
