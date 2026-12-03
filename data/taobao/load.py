"""Taobao UserBehavior (Alibaba, Tianchi dataset 649): every view, favourite, cart and buy of ~988k Taobao users, 25 Nov - 3 Dec 2017.
Input: RAW/UserBehavior.csv, no header: user, item, category, behaviour (pv/fav/cart/buy), Unix seconds (download: README.md).
Output: load(cutoff=None) -> {people, history, target, target_orders, events, categories, cutoff, period_days}, the same keys as
open-ecommerce. history has every event before the cutoff with its type and time to the second; target asks: did the person buy
from this category in the period_days days after the cutoff? people["split"]: open or test (fixed by ID, as in open-ecommerce)."""
import hashlib
from pathlib import Path

import pandas as pd

RAW = Path("/mnt/depo1/omega/sim/taobao/raw")      # over 1 GB, so on depo1 (not committed)
CACHE = RAW.parent / "cache" / "events.parquet"     # the CSV parsed once; derived, safe to delete
CUTOFF = "2017-12-02"               # default cutoff; everything before it is history
PERIOD_DAYS = 2                     # target window: 2-3 December
N_CATEGORIES = 20                   # the categories bought by the most distinct people in the history
START, END = pd.Timestamp("2017-11-25"), pd.Timestamp("2017-12-04")  # the documented range; a few rows fall outside it
UTC_OFFSET = pd.Timedelta(hours=8)  # times are shown in China time, where the documented days begin


def events_table():
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    e = pd.read_csv(RAW / "UserBehavior.csv", header=None, names=["person", "item", "category", "event", "time"],
                    dtype={"person": "int32", "item": "int32", "category": "int32", "event": "category", "time": "int64"})
    e["time"] = pd.to_datetime(e["time"], unit="s") + UTC_OFFSET
    e = e[(e["time"] >= START) & (e["time"] < END)].reset_index(drop=True)
    CACHE.parent.mkdir(exist_ok=True)
    e.to_parquet(CACHE)
    return e


def load(cutoff=None):
    cutoff = pd.Timestamp(cutoff or CUTOFF)
    end = cutoff + pd.Timedelta(days=PERIOD_DAYS)
    e = events_table()
    e = e[e["time"] < end]

    # Every user is observed over the whole range; we keep those with at least one event before the cutoff (something to describe).
    before = e["time"] < cutoff
    persons = pd.Series(e.loc[before, "person"].unique()).sort_values().reset_index(drop=True)
    # The split comes from a hash of the person ID, as in open-ecommerce.
    people = pd.DataFrame({"person": persons})
    people["split"] = ["test" if hashlib.md5(str(p).encode()).digest()[0] % 2 else "open" for p in persons]

    history = e[before].sort_values(["person", "time"]).reset_index(drop=True)
    history["date"] = history["time"].dt.normalize()  # the day, as open-ecommerce's history["date"] (predictors read it)
    buys = history[history["event"] == "buy"]
    categories = sorted(buys.groupby("category")["person"].nunique().nlargest(N_CATEGORIES).index)

    window = e[~before & (e["event"] == "buy") & e["person"].isin(persons)]
    buyers = set(zip(window["person"], window["category"]))
    target = pd.MultiIndex.from_product([persons, categories], names=["person", "category"]).to_frame(index=False)
    target["bought"] = [int(pair in buyers) for pair in zip(target["person"], target["category"])]
    # Real orders in the window: one row per person, day and category (all categories), as in open-ecommerce.
    target_orders = (window.assign(date=window["time"].dt.normalize())[["person", "date", "category"]]
                     .drop_duplicates().sort_values(["date", "person", "category"]).reset_index(drop=True))

    # No dated sale falls inside these 9 days (Singles' Day is 11 Nov, Double 12 is 12 Dec), so the calendar is empty.
    events = pd.DataFrame({"date": pd.to_datetime([]), "event": [], "source": []})
    return {"people": people, "history": history, "target": target, "target_orders": target_orders, "events": events,
            "categories": categories, "cutoff": cutoff, "period_days": PERIOD_DAYS}


if __name__ == "__main__":
    for name, value in load().items():
        print(f"\n{name}:", f"{value.shape}\n{value.head(3).to_string()}" if isinstance(value, pd.DataFrame) else value)
