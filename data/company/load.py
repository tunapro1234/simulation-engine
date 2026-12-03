"""One loader for every dataset mapped onto the company schema (data/COMPANY-SCHEMA.md, step 1, 3 Dec).
A dataset is a folder data/company/<name>/ with settings.json: where its events table is (CSV or Parquet), how its columns
map onto the schema names, which people are scored (who), how the categories are chosen, the calendar, store wording and
publish_rows (default false). load(name, cutoff=None) returns what today's loaders return: people, history, target,
target_orders, events, categories, cutoff, period_days; behaviour when the table has an event column; store and
publish_rows. Event labels are those the personas read: purchase, view, cart.
Not wired into run.py or datasets.json yet; data/company/check.py shows it reproduces data/open-ecommerce and data/rees46."""
import hashlib, importlib, json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BUY = "purchase"                      # the event label personas and predictors read
TEXT = ["event", "category", "brand"]  # read from Parquet as dictionaries: a few GB, not tens, for 100 M rows


def settings(name) -> dict:
    return json.loads((HERE / name / "settings.json").read_text())


def where(p) -> Path:
    return Path(p) if Path(p).is_absolute() else ROOT / p


def read(s, columns=None, persons=None) -> pd.DataFrame:
    """The events table in schema names: only `columns` (schema names) and only `persons`, if given."""
    src = {v: k for k, v in s["columns"].items()}
    if s["format"] == "parquet":
        import pyarrow.parquet as pq
        cols = [src[c] for c in columns] if columns else None
        rows = [(src["person"], "in", list(persons))] if persons is not None else None
        text = [src[c] for c in TEXT if c in src and (columns is None or c in columns)]
        t = pq.read_table(where(s["source"]), columns=cols, filters=rows, read_dictionary=text).to_pandas()
        t = t.rename(columns=s["columns"])
    else:  # a CSV is read whole (open-ecommerce: 1.8 M rows)
        t = pd.read_csv(where(s["source"]), usecols=list(s["columns"]), parse_dates=[src[s["time"]]]).rename(columns=s["columns"])
    return t.dropna(subset=["category"]) if t["category"].isna().any() else t  # a row without a category says nothing


def chosen(s, light, buys, cutoff, fake, end) -> pd.Series:
    """The scored people, in their source type. observed: the export covers the whole window (last buy on or after its end,
    first before the cutoff). active: at least min_events events and one buy before the fake cutoff, then a fixed sample by
    ID hash (bytes 1-8 of md5; byte 0 decides the split), so the same cutoff always gives the same people."""
    t, rule = s["time"], s["who"]
    if rule["rule"] == "observed":
        last, first = buys.groupby("person")[t].max(), buys.groupby("person")[t].min()
        return pd.Series(last.index[(last >= end) & (first < cutoff)])
    counts = light.loc[light[t] < fake, "person"].value_counts()
    eligible = sorted(set(buys.loc[buys[t] < fake, "person"]) & set(counts.index[counts >= rule["min_events"]]))
    rank = lambda p: hashlib.md5(str(p).encode()).digest()[1:9]
    return pd.Series(sorted(sorted(eligible, key=rank)[:rule["sample"]]))


def calendar(s) -> pd.DataFrame:
    rows = s.get("calendar", [])
    if isinstance(rows, str):  # "module:NAME", a list kept in a loader (open-ecommerce's dated events)
        module, name = rows.split(":")
        rows = getattr(importlib.import_module(module), name)
    events = pd.DataFrame(rows, columns=["date", "event", "source"]).sort_values("date").reset_index(drop=True)
    events["date"] = pd.to_datetime(events["date"])
    return events


def load(name, cutoff=None):
    s = settings(name)
    t, browse, parquet = s["time"], "event" in s["columns"].values(), s["format"] == "parquet"
    cutoff = pd.Timestamp(cutoff or s["cutoff"])
    days = pd.Timedelta(days=s["period_days"])
    fake, end = cutoff - days, cutoff + days

    # 1-2. Everyone's events (light columns from Parquet), the scored people, their split by ID hash.
    light = read(s, [c for c in ["person", t, "event", "category"] if c in s["columns"].values()] if parquet else None)
    buys = light[light["event"] == BUY] if browse else light
    persons = chosen(s, light, buys, cutoff, fake, end)
    if "people" in s:  # a people table (open-ecommerce: the survey), its rows for the scored people
        p = pd.read_csv(where(s["people"]["source"])).rename(columns=s["people"]["columns"])
        people = p[p["person"].isin(persons)].sort_values("person").reset_index(drop=True)
    else:
        people = pd.DataFrame({"person": persons.astype(str)})
    people["split"] = ["test" if hashlib.md5(str(x).encode()).digest()[0] % 2 else "open" for x in people["person"]]

    # 3. Categories: bought by the most distinct people before the (fake) cutoff, among the scored people or everyone.
    c = s["categories"]
    pool = buys[buys[t] < (cutoff if c["before"] == "cutoff" else fake)]
    pool = pool[pool["person"].isin(persons)] if c["among"] == "chosen" else pool
    if s.get("unscored_prefix"):  # REES46 "id:<number>": a category without a name means nothing in a prompt
        pool = pool[~pool["category"].astype(str).str.startswith(s["unscored_prefix"])]
    categories = sorted(pool.groupby("category", observed=True)["person"].nunique().nlargest(s.get("n_categories", 20)).index)
    del light, buys, pool

    # 4. History (buys before the cutoff) and, with an event column, behaviour (every event before it).
    rows = read(s, persons=persons) if parquet else read(s)
    rows = rows[rows["person"].isin(persons)]
    rows = rows.assign(person=rows["person"].astype(str))
    rows = rows[rows[t] < end]
    before = rows[t] < cutoff
    out = {}
    if browse:
        behaviour = rows[before].sort_values(["person", t]).reset_index(drop=True)
        behaviour["date"] = behaviour[t].dt.normalize()  # the day: every predictor reads history["date"]
        behaviour["category"] = behaviour["category"].astype(str)
        history = behaviour[behaviour["event"] == BUY].drop(columns=["event"]).reset_index(drop=True)
        window, out["behaviour"] = rows[~before & (rows["event"] == BUY)], behaviour
    else:
        history, window = rows[before].sort_values(["person", t]).reset_index(drop=True), rows[~before]

    # 5. Target: did the person buy in the category in the window? target_orders: one row per person, day and category.
    target = pd.MultiIndex.from_product([people["person"], categories], names=["person", "category"]).to_frame(index=False)
    bought = window[window["category"].isin(categories)][["person", "category"]].drop_duplicates().astype({"category": str})
    target = target.merge(bought.assign(bought=1), on=["person", "category"], how="left").fillna({"bought": 0})
    target["bought"] = target["bought"].astype(int)
    target_orders = (window.assign(date=window[t].dt.normalize(), category=window["category"].astype(str))
                     [["person", "date", "category"]].drop_duplicates().sort_values(["date", "person", "category"])
                     .reset_index(drop=True))
    out.update(people=people, history=history, target=target, target_orders=target_orders, events=calendar(s),
               categories=categories, cutoff=cutoff, period_days=s["period_days"], publish_rows=s.get("publish_rows", False))
    if "store" in s:
        out["store"] = s["store"]
    return out
