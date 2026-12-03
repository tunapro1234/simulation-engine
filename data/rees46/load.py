"""REES46 "eCommerce behavior data from multi category store" (Open CDP / REES46, on Kaggle by mkechinov): every view, cart
and purchase of a large multi-category online store, October and November 2019 (UTC, to the second).
Input: RAW/<FILE>, with a header: event_time, event_type, product_id, category_id, category_code, brand, price, user_id,
user_session (download: README.md). Output: load(cutoff=None) -> {people, history, target, target_orders, events, categories,
cutoff, period_days, behaviour}: the keys of open-ecommerce plus behaviour. history = the purchases before the cutoff (every
existing predictor and persona reads history rows as purchases); behaviour = every event before the cutoff (view, cart,
purchase; this file has no cart removals) with its time and session. target asks: did the person buy in this category in the period_days
days after the cutoff? people["split"]: open or test."""
import hashlib
from pathlib import Path

import pandas as pd

RAW = Path("/mnt/depo1/omega/sim/rees46/raw")       # 14.8 GB, so on depo1 (not committed)
FILE = "ecommerce-behavior-data-from-multi-category-store_oct-nov_2019.csv"
CACHE = RAW.parent / "cache" / "events.parquet"     # the CSV parsed once; derived, safe to delete
CUTOFF = "2019-11-01"               # default cutoff (omega-main): all of October is history
PERIOD_DAYS = 14                    # target window 1-14 Nov; search trials use the fake cutoff 18 Oct (cutoff - period)
MIN_EVENTS = 10                     # a person needs this many events (any type) before the fake cutoff, and one purchase
SAMPLE = 5_000                      # then a fixed sample of that many people (by ID hash), so runs and prompts stay small
STORE = "this store's website"          # where the LLM question says the purchase happens (open-ecommerce: Amazon.com)
N_CATEGORIES = 20                   # the categories bought by the most distinct people in the history
COLUMNS = ["event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id",
           "user_session"]


def events_table(columns=None, persons=None):
    """Events as person, time, event, item, category, brand, price, session (only `columns`; only `persons` if given).
    category = category_code (e.g. electronics.smartphone), or "id:<category_id>" where the code is missing."""
    import pyarrow.parquet as pq
    if CACHE.exists():  # text as pandas categories (sessions only for chosen people): a few GB, not tens of GB of strings
        where = [("person", "in", list(persons))] if persons is not None else None
        text = [c for c in ["event", "category", "brand"] if columns is None or c in columns]
        return pq.read_table(CACHE, columns=columns, filters=where, read_dictionary=text).to_pandas()
    import pyarrow as pa, pyarrow.csv as csv, pyarrow.compute as pc
    CACHE.parent.mkdir(exist_ok=True)
    types = {"event_time": pa.string(), "event_type": pa.string(), "product_id": pa.int64(), "category_id": pa.int64(),
             "category_code": pa.string(), "brand": pa.string(), "price": pa.float32(), "user_id": pa.int64(),
             "user_session": pa.string()}
    reader = csv.open_csv(RAW / FILE, read_options=csv.ReadOptions(block_size=1 << 26),
                          convert_options=csv.ConvertOptions(include_columns=COLUMNS, column_types=types,
                                                             strings_can_be_null=True))
    with pq.ParquetWriter(CACHE.with_suffix(".tmp"), pa.schema([
            ("person", pa.int64()), ("time", pa.timestamp("s")), ("event", pa.string()), ("item", pa.int64()),
            ("category", pa.string()), ("brand", pa.string()), ("price", pa.float32()), ("session", pa.string())])) as out:
        for b in reader:
            time = pc.strptime(pc.utf8_slice_codeunits(b["event_time"], 0, 19), format="%Y-%m-%dT%H:%M:%S", unit="s")
            code = pc.coalesce(b["category_code"], pc.binary_join_element_wise("id:", pc.cast(b["category_id"], pa.string()), ""))
            out.write_table(pa.table({"person": b["user_id"], "time": time, "event": b["event_type"], "item": b["product_id"],
                                      "category": code, "brand": b["brand"], "price": b["price"], "session": b["user_session"]}))
    CACHE.with_suffix(".tmp").rename(CACHE)
    return events_table(columns, persons)


def load(cutoff=None):
    cutoff = pd.Timestamp(cutoff or CUTOFF)
    end = cutoff + pd.Timedelta(days=PERIOD_DAYS)
    light = events_table(["person", "time", "event", "category"])  # everyone, for choosing people and categories
    # People and categories are chosen from events before the FAKE cutoff (cutoff - period): choosing on "a purchase before the
    # cutoff" forced purchases into the fake window, where trained and calibrated predictors learn (open buy rate there was
    # 0.020 per cell against 0.0065 after the cutoff). Now neither window takes part in the choice.
    before = light["time"] < cutoff - pd.Timedelta(days=PERIOD_DAYS)
    buys_before = light[before & (light["event"] == "purchase")]

    # People: at least MIN_EVENTS events and one purchase before the fake cutoff (most visitors only browse), then SAMPLE of
    # them, chosen by an ID hash (bytes 1-8 of md5; byte 0 decides the split), so the same cutoff always gives the same people.
    counts = light.loc[before, "person"].value_counts()
    eligible = sorted(set(buys_before["person"]) & set(counts.index[counts >= MIN_EVENTS]))
    rank = lambda p: hashlib.md5(str(p).encode()).digest()[1:9]
    persons = pd.Series(sorted(sorted(eligible, key=rank)[:SAMPLE]))
    # The split comes from a hash of the person ID, as in open-ecommerce. IDs leave the loader as str, like open-ecommerce's,
    # so no other layer has to care (omega-main, 3 Dec); the hash is of str(ID) either way, so the people do not change.
    people = pd.DataFrame({"person": persons.astype(str)})
    people["split"] = ["test" if hashlib.md5(str(p).encode()).digest()[0] % 2 else "open" for p in persons]
    # Only categories with a code (e.g. electronics.smartphone) are scored: a bare "id:..." means nothing in a prompt.
    named = buys_before[~buys_before["category"].astype(str).str.startswith("id:")]
    categories = sorted(named.groupby("category", observed=True)["person"].nunique().nlargest(N_CATEGORIES).index)
    del light, before, buys_before

    e = events_table(persons=persons)  # every column, session included, for the chosen people only
    e["person"] = e["person"].astype(str)
    e = e[e["time"] < end]
    before = e["time"] < cutoff
    behaviour = e[before].sort_values(["person", "time"]).reset_index(drop=True)
    behaviour["date"] = behaviour["time"].dt.normalize()  # the day, as open-ecommerce's history["date"] (predictors read it)
    behaviour["category"] = behaviour["category"].astype(str)
    history = behaviour[behaviour["event"] == "purchase"].drop(columns=["event"]).reset_index(drop=True)
    window = e[~before & (e["event"] == "purchase")]
    target = pd.MultiIndex.from_product([people["person"], categories], names=["person", "category"]).to_frame(index=False)
    bought = window[window["category"].isin(categories)][["person", "category"]].drop_duplicates().astype({"category": str})
    target = target.merge(bought.assign(bought=1), on=["person", "category"], how="left").fillna({"bought": 0})
    target["bought"] = target["bought"].astype(int)
    # Real orders in the window: one row per person, day and category (all categories), as in open-ecommerce.
    target_orders = (window.assign(date=window["time"].dt.normalize(), category=window["category"].astype(str))
                     [["person", "date", "category"]].drop_duplicates().sort_values(["date", "person", "category"])
                     .reset_index(drop=True))

    # Black Friday (29 Nov 2019, the day after US Thanksgiving) is outside the default window. The store's country is not
    # documented, so it is listed as a calendar fact, not as a known sale of this store.
    events = pd.DataFrame({"date": pd.to_datetime(["2019-11-29"]), "event": ["Black Friday"],
                           "source": ["calendar: the day after US Thanksgiving, 28 Nov 2019"]})
    return {"people": people, "history": history, "target": target, "target_orders": target_orders, "events": events,
            "categories": categories, "cutoff": cutoff, "period_days": PERIOD_DAYS, "behaviour": behaviour,
            "store": STORE, "publish_rows": False}  # CONTRACT "Raw rows off the repo and site": research use only


if __name__ == "__main__":
    for name, value in load().items():
        print(f"\n{name}:", f"{value.shape}\n{value.head(3).to_string()}" if isinstance(value, pd.DataFrame) else value)
