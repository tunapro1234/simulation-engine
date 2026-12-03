"""KuaiRec 2.0 (Kuaishou short-video app, Gao et al., CIKM 2022, https://kuairec.com/): how long users watched short videos,
5 Jul - 5 Sep 2020 (Beijing time). The small matrix is fully observed: 1,411 users each watched almost all of the same 3,327
videos (99.6% of the cells), so what a person watches there was not chosen for them by the recommender; those rows are the
scored set. The big matrix (7,176 users, 10,728 videos, 16% dense) is the ordinary feed; for the 1,411 it holds other videos.
Input: small_matrix.csv, and big_matrix.csv read from inside KuaiRec.zip (it is not unpacked). CSV with pandas only (untrusted
download: no code from it runs here). No share flag exists in KuaiRec.
Output: load(cutoff=None) -> people (the 1,411, split), history (their small- and big-matrix views before the cutoff, is_rand =
1 for small-matrix rows), target (small-matrix views in the period_days after the cutoff), videos (category names, no captions),
events (empty), categories (none scored), cutoff, period_days, publish_rows=False. Card: README.md."""
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

RAW = Path("/mnt/depo1/omega/research-datasets/kuairec")  # untrusted, read-only (omega-main, 3 Dec)
SMALL = RAW / "KuaiRec 2.0" / "data" / "small_matrix.csv"
ZIP, BIG = RAW / "KuaiRec.zip", "KuaiRec 2.0/data/big_matrix.csv"
CATEGORIES = RAW / "KuaiRec 2.0" / "data" / "kuairec_caption_category.csv"
CUTOFF = "2020-08-22"   # omega-talp decision 3 Dec: scored window 22 Aug - 5 Sep; fake cutoff 7 Aug (cutoff - period) for fitting on open people
PERIOD_DAYS = 15
COLUMNS = ["user_id", "video_id", "play_duration", "video_duration", "timestamp", "watch_ratio"]


def views() -> pd.DataFrame:
    """Both matrices as one table: person (str), video, time (Beijing), date, duration_ms, play_time_ms, watch_ratio, is_rand
    (1 = small matrix). Exact duplicate rows and small-matrix rows without a time (3.9%) are dropped."""
    small = pd.read_csv(SMALL, usecols=COLUMNS).assign(is_rand=1)
    with zipfile.ZipFile(ZIP) as z, z.open(BIG) as f:
        big = pd.read_csv(f, usecols=COLUMNS).assign(is_rand=0)
    big = big[big["user_id"].isin(set(small["user_id"]))]  # only the scored people's feed
    t = pd.concat([small, big], ignore_index=True).dropna(subset=["timestamp"]).drop_duplicates()
    t = t.rename(columns={"user_id": "person", "video_id": "video", "video_duration": "duration_ms", "play_duration": "play_time_ms"})
    t["time"] = pd.to_datetime(t.pop("timestamp"), unit="s") + pd.Timedelta(hours=8)
    t["date"] = t["time"].dt.normalize()
    t["person"] = t["person"].astype(str)
    order = ["person", "video", "time", "date", "duration_ms", "play_time_ms", "watch_ratio", "is_rand"]
    return t[order].sort_values(["person", "time"]).reset_index(drop=True)


def videos() -> pd.DataFrame:
    """video and its category names at three levels (Chinese, from the archive). Captions, cover text and topic tags are not
    read: they never go on the site, and a persona that wants them reads that file itself."""
    cols = ["video_id", "first_level_category_name", "second_level_category_name", "third_level_category_name"]
    v = pd.read_csv(CATEGORIES, usecols=cols)
    return v.rename(columns={"video_id": "video", "first_level_category_name": "category_1",
                             "second_level_category_name": "category_2", "third_level_category_name": "category_3"})


def load(cutoff=None):
    cutoff = pd.Timestamp(cutoff or CUTOFF)
    end = cutoff + pd.Timedelta(days=PERIOD_DAYS)
    rows = views()
    people = pd.DataFrame({"person": sorted(rows["person"].unique())})
    people["split"] = ["test" if hashlib.md5(p.encode()).digest()[0] % 2 else "open" for p in people["person"]]
    history = rows[rows["time"] < cutoff].reset_index(drop=True)
    window = rows[(rows["time"] >= cutoff) & (rows["time"] < end)]
    target = window[window["is_rand"] == 1].reset_index(drop=True)
    return {"people": people, "history": history, "target": target, "videos": videos(),
            "events": pd.DataFrame({"date": pd.to_datetime([]), "event": [], "source": []}), "categories": [],
            "cutoff": cutoff, "period_days": PERIOD_DAYS, "publish_rows": False}  # until the licence is checked: counts only


if __name__ == "__main__":
    for name, value in load().items():
        print(f"{name}:", value.shape if isinstance(value, pd.DataFrame) else value)
