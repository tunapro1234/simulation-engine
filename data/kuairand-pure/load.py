"""KuaiRand-Pure (Kuaishou short-video app, Gao et al., CIKM 2022, https://kuairand.com/): every exposure of a video to 27,285
users, 8 Apr - 8 May 2022, with what they did (click, like, follow, comment, forward = share, hate) and how long they played it.
In 0.37% of feeds the app swapped the recommended video for one drawn at random from a pool of 7,583 videos (is_rand = 1);
those random exposures, 22 Apr - 8 May, are the scored rows: the recommender did not choose them.
Input: the three logs of the archive, read as CSV with pandas only (untrusted download: no code from it runs here).
Output: load(cutoff=None) -> people (person, split), history (every exposure before the cutoff), target (random exposures in
the period_days after the cutoff), videos, events (empty), categories (none), cutoff, period_days, publish_rows=False.
Times are Beijing time (UTC+8), the day the archive's own `date` column uses. Card: README.md."""
import hashlib
from pathlib import Path

import pandas as pd

RAW = Path("/mnt/depo1/omega/research-datasets/kuairand-pure/KuaiRand-Pure/data")  # untrusted, read-only (omega-main, 3 Dec)
LOGS = ["log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv", "log_random_4_22_to_5_08_pure.csv"]
CUTOFF = "2022-05-01"   # omega-talp decision 3 Dec: scored window 1-8 May; fake cutoff 23 Apr (cutoff - period) for fitting on open people
PERIOD_DAYS = 8
FLAGS = {"is_click": "click", "is_like": "like", "is_follow": "follow", "is_comment": "comment", "is_forward": "share",
         "is_hate": "hate", "long_view": "long_view"}


def exposures() -> pd.DataFrame:
    """All three logs as one table: person (str), video, time (Beijing), date, duration_ms, play_time_ms, watch_ratio, is_rand,
    tab and the 0/1 flags. Exact duplicate rows are dropped; a row without a duration takes the video's from the video table."""
    cols = ["user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "is_rand", "tab", *FLAGS]
    t = pd.concat([pd.read_csv(RAW / f, usecols=cols) for f in LOGS], ignore_index=True).drop_duplicates()
    t = t.rename(columns={"user_id": "person", "video_id": "video", **FLAGS})
    t["time"] = pd.to_datetime(t.pop("time_ms"), unit="ms") + pd.Timedelta(hours=8)
    t["date"] = t["time"].dt.normalize()
    length = videos().set_index("video")["duration_ms"]
    missing = t["duration_ms"].isna() | (t["duration_ms"] <= 0)
    t.loc[missing, "duration_ms"] = t.loc[missing, "video"].map(length)
    t["watch_ratio"] = t["play_time_ms"] / t["duration_ms"].where(t["duration_ms"] > 0)
    t["person"] = t["person"].astype(str)
    order = ["person", "video", "time", "date", "duration_ms", "play_time_ms", "watch_ratio", "is_rand", "tab", *FLAGS.values()]
    return t[order].sort_values(["person", "time"]).reset_index(drop=True)


def videos() -> pd.DataFrame:
    """video, author, type (NORMAL / AD), duration_ms, tag (the archive's tag ids). The archive's per-video statistics are
    left out: they are daily averages over a month the page does not name, so they may include the scored window."""
    v = pd.read_csv(RAW / "video_features_basic_pure.csv", usecols=["video_id", "author_id", "video_type", "video_duration", "tag"])
    return v.rename(columns={"video_id": "video", "author_id": "author", "video_type": "type", "video_duration": "duration_ms"})


def load(cutoff=None):
    cutoff = pd.Timestamp(cutoff or CUTOFF)
    end = cutoff + pd.Timedelta(days=PERIOD_DAYS)
    rows = exposures()
    persons = pd.read_csv(RAW / "user_features_pure.csv", usecols=["user_id"])["user_id"]
    # Everyone is kept; the split is the md5 rule of open-ecommerce and rees46 (byte 0 of md5(str(ID)), odd = test).
    people = pd.DataFrame({"person": sorted(persons.astype(str))})
    people["split"] = ["test" if hashlib.md5(p.encode()).digest()[0] % 2 else "open" for p in people["person"]]
    history = rows[rows["time"] < cutoff].reset_index(drop=True)
    window = rows[(rows["time"] >= cutoff) & (rows["time"] < end)]
    target = window[window["is_rand"] == 1].reset_index(drop=True)  # watch_ratio is NaN where no length is known
    return {"people": people, "history": history, "target": target, "videos": videos(),
            "events": pd.DataFrame({"date": pd.to_datetime([]), "event": [], "source": []}), "categories": [],
            "cutoff": cutoff, "period_days": PERIOD_DAYS, "publish_rows": False}  # until the licence is checked: counts only


if __name__ == "__main__":
    for name, value in load().items():
        print(f"{name}:", value.shape if isinstance(value, pd.DataFrame) else value)
