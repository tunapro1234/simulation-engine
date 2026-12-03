# KuaiRand-Pure

Every time the Kuaishou short-video app showed one of 7,583 videos to one of 27,285 users, 9 Apr - 8 May 2022, with what the user did (click, like, follow, comment, forward = share, hate) and how long they played it. In 0.37% of feeds the app replaced the recommended video with one drawn at random from the pool (`is_rand = 1`); the archive keeps all of those random exposures for these users, 22 Apr - 8 May. Gao et al., "KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos", CIKM 2022, https://arxiv.org/abs/2208.08696; page https://kuairand.com/ (opened 3 Dec 2026).

## The question (retention plane)

How much of a randomly shown video does this person watch (`watch_ratio` = play time / video length)? The recommender did not choose these videos, so the answer is about the person and the video, not about the feed. Share (`share` = the archive's `is_forward`) is in the same rows but rare: a pilot question only.

## Numbers

| | |
|---|---|
| Rows (three logs, after 23,464 exact duplicate rows) | 2,599,204 exposures; 1,186,049 random |
| Users / videos | 27,285 / 7,583 (every user has random rows) |
| Time | 9 Apr - 8 May 2022, Beijing time (the archive's `date` is the Beijing day for 99.2% of rows) |
| Per user, median (p10 / p90) | exposures 72 (26 / 188); active days 18 (9 / 25); shares 0 (0 / 0) |
| Shares | 1,776 in all rows, by 1,323 users; **402 in the 1,186,049 random rows** (confirms omega-main's count; 10 of the 1,186,059 raw random rows were exact duplicates, none a share) |
| Random rows per day | about 47,000 on 23-30 Apr, about 100,000 on 2-8 May |
| Watch ratio, random rows (p10 / median / p90) | 0.007 / 0.037 / 0.54; above 1 in 3.5% (play time longer than the video: replays, not verified) |
| Rows without a video length | 65,779 (36,920 random), 239 videos with no length in the video table either: no watch ratio, not scored |

## Split (omega-talp decision, 3 Dec; statistics from training days only)

- **Cutoff 1 May 2022 00:00 Beijing time, period 8 days** (1-8 May). Target: every random exposure in the window, 784,995 rows, 261 shares. Test people: 385,961 rows, 13,316 people, 132 shares; 373,970 of those rows have a video length (retention scores those, sharing all).
- **Fake cutoff 23 Apr** (cutoff - period) for fitting and trials: random exposures of **open** people, 23-30 Apr: 189,833 rows (183,863 with a length), 11,380 people, 79 shares.
- **People:** open / test by byte 0 of md5(user ID), as open-ecommerce and rees46: 13,650 open, 13,635 test.
- Anything learned (per-video means, length bins, calibrators) comes from rows before the cutoff, and for trials from rows before the fake cutoff. Videos are shared between open and test people; that is allowed only from training days.
- Not used: cutoff 22 Apr (the start of the random log) leaves no random rows before it, so no fake cutoff one period earlier.

## What is in it

- Every exposure in the feed (standard logs) and every random one, to the millisecond, with play time, video length, the tab it was shown in and seven 0/1 reactions.
- Per video: author, type (normal or ad), length, tag ids. Per user: activity level, follower and friend counts, register days and anonymous one-hot features (not loaded).

## What is not in it

- Video content. Captions and categories exist in a separate download that we have only in part (first 4 MB); the loader does not read them, and **captions never go on the site**.
- Who the users are beyond anonymous app features.

## Watch out

- **Shares are rare:** 402 in 1.19 M random rows (about 1 in 3,000), 132 among test people in the window. Too few for anything but a pilot.
- **The scored window is busier:** random rows per day more than double from 2 May. A predictor fitted on 23-30 Apr sees a different mix of days.
- **The archive's per-video statistics** (`video_features_statistic_pure.csv`) are daily averages "over one month" that the page does not name; they may include the scored window, so the loader leaves them out.
- **Licence:** CC BY-SA 4.0 (the LICENSE file in the archive and the badge on kuairand.com). `publish_rows` is False until the licence is checked; the site shows derived counts only, never rows or user IDs.

---

## Technical

`load(cutoff=None)` returns:
- `people` (person as str, split);
- `history`: every exposure before the cutoff, all people: person, video, time (Beijing, naive), date, duration_ms, play_time_ms, watch_ratio, is_rand, tab, click, like, follow, comment, share, hate, long_view. Code that fits at the fake cutoff cuts it itself (its scored rows are `is_rand == 1` in the last period);
- `target`: every random exposure in the `period_days` after the cutoff, same columns; watch_ratio is NaN where no length is known (all people; run.py scores test people);
- `videos` (video, author, type, duration_ms, tag), `events` (empty), `categories` (empty), `cutoff`, `period_days` = 8, `publish_rows` = False.

A row without a length takes the video's length from the video table when it has one. Input: `/mnt/depo1/omega/research-datasets/kuairand-pure/KuaiRand-Pure/data/` (untrusted download, read-only: CSV through pandas, nothing from the archive is run; the archive's `load_data_pure.py` is not used). A load takes about 5 seconds.
