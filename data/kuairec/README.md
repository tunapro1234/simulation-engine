# KuaiRec 2.0

How long users of the Kuaishou short-video app watched short videos, 5 Jul - 5 Sep 2020. Its point is the **small matrix**: 1,411 users each watched almost all of the same 3,327 videos (99.6% of the cells are filled), so what a person watched there was not picked for them by the recommender. The **big matrix** is the ordinary feed of 7,176 users over 10,728 videos (16% of cells). Gao et al., "KuaiRec: A Fully-Observed Dataset and Insights for Evaluating Recommender Systems", CIKM 2022, https://arxiv.org/abs/2202.10842; page https://kuairec.com/ (opened 3 Dec 2026).

## The question (insight and retention planes)

How much of each small-matrix video does this person watch after the cutoff (`watch_ratio` = play time / video length), and is a claim made from their history true of those later views? There is **no share or like column** in KuaiRec.

## Numbers

| | small matrix | big matrix |
|---|---|---|
| Rows | 4,676,570 (181,992 have no time: dropped) | 12,530,806; 11,564,987 after exact duplicate rows |
| Users x videos | 1,411 x 3,327, 99.6% filled | 7,176 x 10,728, 16% filled |
| Days with rows | 5 Jul - 5 Sep, every day (Beijing time) | 28: 5-12 Jul, 1-10 Aug, 27 Aug - 5 Sep only |
| Per user, median (p10 / p90) | 3,315 views (3,304 / 3,323); 62 active days (59 / 63) | 1,723 views (362 / 2,669); 28 days (22 / 28) |
| Watch ratio (p10 / median / p90) | 0.20 / 0.77 / 1.56; above 1 in 32% | 0.11 / 0.72 / 1.78 |

The 1,411 small-matrix users are all in the big matrix, but on other videos: no user-video pair is in both. The loader keeps the 1,411 and their big-matrix rows (533,090 after duplicates): 5,027,668 rows; per person 3,552 views (3,433 / 3,704) on 63 days (59 / 63).

Content: `kuairec_caption_category.csv` has a caption for 9,377 of 10,732 videos and category names at three levels (41 at the first level, Chinese). The loader reads the category names only; **captions, cover text and topic tags never go on the site.** `user_features_raw.csv` (age range, gender, phone, city) is not loaded.

## Split (omega-talp decision, 3 Dec; statistics from training days only)

- **Cutoff 22 Aug 2020 00:00 Beijing time, period 15 days** (22 Aug - 5 Sep). Scored rows: small-matrix views of **test** people in the window: 211,750 rows, 712 people (420,817 for everyone).
- **Fake cutoff 7 Aug** (cutoff - period) for trials and fitting: small-matrix views of **open** people, 7-21 Aug: 579,064 rows.
- **People:** the 1,411 small-matrix users, open / test by byte 0 of md5(user ID) as for the other datasets: 699 open, 712 test. The other 5,765 big-matrix users are not loaded (a possible extra pool for fitting, open only).
- Anything learned (per-video means, calibrators) comes from rows before the cutoff, and for trials before the fake cutoff.
- Not used: cutoff 1 Aug with a window to the end leaves no room for a fake cutoff one period earlier.

## Watch out

- **The window holds what is left:** each user works through the same 3,327 videos over two months, and views per day fall from about 110,000 in early August to 20,000 or fewer in September. The videos a person watches after the cutoff are the ones they had not watched yet, not a random draw.
- **Watch ratio above 1 is common** (a third of small-matrix views): play time longer than the video. The page does not say these are replays.
- **The big matrix has gaps** (only 28 days) and about 966,000 exact duplicate rows (dropped).
- **Licence:** CC BY-SA 4.0 (the LICENSE file in the archive and the badge on kuairec.com). `publish_rows` is False until the licence is checked; the site shows derived counts only, never rows, user IDs or captions.

---

## Technical

`load(cutoff=None)` returns:
- `people` (person as str, split);
- `history`: the 1,411 people's views before the cutoff, both matrices: person, video, time (Beijing, naive), date, duration_ms, play_time_ms, watch_ratio, is_rand (1 = small matrix, the fully observed rows; 0 = big matrix). Code that fits at the fake cutoff cuts it itself;
- `target`: small-matrix views in the `period_days` after the cutoff, same columns (all people; run.py scores test people);
- `videos` (video, category_1, category_2, category_3), `events` (empty), `categories` (empty), `cutoff`, `period_days` = 15, `publish_rows` = False.

Input: `/mnt/depo1/omega/research-datasets/kuairec/` (untrusted download, read-only): `KuaiRec 2.0/data/small_matrix.csv`, and `big_matrix.csv` read from inside `KuaiRec.zip` without unpacking it. CSV through pandas only; the archive's `loaddata.py` and notebook are not used. A load takes about 30 seconds.
