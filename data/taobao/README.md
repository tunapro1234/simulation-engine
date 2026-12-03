# Taobao UserBehavior

Every click (page view), favourite, add-to-cart and purchase of about 1 million randomly chosen Taobao users over 9 days, 25 November - 3 December 2017, each with its time to the second (Alibaba, Tianchi dataset 649; Zhu et al. 2018; CC BY-NC-SA 4.0).

## The question

Did this person buy from each of the 20 most-bought categories on 2-3 December 2017? The model sees every event before 2 December 00:00 (China time).

## Numbers (documented; checked once the file is on disk)

| | |
|---|---|
| events | 100,150,807 (views, favourites, carts, buys) |
| people | 987,994 (half `open`, half `test`, by the same hash rule as open-ecommerce) |
| items / categories | 4,162,024 / 9,439 |
| history | 7 days (25 Nov - 1 Dec) |
| window | 2 days (2-3 Dec), `period_days` = 2 |

## What is in it

- **Behaviour, not just purchases:** each view, favourite, cart and buy, with the item, its category and the second it happened.

## What is not in it

- Who the people are: no age, gender, place or survey.
- Prices, product names, category names (all IDs are anonymous numbers).
- Searches, returns, the order a basket was paid in.

## Watch out

- **Only 9 days.** A 2-day window replaces the 84 days of open-ecommerce; no seasons, no repeat-purchase cycles.
- **Shortly after Singles' Day (11 Nov).** Buying may still be low after the year's biggest sale.
- **Chosen users:** people with at least one event in these 9 days, not a random sample of Taobao customers.
- **Licence is non-commercial, share-alike:** fine for research and for numbers on our site, with attribution.

---

## Technical

`load(cutoff=None)` returns the same keys as open-ecommerce: `people` (person, split), `history` (person, item, category, event = pv/fav/cart/buy, time, date = the day of `time`, as in open-ecommerce), `target` (person, category, bought), `target_orders` (person, date, category: buys in the window), `events` (empty: no dated sale inside these days), `categories` (top 20 by distinct buyers before the cutoff), `cutoff`, `period_days`. Times are Unix seconds shifted to China time (UTC+8), where the documented days begin; rows outside 25 Nov - 3 Dec are dropped, as the original readme says. People need at least one event before the cutoff.

The raw file is on depo1: `/mnt/depo1/omega/sim/taobao/raw/UserBehavior.csv` (3.7 GB, unzipped from `UserBehavior.csv.zip`, 906 MB). The first load writes a parsed copy to `/mnt/depo1/omega/sim/taobao/cache/events.parquet`. Download: https://tianchi.aliyun.com/dataset/649 (needs a Tianchi account). Paper: Zhu et al., "Learning Tree-based Deep Model for Recommender Systems", KDD 2018, https://arxiv.org/abs/1801.02294.
