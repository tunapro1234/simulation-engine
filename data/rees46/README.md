# REES46 multi-category store

Every product view, add-to-cart, cart removal and purchase in a large multi-category online store over October and November 2019, each with its time to the second, the product's category name, brand and price (REES46 / Open CDP, published on Kaggle by Michael Kechinov).

## The question

Did this person buy in each of the 20 most-bought named categories during the 14 days from 1 November 2019? The model sees every event of that person in October (before 1 November 00:00 UTC). Search trials use the fake cutoff 18 October (one period earlier) on open people only.

## Numbers

Filled in after the first full load (the download was still running when this was written).

## What is in it

- **Behaviour, not just purchases:** each view, cart, cart removal and purchase, with the product, its category name (for example `electronics.smartphone`), brand, price and the second it happened.

## What is not in it

- Who the people are: no age, gender, place or survey; only an anonymous user ID.
- Product names (only IDs), returns, searches.
- The store's country and currency (not documented).

## Watch out

- **A sample, not everyone:** people need at least 10 events and one purchase before the cutoff (most visitors only browse), and then 5,000 of them are kept (about the size of open-ecommerce), chosen by a hash of the user ID. `MIN_EVENTS` and `SAMPLE` in `load.py`.
- **Categories without a name:** about 30% of events have only a numeric category ID. They stay in the history as `id:<number>`, but only named categories are scored.
- **Only one month of history** before the default cutoff (the file starts 1 October 2019), two weeks and a half before the fake cutoff.
- **Black Friday (29 Nov)** is outside the default window; a later cutoff would put it inside.
- **Licence:** Kaggle lists "Data files © Original Authors"; the dataset page says "You can use this dataset for free. Just mention the source of it: link to this page and link to REES46 Marketing Platform." We use it for research only; the site shows derived numbers, never raw rows or user IDs (omega-main, 3 Dec), with that attribution.

---

## Technical

`load(cutoff=None)` returns the same keys as open-ecommerce: `people` (person, split), `history` (person, time to the second, date = the day of `time`, event = view/cart/remove_from_cart/purchase, item, category, brand, price, session = `user_session`), `target` (person, category, bought), `target_orders` (person, date, category: purchases in the window), `events` (Black Friday as a calendar date), `categories` (top 20 named categories by distinct buyers before the cutoff), `cutoff`, `period_days` = 14. Times are UTC. The split is open/test by the same md5 rule as open-ecommerce; the sample uses other bytes of the same hash, so it does not depend on the split.

The raw file is on depo1: `/mnt/depo1/omega/sim/rees46/raw/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019.csv` (14.8 GB, checked against `SHA256SUMS`, the Hugging Face LFS hash). Downloaded without an account from the Hugging Face mirror https://huggingface.co/datasets/kevykibbz/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019 (a second mirror has the same hash). REES46 also serves the monthly files directly, no account: https://data.rees46.com/datasets/marketplace/2019-Nov.csv.gz (and 2019-Oct ... 2020-Apr). The first load writes a parsed copy to `/mnt/depo1/omega/sim/rees46/cache/events.parquet` (derived, safe to delete); people and categories are chosen from a light read of it, and full rows (with sessions) are read for the chosen people only. Dataset page: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store. REES46's list of its datasets: https://rees46.com/en/datasets.
