# REES46 multi-category store

Every product view, add-to-cart, cart removal and purchase in a large multi-category online store over October and November 2019, each with its time to the second, the product's category name, brand and price (REES46 / Open CDP, published on Kaggle by Michael Kechinov).

## The question

Did this person buy in each of the 20 most-bought categories during the 14 days from 15 November 2019? The model sees every event of that person before 15 November 00:00 UTC.

## Numbers

Filled in after the first full load (the download was still running when this was written).

## What is in it

- **Behaviour, not just purchases:** each view, cart, cart removal and purchase, with the product, its category name (for example `electronics.smartphone`), brand, price and the second it happened.

## What is not in it

- Who the people are: no age, gender, place or survey; only an anonymous user ID.
- Product names (only IDs), returns, searches.
- The store's country and currency (not documented).

## Watch out

- **A sample, not everyone:** people need at least 10 events and one purchase before the cutoff (most visitors only browse), and then 10,000 of them are kept, chosen by a hash of the user ID. `MIN_EVENTS` and `SAMPLE` in `load.py`.
- **Categories without a name:** about 30% of events have only a numeric category ID. They stay in the history as `id:<number>`, but only named categories are scored.
- **Black Friday (29 Nov)** is the day after the default window ends; a later cutoff would put it inside.
- **Licence:** Kaggle lists "Data files © Original Authors"; the dataset page says "You can use this dataset for free. Just mention the source of it: link to this page and link to REES46 Marketing Platform." Until that is confirmed further we use it for research and show derived numbers only, with that attribution.

---

## Technical

`load(cutoff=None)` returns the same keys as open-ecommerce: `people` (person, split), `history` (person, time, date = the day of `time`, event = view/cart/remove_from_cart/purchase, item, category, brand, price), `target` (person, category, bought), `target_orders` (person, date, category: purchases in the window), `events` (Black Friday as a calendar date), `categories` (top 20 named categories by distinct buyers before the cutoff), `cutoff`, `period_days` = 14. Times are UTC. `user_session` is dropped. The split is open/test by the same md5 rule as open-ecommerce; the sample uses other bytes of the same hash, so it does not depend on the split.

The raw file is on depo1: `/mnt/depo1/omega/sim/rees46/raw/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019.csv` (14.8 GB, checked against `SHA256SUMS`, the Hugging Face LFS hash). Downloaded without an account from the Hugging Face mirror https://huggingface.co/datasets/kevykibbz/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019 (a second mirror has the same hash). REES46 also serves the monthly files directly, no account: https://data.rees46.com/datasets/marketplace/2019-Nov.csv.gz (and 2019-Oct ... 2020-Apr). The first load writes a parsed copy to `/mnt/depo1/omega/sim/rees46/cache/events.parquet` (derived, safe to delete). Dataset page: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store. REES46's list of its datasets: https://rees46.com/en/datasets.
