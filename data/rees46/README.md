# REES46 multi-category store

Every product view, add-to-cart and purchase in a large multi-category online store over October and November 2019, each with its time to the second, the product's category name, brand and price (REES46 / Open CDP, published on Kaggle by Michael Kechinov).

## The question

Did this person buy in each of the 20 most-bought named categories during the 14 days from 1 November 2019? The model sees every event of that person in October (before 1 November 00:00 UTC). Search trials use the fake cutoff 18 October (one period earlier) on open people only.

## Numbers

Full file (checked against its sha256): 109,950,743 events from 1 Oct to 30 Nov 2019: 104.3 M views, 4.0 M cart adds, 1.66 M purchases (no cart removals in this file). 5.3 M users, 206,876 items, 543 categories; 32% of events have no category name.

Our sample (default cutoff 1 Nov):

| | |
|---|---|
| People | 5,000: 2,514 open, 2,486 test |
| Events per person before the cutoff (median / mean / 90th percentile) | views 31 / 55 / 123, cart adds 1 / 2.8 / 7, purchases 2 / 3.1 / 6; all events 36 / 61 |
| Sessions per person (median) | 7 |
| Rows | 302,490 events, of which 15,594 purchases (history) |
| Buy rate per person x category, 1-14 Nov | 0.0064 (open 0.0065); 10.7% of people buy in at least one of the 20 |
| Open people's rate in the fake window (18 Oct - 1 Nov) | 0.0100 |

Buy rate per category, 1-14 Nov: smartphone 0.076, headphone 0.010, clocks 0.006, tv 0.006, notebook 0.005, washer 0.004, refrigerators 0.003, vacuum, desktop, kettle 0.002, water heater, tablet 0.002, subwoofer, telephone, blender, iron, car player 0.001, car alarm, video recorder 0.0008, microwave 0.0006.

## What is in it

- **Behaviour, not just purchases:** each view, cart add and purchase, with the product, its category name (for example `electronics.smartphone`), brand, price, session and the second it happened.

## What is not in it

- Who the people are: no age, gender, place or survey; only an anonymous user ID.
- Product names (only IDs), returns, searches, cart removals.
- The store's country and currency (not documented).

## Watch out

- **Rare purchases:** one category (smartphones) holds more than half of all bought cells; the other 19 have about 1 to 25 test buyers each. Scores per category, and AUC per category in particular, are noisy outside smartphones.
- **A sample, not everyone:** people need at least 10 events and one purchase before the fake cutoff (18 Oct; most visitors only browse), and then 5,000 of them are kept (about the size of open-ecommerce), chosen by a hash of the user ID. The 20 categories are also chosen from purchases before 18 Oct. Choosing on the real cutoff instead would force purchases into the fake window, where trained and calibrated predictors learn (it tripled the open rate there). `MIN_EVENTS` and `SAMPLE` in `load.py`.
- **The fake window is busier than the real one** (0.0100 against 0.0065): people chosen for being active before 18 Oct are more active right after it. A predictor that learns at the fake cutoff will predict somewhat too high at the real one.
- **Categories without a name:** about 32% of events have only a numeric category ID. They stay in the data as `id:<number>` (personas write "a category without a name"), but only named categories are scored.
- **Short history:** one month before the default cutoff (the file starts 1 October 2019), two and a half weeks before the fake cutoff. No season or last-year features.
- **Black Friday (29 Nov)** is outside the default window; a later cutoff would put it inside.
- **Licence:** Kaggle lists "Data files © Original Authors"; the dataset page says "You can use this dataset for free. Just mention the source of it: link to this page and link to REES46 Marketing Platform." We use it for research only; the site shows derived numbers, never raw rows or user IDs (omega-main, 3 Dec), with that attribution.

---

## Technical

`load(cutoff=None)` returns the keys of open-ecommerce plus two:
- `people` (person, split); person IDs are str everywhere, like open-ecommerce's (nodes 0740-0742 were run with int IDs; pairing compares str(person));
- `history` = the **purchases** before the cutoff (person, time to the second, date = the day of `time`, item, category, brand, price, session = `user_session`): every existing predictor and persona reads history rows as purchases;
- `behaviour` = **every event** before the cutoff (the same columns plus event = view / cart / purchase), for personas that use browsing (`model/persona/store_behaviour`). Code that asks at a fake cutoff must cut it itself: llm_calibrated's fake-cutoff copy cuts history, not behaviour;
- `target` (person, category, bought), `target_orders` (person, date, category: purchases in the window), `events` (Black Friday as a calendar date), `categories`, `cutoff`, `period_days` = 14;
- `store` = "this store's website": where the LLM question says the purchase happens (open-ecommerce asks about Amazon.com).
- `publish_rows` = False: run.py keeps raw rows off the repo and site (no example purchases in result.json; prompts.json on depo1), CONTRACT "Raw rows off the repo and site".

Times are UTC. The split is open/test by the same md5 rule as open-ecommerce; the sample uses other bytes of the same hash, so it does not depend on the split.

The raw file is on depo1: `/mnt/depo1/omega/sim/rees46/raw/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019.csv` (14.8 GB, checked against `SHA256SUMS`, the Hugging Face LFS hash). Downloaded without an account from the Hugging Face mirror https://huggingface.co/datasets/kevykibbz/ecommerce-behavior-data-from-multi-category-store_oct-nov_2019 (a second mirror has the same hash). REES46 also serves the monthly files directly, no account: https://data.rees46.com/datasets/marketplace/2019-Nov.csv.gz (and 2019-Oct ... 2020-Apr). The first load writes a parsed copy to `/mnt/depo1/omega/sim/rees46/cache/events.parquet` (3.6 GB, derived, safe to delete); people and categories are chosen from a light read of it, and full rows (with sessions) are read for the chosen people only. A load takes about 1 minute. Dataset page: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store. REES46's list of its datasets: https://rees46.com/en/datasets.
