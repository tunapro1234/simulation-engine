# Open E-Commerce 1.0

5,027 US Amazon customers downloaded their 2018-2022 purchase history from their own accounts, gave it to researchers, and filled in a short survey (Berke et al. 2024, Harvard Dataverse, CC0 license).

## The question

Did this person buy from each of 20 categories in the 12 weeks after 1 July 2022 (up to 22 September)? The model only sees what happened before 1 July.

## Numbers

| | |
|---|---|
| people | 4,521 (half `open`: tuning and training; half `test`: scoring) |
| history | 1.45 million purchases, January 2018 - June 2022 |
| questions | 4,521 people × 20 categories = 90,420 yes/no |
| share of yes | 11% |
| categories | the 20 most common: books, shirts, cables, phone cases, supplements, pants, shoes ... |

## What is in it

- **Purchases:** date, product title, category, unit price, quantity, shipping state.
- **Survey:** age band, gender, race, education, household income, state, household size, how many people share the account, how often they order, smoking/alcohol/marijuana, diabetes, wheelchair use, life changes in 2021.
- **Calendar:** Prime Day, Black Friday, COVID emergency declaration (12 dates, each with a source).

## What is not in it

- Returns, abandoned carts, browsing, search: only completed purchases.
- The market price on the day, discounts, stock.
- Who in a shared account made the purchase.
- The day each person exported their data.

## Watch out

- **The survey was filled in after the cutoff** (November 2022 - March 2023). Income, state, household size and order frequency describe late 2022, not July. Fields that can be treated as fixed: race, Hispanic origin, gender, sexual orientation.
- **Who is included:** only people with a purchase after 22 September 2022; otherwise "did not buy" and "exported early" look the same. So the sample leans toward people who kept shopping.
- **Sample:** from an online panel; skews young (60% aged 25-44, 3% aged 65+). Population weights to US adults: `data/weights` (tried in experiment 2026-12-02-0044: no clear change in Brier).

---

## Technical

`load(cutoff=None)` returns a dict: `people` (person, the 22 raw `Q-*` survey columns, split), `history` (person, date, category, title, price, quantity), `target` (person, category, bought), `target_orders` (person, date, category: one row per person, day and category with a purchase in the window, all categories; there is no order id), `events` (date, event, source), `categories`, `cutoff`, `period_days` (window length in days). The choices are constants at the top of `load.py`. `split`: `test` if the first byte of the md5 of the person id is odd; it stays the same when the cutoff changes. Purchases with no category (5%) are dropped.

Raw files are under `ham/` and not committed. Download: `https://dataverse.harvard.edu/api/access/datafile/<id>?format=original` (purchases 7616235, md5 3549d72735b1211ab009ff0177b94bd9; survey 7616231, md5 8340a44a5691c3763702683155cb5cc7; field descriptions 7616233). doi:10.7910/DVN/YGLYDY.
