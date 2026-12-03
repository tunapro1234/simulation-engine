# Company schema (design, 3 Dec)

Step 1 is built: `data/company/load.py` with `data/company/<name>/settings.json` for open-ecommerce and rees46; `python -m data.company.check` shows they reproduce today's loaders exactly (frames, LightGBM and persistence predictions and Brier). Not wired into run.py yet. The rest of this page is still design.

The goal: a company adds its data by **mapping its export onto one table**, not by writing a new loader. Today each dataset has its own `load.py` (open-ecommerce 70 lines, rees46 110). Most of those lines do the same few jobs; this page lists those jobs once.

## The table: `events`

One row per thing a person did. CSV or Parquet.

| column | type | required | notes |
|---|---|---|---|
| `person` | text | yes | any stable ID; read as text. It never leaves the box (below) |
| `time` | date or timestamp | yes | a bare date is fine (Amazon has only dates). UTC, or state the time zone once |
| `category` | text | yes | the level the forecast is about (e.g. `electronics.smartphone`). Empty rows are dropped and counted |
| `event` | `purchase` / `view` / `cart` | no; without it every row is a purchase | the labels personas read today; a purchases-only export is a valid table |
| `price` | number | no | per unit, in one currency stated once |
| `quantity` | integer | no, default 1 | |
| `item` | text | no | product ID |
| `session` | text | no | the store's visit ID |
| `title` | text | no | product name. Off by default: titles can identify a person and make prompts long |

Optional second table `people` (`person` plus any columns, e.g. a survey), one row per person.

Settings, one small file per dataset (`settings.json`): `source` and `format` (csv or parquet), `columns` (source name -> schema name), `time` (`date` for day-only data), `cutoff`, `period_days`, `n_categories` (default 20), `who` (`observed` or `active` with `min_events` and `sample`), `categories` (counted before the cutoff or the fake cutoff, among the scored people or everyone), `unscored_prefix`, `calendar`, `store` (the words the question uses, e.g. "this store's website"), `publish_rows` (default **false**). Built: everything but `currency`.

## What the one loader would do (the shared jobs)

1. Read and check the table: types, time range, duplicate rows, share of empty categories. Print a short report.
2. People: apply `who`, then split open/test by md5 of the person ID (as both loaders do today).
3. Categories: the `n_categories` bought by the most distinct people before the fake cutoff (cutoff - period).
4. `history` = buys before the cutoff, with `date` = the day of `time` (every predictor reads it); `behaviour` = all events before the cutoff (only when `event` has views or carts).
5. `target` (person x category: bought in the window?) and `target_orders` (person, day, category in the window).

## How today's two datasets map onto it

| | Amazon (open-ecommerce) | REES46 |
|---|---|---|
| person | `Survey ResponseID` | `user_id` (int, read as text) |
| time | `Order Date` (date only) | `event_time` (to the second, UTC) |
| category | `Category` | `category_code`, else `id:<category_id>` (unnamed ones kept but not scored) |
| event | none (all purchases) | `event_type`: view / cart / purchase |
| price, quantity, item, session, title | price, quantity, title; no item or session | price, product_id, user_session; no quantity or title |
| `people` table | the survey | none |
| `who` | fully observed: last purchase on or after the window end, first before the cutoff | at least 10 events and one buy before the fake cutoff; 5,000 by hash |
| stays specific (not schema) | the dated events calendar | the 15 GB CSV -> Parquet cache; `store` wording |

So the open-ecommerce loader would shrink to a column mapping plus its `who` rule and calendar. The REES46 loader would shrink to a mapping plus its parse cache.

## Privacy default

- `publish_rows` is **false unless the data owner says otherwise**. Today it defaults to true when absent (run.py), which suits public research data but is the wrong default for a company.
- Nothing per person leaves the box: results, the site and the repo carry only numbers over many people. Per-person predictions, prompts and ranked lists stay in the owner's storage.
- **The LLM predictors send each person's history (as persona text) to the model API.** A company must agree to that. Otherwise the no-LLM predictors (persistence, LightGBM) are the path, and on REES46 they are about level with the LLM (persistence 0.0069 vs 0.0068 in the blind 15 Nov repeat).

## Outputs on such a table

| output | per person? | exists today |
|---|---|---|
| Category shares per week: how many people buy each category in each coming week, with an interval | no | partly: `verification/weekly.py` scores weekly order totals over all categories, not per category |
| Ranked person list per category: who is most likely to buy, for a campaign | **yes, stays on the box** | no: predictions.parquet has the numbers but no export |
| Calibration report: predicted vs real rate per category on the last full window, and the Brier split (calibration vs ranking) | no | partly: `calibration` attrs in result.json, `verification/gap.py` split |

## What would need code

- Done (step 1): `data/company/load.py` (121 lines), the two settings files, `data/company/check.py`. Job 1's printed check report (types, duplicates, empty categories) is not built yet.
- run.py: `publish_rows` default false for datasets loaded this way (run.py owner).
- Outputs: per-category weekly shares, ranked-list export (to the owner's storage only), and calibration report as one command.
- Not needed: any change to predictors or personas. They already read `history`, `behaviour`, `categories`, `cutoff`, `store`.
