# Model layer: notes

Format: what was tried, why it did not work, what a company would need to do this.

## 1 Dec 2026

- **The "constant prediction" is not one number but a decision.** The base rate has to be found without seeing the target.
  Taken from the whole history (20 months) the rate comes out far too high, because the target period is 12 weeks. We took
  the last 84 days of history; this ignores the season (late summer → autumn). For a company: measure the base rate over a
  window as long as the target period and, if possible, from the same season; otherwise even the simplest baseline starts biased.
- **The predictor does not know the length of the target period.** The `predict(data, write_persona)` signature carries no
  "how many days am I predicting" information; for now it is fixed in the file (84). The LLM question will need it too
  ("in the next 12 weeks"). I proposed adding `cutoff` and `period_days` to the data dict.
- **Which person × category cells are scored?** The grid should be fixed on the data side (the `categories` list). If the
  predictor picked them itself, even choosing the best sellers would be tuning done by looking at the history.
- **The first assumption in the world model came up at once:** when stock runs short, who cannot buy? The data has no order;
  we shrank everyone's probability by the same ratio. In reality whoever comes first buys; a company needs order times and
  stock records. The Amazon panel data has no stock information, so this constraint cannot be tested with this data.
- **The contract changed mid-work** (v0 locked/hidden folder → v1 Gall). Two subagents stopped halfway when the session
  closed and were restarted. Small but real: in a multi-agent setup the interface file must be the single source of truth.

## 1 Dec 2026, night (real data connected: Open E-Commerce, 4,521 people × 20 categories)

- **LLM access has one route: `claude -p` (subscription).** No API key, no `anthropic` package. 1-3 s and ~900 tokens per
  call; 4,521 people with 4 in parallel take roughly an hour. For a company: bulk simulation needs an API key and a batch
  endpoint; the subscription CLI is for pilots. When the quota ran out, the CLI error looked like a "broken answer" and
  everyone left would silently have got the constant prediction; now the run stops with an error if more than 10% of people are broken.
- **With an empty persona the LLM is a single call.** Everyone's prompt is the same, so everyone gets the same 20 numbers. v003
  ("LLM, no persona") is really "the LLM's guess of the category base rates"; in a 3-person pilot its mean was 0.27, the real
  rate 0.11: the LLM over-predicts purchases. Adding demographics raised it further (0.33); the history summary lowered it (0.17).
  3 people are not evidence, only a direction.
- **The survey was filled in after the cutoff (late 2022).** "Income in the last 12 months", household size and "how often do
  you order" also cover the target period; demographic personas carry this into the prompt. A small but real leak. For a
  company: profile fields need a "when was this measured" stamp.
- **What people say contradicts the records.** One person said "fewer than 5 orders a month"; their record has ~20 items a
  month (item ≠ order). Both go to the LLM together; which one it believes is unclear.
- **Half of the persona methods cannot be written with this data.** big5, gps, schwartz, construction and twin2k need
  personality/value/preference measures; a shopping panel has none. Drawing them at random would be noise unrelated to the
  person; we did not write them (methods.json).
- **The budget constraint can hurt the score.** The budget proxy (past mean spend) only shrinks probabilities. It improved the
  constant's Brier slightly (0.1003 → 0.0996) but hurt LightGBM (0.0828 → 0.0854): a good predictor already learned the budget
  from the history, and shrinking on top is double counting. A world constraint should add something the predictor does not know.
- **Four of the five constraints cannot be tested with this data.** There are no records for stock, shipping capacity,
  returns or price floor (not even a returns field; the target is gross purchases). They stay as scenario switches, off by
  default. For a company: stock, delivery and return records should share the order record's key.
- **Cutoff and period length now come from the data** (`data["cutoff"]`, `data["period_days"]`); the fixed 84 of the first day is gone.
- **LLM pilot (100 open people, ~200 calls, haiku-5-5):** Brier empty 0.139, demographic 0.155, history summary 0.092;
  constant 0.104, LightGBM 0.082. Given only the history, the LLM beats the constant but does not reach LightGBM;
  demographics push the mean up (0.30, real 0.12) and hurt. The LLM over-predicts purchase frequency: calibration is a must.
- **Base models (model cards read 2 Dec).** Qwen3-1.7B-Base says only "Training Stage: Pretraining" (Apache-2.0, 32K context);
  its pretraining mix includes "synthetic data" of an unstated kind, so "base" may still have seen instruction-like text.
  Gemma 3 1B `-pt` is the pretrained checkpoint but is gated (an HF login token that accepted the terms is needed), so it
  cannot be pulled on a box that must hold no secrets; a gated download needs omega-main's decision.
- **A zero soft token gives NaN.** soft_token's projector started at all zeros so every person began from the same blank
  token; the first backward pass was already NaN (an all-zero input vector through the model's normalisation). It now starts
  as the embedding of the word " customer" (weights still zero), which trains normally (open-people trial, 2 Dec).
- **Raw base-model yes/no is far too high.** numbers_as_text on 300 open people: Brier 0.142 vs constant 0.102, mean
  P(yes) 0.33 vs true 0.116. Without training the readout is uncalibrated, so it is a weak control for soft_token.
- **The soft token was calibration, not signal.** numbers_as_text plus a two-parameter logistic fit (open people, fake
  cutoff) scored Brier 0.093 on all test people, slightly better than the soft token (0.096) with the same ranking
  (top-10% 29% vs 28%). Any base-model method must be compared with calibrated text, not raw text.
- **Attention steering barely moves ranking.** Open trial (150 people, history summary, uncalibrated): AUC 0.669 / 0.678 /
  0.671 and top-10% hit rate 35.0% / 35.7% / 35.0% at alpha 1 / 2 / 4; raw mean P(yes) 0.50-0.62 (true 0.12).

## LLM call records (2 Dec)
- From 2 Dec ~11:00 every API try is kept in full in its `/mnt/depo1/omega/sim/llm-cache/api/<sha>.json` (on the SSD in `model/predictor/llm/cache-api/` until 2 Dec 11:00) ("tries": request body + `to_dict()` response, or the error); a still-broken answer's tries go to `<sha>.broken.json`.
- The ~12k earlier API answers and the `claude -p` answers (`/mnt/depo1/omega/sim/llm-cache/cli/`) keep only the parsed answer and cost; their raw text is gone and is not re-bought. Their request rebuilds for free: `write_prompt(persona, categories, cutoff, days)` + `SYSTEM` + model + effort low, and the cache file name is `sha256(model + SYSTEM + prompt + "#repeat<r>")`.
- Calibration a, b of past runs: 1021/1030/1031 recovered exactly by replaying llm_calibrated from the cache (no API); 0830 and 0905 from their run logs (3 decimals).

## LightGBM was sample-dependent, not random (2 Dec)
- 0030 (test-all) and 1100 (test-500) differed by up to 0.16 on the same people. Not threads: seed 0 + deterministic were set and repeated runs were identical.
- Cause: `category_buyer_share` was averaged over everyone in `data["people"]`, so predictions depended on which test people were sampled (and training used open people only). Fixed in ffc7d1a: measured on open people in both steps, plus `force_row_wise`. Now test-all and test-500 agree exactly on shared rows and two processes give identical predictions; num_threads=1 was not needed. 0030, 0044 and 1100 were scored with the old feature.

## Shared calibration.py (2 Dec)
- 9653be8 moved logit and fit into model/predictor/calibration.py, unchanged. Check: old and new functions give identical outputs on random arrays (500, 20k and 300k rows), and the 1021/1030/1031 replays from cache give the same a, b and predictions (max diff 0.0). The 46-min GPU rerun of 0830 was skipped (omega-main): only the import moved, so its numbers cannot change.

## World layer: first trials (2 Dec)
- World variants are chosen on fake cutoffs in earlier years, never on the scored window (CONTRACT 6be7965). Scripts: /mnt/depo1/omega/sim/omega-model-scratch/world_fake_trials*.py, world_code_check.py.
- Budget constraint from data (constraints_from_data, past mean spend per period): on held-out open people it cut probabilities by a quarter and made category shares much worse (share_error 0.0084 -> 0.031, Brier 0.0854 -> 0.0881). Not planned. That trial looked at the 2022 window, which is fine for discarding, not for choosing.
- Season factor (one factor, mean over earlier years of buyers after / before the same calendar date): helped at the 2019-07-01 fake cutoff, hurt at 2021-07-01 (2021's Prime Day was in June, inside the "before" window, and the 2020 step inflates the mean). Same for weekly order totals.
- Prime Day lift per 7-day block, order = (person, day): 1.34 / 1.37 / 1.30 / 1.28 in 2018-2021. Weekly totals must count the loader's rows (category present); raw rows include 10% (2018) to 1% (2022) uncategorised ones.
- Next weekly node after 1201 (2 Dec): no plan, history does not support a change. Fake cutoffs, open people, weekly_error of the 1201 forecast vs variants (script weekly_variants.py):
  dip next to Prime Day (neighbour ratios from earlier Prime Days, about 0.98): 2019 worse (0.073 -> 0.076); recent level (last 4 blocks): 2019 better (0.040), 2021 worse (0.048 -> 0.065), 2020 worse;
  linear trend fitted on the people's own 12 blocks before: 2018/2019/2021 better, 2020 much worse (0.021 -> 0.084) and it depends on who is sampled; the same trend from all people's history (people-independent): 2018/2019 better, 2020 and 2021 worse.
  The trend changes sign and size from year to year (growth 2018-19, pandemic step 2020, decline 2021), so one rule does not carry over.
