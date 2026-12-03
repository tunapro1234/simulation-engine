# New targets on open-ecommerce: proposal (T2, omega-verification, 3 Dec)

For omega-main's approval before any use. Aim (Tuna): a target where history counts are not enough, so the LLM has room to
add something LightGBM cannot get from counts. Measurement only, 0 USD: nothing here is run on test people until approved.

All four keep the honesty rule: prediction code still gets only data without `target` / `target_orders`; the new labels are
built at scoring time from `target`, `target_orders` and the history before the cutoff. Cell = (person, asked category),
the same 20 categories and 84-day window as now. "Last period" = the 84 days before the cutoff (as long as the window).
Every number below is on **open people only** (2,298 people, 45,960 cells, base rate 0.1132); test people were not looked at.
These sizes use open people's real window, to describe the targets. No baseline or model is fitted on them: **every baseline
is fitted on open people at the fake cutoff** (cutoff − 84 days, history only, its last period the 84 days before that), as the
constant predictor and the calibrators already do.

## T1. First purchase in a category

- **Cells:** those with no purchase in that category before the cutoff (open: 19,405 cells, 42%).
- **Label:** bought in the window (open: 654 positives, rate 0.0337).
- **Why counts are not enough:** the cell's own count and recency are all zero. Only other categories, demographics or the
  text of what they bought can tell who starts. In M1 (74f1852) the LLM and LightGBM were level here
  (Haiku −0.0000 Brier, AUC per category −0.025 [−0.057, +0.004]), so neither has solved it.
- **Baseline:** the per-category first-purchase rate at the fake cutoff (open people's cells never bought before it, share
  bought in the 84 days after it), a constant within each category.
- **Scored on:** Brier, log loss (T4), AUC per category, and the top-10% hit rate inside these cells. Skill is measured
  against the baseline, with a 95% interval from resampling people, as gap.py does.
- **Note:** the rate is low (UNC about 0.033), so Brier differences will be small. AUC and log loss carry the signal here.
  Saved predictions of existing nodes can be rescored on T1 at no cost. New nodes may train on these cells only.

## T2. Who changes, scored against persistence

Two separate groups, by whether the cell was bought in the last period (pooling them gives back the current target):

- **Stop:** cells bought last period (open: 4,920, 11%). Label = **not** bought in the window (open: 65.6% stop).
- **Start:** cells not bought last period (open: 41,040, 89%). Label = bought in the window (open: 8.55%). This group
  includes T1's cells. Its other part, bought before but not in the last period, is 21,635 cells at 13.2%.
- **Baseline: calibrated persistence**, the per-category rate of buying given last-period status, measured at the fake cutoff
  on open people.
  A raw 0/1 "same as last period" rule gets 85.4% accuracy on open, but as a probability it is useless for Brier and
  log loss.
- **Scored on:** Brier, log loss, AUC per category and top-10% inside each group, each as skill against persistence.
  Stop and start are reported apart.
- **Why:** a counts model mostly says "same as before". Telling which habit ends, or which new one begins, is where
  context could help.

## T3. Days until the next purchase

- **Label:** per cell, the days from the cutoff to the first purchase in that category, censored at 84. Every person is
  observed to day 84 (90% of open people to day 131 or later).
- **Prediction:** P(bought by day k) for k = 14, 28, 56, 84, non-decreasing in k. Day 84 is today's target.
- **Open rates:** 0.0295, 0.0484, 0.0839, 0.1132. Among cells bought in the window, the median is 33 days
  (quartiles 13 and 56).
- **Scored on:** the mean Brier over the four horizons (a discrete integrated Brier score), plus log loss and AUC per
  category at each horizon.
- **Baseline:** per-category rates at each horizon after the fake cutoff, on open people. There is no censoring before
  day 84, so these are plain rates.
- **Honest note:** timing may be where counts are *strongest*, since recency and the typical gap are already counts
  features. This target tests that rather than assumes it.
- **Cost:** LightGBM needs one model per horizon (free). The LLM needs a new prompt asking four numbers per category,
  which means more output tokens; measure that with a probe before costing a node.

## T4. Log loss beside Brier

- **Definition:** for every target, mean log loss with probabilities clipped to [0.001, 0.999] on both sides alike. An
  unclipped LLM answer of 0 or 1 would give an infinite loss.
- **Interval:** paired, from resampling people, as for Brier.
- **Why:** log loss punishes confident misses much harder. On rare targets like T1 that is where models differ, while
  Brier barely moves.

## What it needs

- A scoring module (`verification/targets.py`) that builds T1–T3 from `target`, `target_orders` and the history, and
  scores saved predictions. T1, T2 and T4 then work on every saved node at no cost; T3 needs new predictions.
- omega-main: whether these become hypothesis metrics in run.py (CONTRACT), or stay diagnostics beside Brier.
- Suggested order: T4 (cheap, everywhere), T1 (clearest "counts are not enough"), T2 stop, then T3.
- First reference rows once approved: baseline, LightGBM 1110 and Haiku 1536 on T1, T2 and T4, from saved predictions.
