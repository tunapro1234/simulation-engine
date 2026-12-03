# Persona push: runnable experiments (2-3 Dec 2026)

Short ids are the run's time (HHMM). Each is unique across 2-3 Dec except 1200, which is two runs (2 Dec world-season, 3 Dec search winner), so 1200 always carries its date here. Since 64768a8 run.py refuses a new experiment whose HHMM is already used, so no new repeat can appear.

## Rules for every run (Tuna, 3 Dec 15:30)

1. **Daily limit:** a daily API limit held by omega-main decides what runs each day.
2. **Pilot first:** every experiment starts with a pilot (small sample, Haiku batch or cached answers). The plan states beforehand which pilot outcome allows the full run.
3. **Batches and caching:** always the Batches API, with prompt caching for repeated prompt prefixes.
4. **Hypotheses ahead of runs:** hypotheses are written ahead of execution into a queue of planned experiments; the daily limit decides what runs.
5. **One tree per objective:** each objective is a plane with its own tree. The root is a base system; each method attaches to the base, and methods are evolved and merged per objective.
6. **Clean data first:** before an objective opens, a data cleanliness check: a memorization probe for the LLM, splits by person and by time, and statistics from training days only.

**Planned first in every plane: the memorization probe (never run; not started until Tuna opens the planes).** No plane has run it yet, so no result so far rules memorization out: every LLM we scored was trained after both datasets were public (`verification/MODEL-CUTOFFS.md`). It is the first planned item of each plane, ahead of any method node, with its own pilot and go rule like any other run.

**Sales: the old test split is used up; the next paid node moves to a fresh one.** The 2,223 Amazon test people at cutoff 1 Jul 2022 have 134 scored looks (`verification/LOOKS.json`), so the best result there is optimistic. Fresh people are not available: the split is a hash of each person's ID, so every cutoff keeps the same test people. Proposal: a **later cutoff, 23 Sep 2022** (the day the old window ends). The window runs 23 Sep - 16 Dec 2022 and includes the Prime Early Access Sale and Black Friday. 2,725 people are fully observed there (1,321 test, 1,404 open). Its outcomes have never been scored; the old window becomes history. The cost is a wider interval: about 1.3 times, from 1,321 instead of 2,223 test people. An earlier cutoff (1 Jul 2021: 2,376 test) would be larger, but it is two years further from the LLM's knowledge and a different season. The only runs still allowed on the old split are robustness checks of results already reported, such as the four n = 250 draws behind the 1406 headline (3 Dec 2150-2153, 0 USD).

**Split rule for the Sales addendum (ders-main ideas, 3 Dec night; none runs before Tuna agrees).** (1) A robustness check of a result already reported on the old split stays there, paired with the stored predictions, and each scored run counts one look: the ceiling 4 Dec 2202 with the completeness view 2204 (re-scoring stored predictions is not a look), and the category-renaming checks 2206 (Haiku 1536, about 0.75 USD) and 2207 (Opus 0722, about 27 USD, only with omega-talp's go). Haiku 1536 has no ranking gain over LightGBM to lose (AUC mean per category -0.0080 [-0.0126, -0.0040] vs 1110); the +0.0097 gain is Opus 0722's, so 2206 is the cheap pilot and 2207 the real test. (2) Anything new that could become a 'beats' claim scores only on the fresh split (cutoff 23 Sep 2022): constant 2200, LightGBM 2201 (cost 0; the parent of omega-model's NBD and category-feature nodes), the fresh ceiling 2203; every pilot first on open people at the fake cutoff 1 Jul 2022 (0 looks). (3) Estimates that need labels only from open people stay on open people at a fake cutoff (0 looks): prediction-powered intervals for the 20 category shares, 2205, from the stored Opus and Haiku answers for all 2,298 open people at 8 Apr 2022. The ceiling (best flexible model, stacked fake cutoffs, all features, chosen on open people) is defined in 2202's plan before it runs; completeness gets no site column until it runs.

**Test splits of the new planes (decided 3 Dec; the source of truth is the loaders `data/kuairand-pure`, `data/kuairec`).** Retention and the sharing count use KuaiRand-Pure: cutoff 1 May 2022 (Beijing time), an 8-day window, fake cutoff 23 Apr. The md5 person split gives 13,650 open and 13,635 test people; 13,316 test people have random-exposure rows in the window (385,961 rows, 132 shares); 373,970 of those rows, from 13,310 people, have a video length and so a watch ratio. Insight uses the KuaiRec small matrix: cutoff 22 Aug 2020, a 15-day window, fake cutoff 7 Aug, 699 open and 712 test people (211,750 scored rows). Both test sets have 0 looks (`verification/LOOKS.json`). The guards (memorization probe, ID-renaming check; 3 Dec 2155-2158) run before each plane's first paid node. Earlier cutoffs (22 Apr, 1 Aug) were dropped: they left no fake window inside the data.

## 3 Dec: calibration, not the persona, is now the bottleneck

All three wins of 3 Dec gain ranking and lose a little calibration against their comparison (saved gap.json files, 95% people-bootstrap intervals):

| Win | Against | Brier | MCB (calibration, lower is better) | DSC (ranking) | AUC per category |
|---|---|---|---|---|---|
| Opus [0722](2026-12-03-0722-llm-counts-calibrated-opus.html) | LightGBM 1110 | -0.0009 [-0.0013, -0.0005] | +0.0002 [+0.0000, +0.0003] | +0.0011 [+0.0007, +0.0015] | +0.0097 [+0.0062, +0.0136] |
| LoRA Qwen3-8B [0701](2026-12-03-0701-lora-counts-calibrated-qwen8b.html) | LightGBM 1110 | -0.0006 [-0.0010, -0.0002] | +0.0002 [+0.0000, +0.0004] | +0.0008 [+0.0004, +0.0012] | +0.0065 [+0.0027, +0.0101] |
| Search winner [3 Dec 1200](2026-12-03-1200-llm-search-winner-calibrated.html) | Haiku 1536 | +0.0002 [-0.0001, +0.0006] | +0.0003 [+0.0001, +0.0004] | +0.0001 [-0.0003, +0.0004] | +0.0100 [+0.0071, +0.0134] |

For 3 Dec 1200 the ranking gain is within categories (AUC per category) and does not show in DSC; the calibration loss takes the whole Brier gain.
REES46: the calibrated LLM ranks far better than persistence at both cutoffs (AUC per category +0.179 [+0.128, +0.229] at 1 Nov, 0743; +0.117 [+0.052, +0.165] at 15 Nov, 0750) but is level on Brier. At 1 Nov the loss is in calibration (MCB +0.0003 [+0.0002, +0.0005]); at 15 Nov MCB is level (-0.0001 n.s.) and DSC is level, so the within-category gain does not reach Brier there either. The calibrator, not the persona, is where the next gain has to come from.

## Findings

### Headlines (3 Dec)

Brier change, 95% interval from resampling people; below 0 = better. LightGBM = LightGBM 1110, fitted on all 2,298 labelled people.

- **Opus beats LightGBM.** Opus, calibrated: -0.0009 [-0.0013, -0.0005] vs LightGBM; AUC per category +0.0097 [+0.0062, +0.0136]. [0722](2026-12-03-0722-llm-counts-calibrated-opus.html)
- **Few labels are enough.** M2: calibrated Haiku beats the better fitted model trained on the same few people, from n = 25 (-0.0060, sd 0.0024 over 5 draws) to n = 500; [0618](2026-12-03-0618-llm-counts-calibrated-labelled25-draw0.html). M3: Opus calibrated on 250 labelled people beats LightGBM on all 2,298: -0.0006 [-0.0010, -0.0002], one draw only (at 100 labels Opus's draws spread with sd 0.0004, so this needs 5 draws before it is a result); [1406](2026-12-03-1406-llm-counts-calibrated-opus-labelled250-draw0.html)
- **LoRA Qwen3-8B beats LightGBM**: -0.0006 [-0.0010, -0.0002]; AUC per category +0.0065 [+0.0027, +0.0101]. [0701](2026-12-03-0701-lora-counts-calibrated-qwen8b.html). The no-LLM control (event encoder + head) ranks like it, AUC per category +0.0062 [+0.0023, +0.0103], and is level on Brier, +0.0001 [-0.0004, +0.0006] (its named +0.0005 level check missed by 0.0001). [0703](2026-12-03-0703-event-encoder-head-calibrated.html)
- **Search winner: ranking held, Brier failed.** vs 1536: AUC per category +0.0100 [+0.0071, +0.0134], held; Brier +0.0002 [-0.0001, +0.0006], failed. [3 Dec 1200](2026-12-03-1200-llm-search-winner-calibrated.html)
- **REES46 blind repeat did not hold**: +0.0000 [-0.0000, +0.0001] vs its parent 0750. [0751](2026-12-03-0751-rees46-1115-llm-store-counts-persistence-level.html)
- **Calibration, not the persona, is the bottleneck.** The wins gain ranking and lose calibration against their bar (LightGBM for 0722 and 0701, 1536 for 3 Dec 1200): MCB (calibration error, + is worse) +0.0002 [+0.0000, +0.0003] for [0722](2026-12-03-0722-llm-counts-calibrated-opus.html), +0.0002 [+0.0000, +0.0004] for [0701](2026-12-03-0701-lora-counts-calibrated-qwen8b.html), +0.0003 [+0.0001, +0.0004] for [3 Dec 1200](2026-12-03-1200-llm-search-winner-calibrated.html).

### Every node of the push (2 Dec)

Brier change, this minus its parent, on all 2,223 test people, 95% interval from resampling people; n.s. = the interval crosses 0.
Calibrated = per-category Platt + own rate (1536's calibration). Ranking change = gap.py DSC (Brier's discrimination part, + is better)
and AUC mean per category, raw node / calibrated node. Diagnostic only: nothing here picks a next plan.

| idea | raw change (vs its raw parent) | calibrated change (vs 1536) | ranking change: DSC, AUC per category (raw / calibrated) |
|---|---|---|---|
| **Counts persona** (one line per asked category, instead of a summary) | -0.0048 [-0.0059, -0.0038], [1533](2026-12-02-1533-llm-history-counts-all.html) vs 0941 | the base: 0.0832, ties LightGBM 0.0829 | DSC +0.0044 [+0.0038, +0.0052], AUC +0.0147 [+0.0062, +0.0224] / calibration on top ([1536](2026-12-02-1536-llm-history-counts-calibrated.html) vs 1533): DSC +0.0018 [+0.0016, +0.0022], AUC +0.0131 [+0.0099, +0.0162] |
| Last year's same 84 days | -0.0012 [-0.0017, -0.0008], [1541](2026-12-02-1541-llm-history-counts-lastyear.html) | -0.0002 [-0.0004, -0.0000], [1545](2026-12-02-1545-llm-history-lastyear-calibrated.html) | DSC +0.0005 [+0.0001, +0.0007], AUC +0.0005 [-0.0033, +0.0043] n.s. / DSC +0.0002 [+0.0000, +0.0005], AUC +0.0008 [-0.0014, +0.0028] n.s. |
| 5 similar open people (neighbours) | -0.0016 [-0.0021, -0.0012], [1546](2026-12-02-1546-llm-neighbours-counts.html) | -0.0001 [-0.0003, +0.0001] n.s., [1548](2026-12-02-1548-llm-neighbours-counts-calibrated.html) | DSC -0.0000 [-0.0003, +0.0003] n.s., AUC +0.0028 [-0.0016, +0.0071] n.s. / DSC +0.0001 [-0.0001, +0.0004] n.s., AUC +0.0030 [+0.0003, +0.0058] |
| Raw dated purchase list | -0.0030 [-0.0038, -0.0021], [1537](2026-12-02-1537-llm-raw-history.html) | -0.0002 [-0.0005, +0.0001] n.s., [1539](2026-12-02-1539-llm-raw-history-calibrated.html) | DSC +0.0001 [-0.0004, +0.0006] n.s., AUC -0.0104 [-0.0159, -0.0050] / DSC +0.0002 [-0.0001, +0.0005] n.s., AUC -0.0053 [-0.0087, -0.0022] (worse ranking) |
| Item titles | -0.0010 [-0.0014, -0.0005], [1538](2026-12-02-1538-llm-history-titles.html) | not run (stopped by rule) | DSC -0.0001 [-0.0005, +0.0001] n.s., AUC +0.0001 [-0.0037, +0.0040] n.s. / - |
| Mean of 5 samples | -0.0005 [-0.0007, -0.0003], [1540](2026-12-02-1540-llm-history-counts-mean5.html) | -0.0001 [-0.0002, -0.0000], [1551](2026-12-02-1551-llm-counts-mean5-calibrated.html) (mean of 5 answers, bar 0.001) | DSC +0.0004 [+0.0003, +0.0006], AUC +0.0044 [+0.0023, +0.0063] / DSC +0.0001 [-0.0000, +0.0002] n.s., AUC +0.0018 [+0.0006, +0.0031] |
| Base rates in the prompt (summary persona) | +0.0005 [-0.0005, +0.0015] n.s., [1542](2026-12-02-1542-llm-history-summary-baserate.html) vs 0941 | not run | DSC +0.0017 [+0.0011, +0.0023], AUC -0.0034 [-0.0102, +0.0034] n.s. / - (calibration worse: MCB +0.0022 [+0.0017, +0.0028]) |
| Neighbours on the summary persona | -0.0031 [-0.0039, -0.0024], [1543](2026-12-02-1543-llm-neighbours.html) vs 0941 | via 1548 above | DSC +0.0007 [+0.0002, +0.0013], AUC -0.0037 [-0.0105, +0.0037] n.s. / - |
| Qwen3-1.7B base (GPU, P(yes)) instead of Haiku | - | +0.0019 [+0.0015, +0.0023] (worse), [1549](2026-12-02-1549-llm-counts-calibrated-qwen.html) | - / DSC -0.0015 [-0.0020, -0.0012], AUC -0.0132 [-0.0168, -0.0099] (MCB +0.0003 [+0.0002, +0.0005]: mostly ranking, worse) |
| Qwen3-8B-Base (GPU, AWS L4) instead of Qwen3-1.7B | - | +0.0015 [+0.0011, +0.0018] (worse), [0700](2026-12-03-0700-llm-counts-calibrated-qwen8b.html); vs 1549: -0.0004 [-0.0006, -0.0003], failed (bar 0.001) | - / vs 1549: DSC +0.0005 [+0.0003, +0.0008], AUC -0.0001 [-0.0024, +0.0024] n.s.; vs LightGBM 1110: +0.0018 [+0.0011, +0.0023], AUC per category -0.0214 [-0.0273, -0.0162] |
| LoRA fine-tune of Qwen3-8B on open people at earlier fake cutoffs | - | -0.0009 [-0.0012, -0.0006] (better), [0701](2026-12-03-0701-lora-counts-calibrated-qwen8b.html); vs 0700: -0.0023 [-0.0028, -0.0019], held | - / vs 0700: DSC +0.0021 [+0.0017, +0.0025], AUC per category +0.028 [+0.023, +0.033]; vs LightGBM 1110: -0.0006 [-0.0010, -0.0002], AUC per category +0.0065 [+0.0027, +0.0101]; vs Opus 0722: +0.0003 [+0.0001, +0.0006] |
| Event encoder + linear head, no LLM (User-LLM control) instead of LightGBM | - | [0703](2026-12-03-0703-event-encoder-head-calibrated.html) vs LightGBM 1110: +0.0001 [-0.0004, +0.0006], held (no more than 0.001 worse); named level check (+0.0005) failed by 0.0001 | vs 1110: MCB +0.0003 [+0.0001, +0.0005], AUC per category +0.0062 [+0.0023, +0.0103]; vs LoRA 0701: +0.0007 [+0.0003, +0.0010], AUC per category -0.0003 n.s.; 0 USD, 7 min local GPU |
| Survey demographics (age, income, state, household...) | not run (calibrated directly) | -0.0000 [-0.0002, +0.0002] n.s., [1550](2026-12-02-1550-llm-counts-demographics-calibrated.html) | - / DSC +0.0000 [-0.0002, +0.0002] n.s., AUC -0.0018 [-0.0043, +0.0006] n.s. |
| Sonnet instead of Haiku (test-500) | - | -0.0009 [-0.0015, -0.0003], [1553](2026-12-02-1553-llm-counts-calibrated500-test500-sonnet.html) vs Haiku [1552](2026-12-02-1552-llm-counts-calibrated500-test500.html) on the same 500 (bar 0.0021) | - / DSC +0.0010 [+0.0003, +0.0017], AUC +0.0055 [-0.0006, +0.0115] n.s. (MCB +0.0001 [-0.0003, +0.0005] n.s.: all ranking) |

**Reading.** Every idea on top of the counts persona lowered raw Brier (by 0.0005 to 0.0030), and almost all of that was
calibration (MCB): after 1536's calibration none is above -0.0002, far under the 0.001 bar. Only small real ranking gains:
mean of 5 samples (raw AUC +0.0044 [+0.0023, +0.0063], after calibration +0.0018 [+0.0006, +0.0031]) and neighbours (calibrated, AUC +0.0030 [+0.0003, +0.0058]). The one change that moved ranking more than calibration is the model: Sonnet over Haiku, -0.0009 on 500 people, real but under the test-500 bar;
the small local Qwen3-1.7B lost ranking ([1549](2026-12-02-1549-llm-counts-calibrated-qwen.html), +0.0019 [+0.0015, +0.0023])
(against LightGBM 1110 on the same 500, diagnostic: Haiku 1552 +0.0011 [+0.0002, +0.0021], DSC -0.0014 [-0.0024, -0.0004], AUC per category -0.0123 [-0.0218, -0.0028];
Sonnet 1553 +0.0003 [-0.0006, +0.0012] n.s., DSC -0.0005 [-0.0014, +0.0005] n.s., AUC per category -0.0068 [-0.0171, +0.0026] n.s.: Sonnet closes most of Haiku's ranking gap, but is level with LightGBM, not above). The gains that lasted were the counts persona
itself and the calibration: 0941 to 1536 is -0.0095 in total, reaching LightGBM.
Stacking with LightGBM (parent 1110, so not in the table): the LLM as a feature +0.0000 [-0.0001, +0.0002] n.s. ([1534](2026-12-02-1534-lightgbm-plus-llm.html)), from
the counts persona -0.0002 [-0.0004, -0.0000] more ([1544](2026-12-02-1544-lightgbm-plus-llm-counts.html), 0.0828, the only node below LightGBM, by a hair);
the logit blend -0.0001 [-0.0002, +0.0001] n.s. ([1535](2026-12-02-1535-lightgbm-blend-llm.html)). The no-LLM kNN control on the same neighbours lost to Haiku by
+0.0039 [+0.0029, +0.0049], all ranking ([1547](2026-12-02-1547-knn-neighbours.html)).

**Not tried:** B7 retrieved log of the asked categories; B8 anthology persona, calibrated; A8 LightGBM started from the LLM logit;
C3 Haiku + Sonnet + Qwen ensemble; A3 isotonic calibration (dropped); the calibrated child of titles (B5)
(stopped by rule); Sonnet or a larger model on all test people.

Goal (Tuna): find something meaningful in Persona injection. The bar: LightGBM on purchase history, Brier **0.0829** (1110, all test people).
Best LLM so far: Haiku + history summary + Platt calibration on 500 open people, **0.0893** (1021). The gap is 0.006.

Two questions drive the list:
1. **Can the LLM reach LightGBM** once it sees what LightGBM sees (per-category counts and recency) and is calibrated well?
2. **Does the LLM add anything to LightGBM** (stacking), or only repeat it?

Rules as in CONTRACT: plan and hypothesis before the run, one setup change per node, calibration fitted on open people only (2,298 fully observed), test people only through run.py.
Haiku 5.5 by default. What we can see (omega-verification): on all test people a paired Brier change of about **0.001** when the LLM answers are the same (calibration nodes, group A), but about **0.004** between two single LLM runs (run-to-run noise, sd 0.0009 per run with the history persona); 3 repeats bring that to about 0.0027. Top-10% hit rate: about 0.02 on all test people.
So group A nodes set min_change 0.001, group B nodes 0.004 (or 3 repeats where the expected gain is smaller).

**New bar (omega-main, 2 Dec, after 1540; plans written from now on only, earlier verdicts stay):** min_change for nodes on a
personal persona (counts based) = max(3 x run-to-run sd, 0.001), never below 0.001. Run-to-run sd of Brier between single runs:

| persona | sd | runs | people | source |
|---|---|---|---|---|
| history_counts | 0.00007 | 5 | 2,223 | [1540](2026-12-02-1540-llm-history-counts-mean5.html) |
| history_summary | 0.0009 (about 0.0002 scaled to 2,223, not measured) | 3 | 100 | [0034](2026-12-02-0034-llm-history-summary-noise-100.html) |
| empty | 0.0059 | 20 | 2,223 | [1020](2026-12-02-1020-llm-empty-all-r20.html) |
| empty | 0.0049 | 5 | 500 | [0031](2026-12-02-0031-llm-empty-500.html) |

So personal-persona nodes on test-all: 3 x sd is about 0.0002, the floor decides: **min_change 0.001** (no lower tier). On test-500: x 2.1, 0.0021. Empty-persona nodes keep the repeats rule (their sd does not shrink with people).

### Which bar judged each node (min_change in its plan.json)

A plan's bar is fixed before its run and never changed afterwards. Negative = "no more than this much worse" (a match check).

| Bar | Nodes |
|---|---|
| **0.004, the old bar for new LLM answers on test-all** | 2 Dec 1021, 1533, 1536, 1537, 1538, 1539, 1541 |
| **0.001** | 2 Dec 1202, 1530-1532, 1534, 1535, 1542-1551; 3 Dec 0635-0654, 0700, 0701, 0702 (never ran), 0711, 0712, 0722-0726, 3 Dec 1200 |
| **-0.001** (match within 0.001) | 2 Dec 1100, 1111, 1552; 3 Dec 0601-0634, 0703, 1400-1413 |
| 0.0021 (the 0.001 rule on 500 test people) | 2 Dec 1553; 3 Dec 0710, 0720, 0721 |
| 0.0002 (REES46, base rate 0.0064) | 3 Dec 0741-0747, 0749-0751 |
| older bars, 500-people or repeats rule (0.002 to 0.039; -0.005; -0.002; 0.0003) | 2 Dec 0030-0049, 0525-0527, 0830, 0905, 0906, 0930, 0940-0945, 1020, 1022, 1030, 1031, 1110, 1112, 2 Dec 1200, 1201, 1540 |
| none (baselines) | 2 Dec 0027; 3 Dec 0740, 0748 |

Under 0.001 instead of 0.004 (diagnostic only; the recorded verdicts stand): 1021 inconclusive -> held, 1537 failed -> held,
1541 failed -> held, 1538 failed -> inconclusive. 1533 and 1536 stay held; 1539 stays failed.

Columns: **cost** = new API spend (cached answers are free), **min** = wall-clock, **status** = what happened (2 Dec, 20:14).

## A. Calibration of the answers we already have (cheap, fast)

| # | name | parent | question | expected | cost | min | prio | status |
|---|---|---|---|---|---|---|---|---|
| A1 | llm-history-summary-calibrated-allopen | 1021 | Does fitting Platt on all 2,298 open people instead of 500 help? | small, ~-0.0005 | 0.6 | 12 | 1 | failed: [1530](2026-12-02-1530-llm-history-summary-calibrated-allopen.html) |
| A2 | ...-calibrated-percategory | A1 | Does one Platt fit per category (shrunk to the pooled fit) beat one fit for all? | -0.001 to -0.002 | 0 | 3 | 1 | held: [1531](2026-12-02-1531-llm-history-summary-calibrated-percategory.html) |
| A3 | ...-calibrated-isotonic | A1 | Does isotonic beat the 2-parameter fit? | ~0 (Platt is enough) | 0 | 3 | 3 | dropped: low prio; isotonic removed (d77c333) |
| A4 | ...-shrunk-to-own-rate | A1 | Mixing the calibrated LLM with the person's own past rate per category (weight fit on open): better? | -0.002, toward LightGBM | 0 | 3 | 1 | held: [1532](2026-12-02-1532-llm-history-summary-calibrated-own-rate.html) |
| A5 | lightgbm-plus-llm | 1110 | Stacking: LightGBM with the LLM probability as one more feature; one self-contained predictor that gets LLM answers for open people at a fake cutoff and fits there (run.py unchanged, no test labels). Does the LLM add signal? | -0.000 to -0.002; the key yes/no for the whole push | 0.7 | 25 | 1 | failed: [1534](2026-12-02-1534-lightgbm-plus-llm.html) |
| A5b | lightgbm-plus-llm-counts | A5 (1534) | Exception (omega-main): the same stacking with the LLM feature from the counts persona (B1 answers). If it fails, stacking is closed for good | -0.0002 to -0.0005 (bar 0.001) | 0 (cached) | 10 | 1 | failed by rule: [1544](2026-12-02-1544-lightgbm-plus-llm-counts.html) (-0.0002 [-0.0004, -0.0000] vs 1534; DSC +0.0002 [+0.0000, +0.0004], AUC per category -0.0027 [-0.0046, -0.0009]); stacking closed |
| A6 | llm-history-summary-mean5 | 0941 | Does the mean of 5 samples (the only logprob proxy on Haiku) order people better? | -0.002, top-10% up | 2.8 | 30 | 2 | failed by rule: [1540](2026-12-02-1540-llm-history-counts-mean5.html) (-0.0005 [-0.0007, -0.0003] vs 1533, bar 0.002; DSC +0.0004 [+0.0003, +0.0006], AUC per category +0.0044 [+0.0023, +0.0063]: a small real ranking gain); calibrated child [1551](2026-12-02-1551-llm-counts-mean5-calibrated.html) failed (-0.0001 [-0.0002, -0.0000] vs 1536, bar 0.001; MCB -0.0000 [-0.0001, +0.0001], DSC +0.0001 [-0.0000, +0.0002], AUC per category +0.0018 [+0.0006, +0.0031]: the ranking gain shrinks but stays real; 2.59 USD new) |
| A7 | lightgbm-blend-llm | 1110 | Blend: w x LightGBM + (1-w) x calibrated LLM in logit space, w fit on open people (Halawi et al. 2024: blending beat both parts) | -0.001 to -0.003 | 0 after A5's open answers | 5 | 1 | failed: [1535](2026-12-02-1535-lightgbm-blend-llm.html); stacking branch stopped |
| A8 | lightgbm-llm-init | A5 | LightGBM starting from the LLM logit as its base score instead of a feature (LLM-Boost 2025) | ~= A5 | 0 | 10 | 3 | not run (stacking branch stopped) |

## B. Persona text that carries more signal (new Haiku answers)

| # | name | parent | question | expected | cost | min | prio | status |
|---|---|---|---|---|---|---|---|---|
| B1 | llm-history-counts-all | 0941 | Persona with one line per asked category (count, last date, days since, typical gap) instead of top-8: closer to LightGBM? | -0.004 raw; the biggest single lever | 0.8 | 12 | 1 | held: [1533](2026-12-02-1533-llm-history-counts-all.html) |
| B2 | llm-history-counts-calibrated | B1 | Same calibration as the best of A on top of B1 | below 0.087, maybe near 0.083 | 0.7 | 15 | 1 | held: [1536](2026-12-02-1536-llm-history-counts-calibrated.html), ties LightGBM |
| B3 | llm-history-counts-lastyear | B1 | Adding what they bought in the same 84 days one year earlier (season + refill habit) | -0.001 (3 repeats to see it: 2.4 USD) | 0.8 | 12 | 2 | failed by rule: [1541](2026-12-02-1541-llm-history-counts-lastyear.html) (-0.0012 [-0.0017, -0.0008] vs 1533, bar 0.004; MCB -0.0008, DSC +0.0005 [+0.0001, +0.0007], AUC per category +0.0005 [-0.0033, +0.0043]: mostly calibration) |
| B3b | llm-history-lastyear-calibrated | 1536 | Same calibration as 1536 (per-category Platt + own rate): does the last-year line beat the per-category lines alone? | about -0.0004 | 0.7 | - | - | failed: [1545](2026-12-02-1545-llm-history-lastyear-calibrated.html) (-0.0002 [-0.0004, -0.0000] vs 1536, bar 0.001; MCB +0.0000, DSC +0.0002 [+0.0000, +0.0005], AUC per category +0.0008 [-0.0014, +0.0028]) |
| B4 | llm-history-summary-baserate | 0941 | Telling the model each category's average rate in the prompt (anchor) instead of calibrating afterwards | -0.004 raw, ~= Platt | 0.7 | 10 | 2 | failed: [1542](2026-12-02-1542-llm-history-summary-baserate.html) (+0.0005 [-0.0005, +0.0015] vs 0941; MCB +0.0022 [+0.0017, +0.0028] worse, DSC +0.0017 [+0.0011, +0.0023], AUC pooled +0.017, per category -0.003 [-0.010, +0.003]) |
| B5 | llm-history-titles | B1 | Adding item titles of repeated and recent buys (brand, pack size: refill cycles) | -0.001, top-10% up (needs 3 repeats to see) | 1.2 | 15 | 3 | failed by rule: [1538](2026-12-02-1538-llm-history-titles.html) (real -0.0010, calibration only, gap.py vs 1533); titles stopped, calibrated child not run |
| B6 | llm-neighbours | 0941 | Few-shot: 5 similar open people and what they bought next (kNN on history, open only) | -0.003, risk of copying | 1.0 | 15 | 2 | held: [1543](2026-12-02-1543-llm-neighbours.html) (-0.0031 [-0.0039, -0.0024] vs 0941, bar 0.001; MCB -0.0024 [-0.0028, -0.0020], DSC +0.0007 [+0.0002, +0.0013], AUC per category -0.004 [-0.011, +0.004]: mostly calibration) |
| B6b | llm-neighbours-counts | 1533 | The 5 similar open people added to the counts persona, uncalibrated: lower Brier? | -0.0015 | 0.7 | - | - | held: [1546](2026-12-02-1546-llm-neighbours-counts.html) (-0.0016 [-0.0021, -0.0012] vs 1533, bar 0.001; MCB -0.0017 [-0.0020, -0.0014], DSC -0.0000 [-0.0003, +0.0003], AUC per category +0.003 [-0.002, +0.007]: all calibration) |
| B6c | knn-neighbours | 1543 | Control: does Haiku with the neighbours persona beat a kNN on the same neighbours, no LLM? | tie with 1543 | 0 | - | - | held: [1547](2026-12-02-1547-knn-neighbours.html), Haiku beats the no-LLM control (control +0.0039 [+0.0029, +0.0049]; control DSC -0.0044, AUC per category -0.104: the gap is ranking) |
| B6d | llm-neighbours-counts-calibrated | 1536 | Same calibration as 1536: do the 5 neighbours on the counts persona beat the counts persona alone? | about -0.0007 | 0.7 | - | - | failed: [1548](2026-12-02-1548-llm-neighbours-counts-calibrated.html) (-0.0001 [-0.0003, +0.0001] vs 1536, bar 0.001; MCB +0.0000 [-0.0001, +0.0001], DSC +0.0001 [-0.0001, +0.0004], AUC per category +0.0030 [+0.0003, +0.0058]: a small real ranking gain, too small for Brier) |
| B7 | llm-retrieved-log | 0941 | Raw purchases of the asked categories only (old LogRetrieved) instead of a summary | ~0 vs B1 | 1.0 | 12 | 3 | not run |
| B8 | llm-anthology-calibrated | 0944 | Anthology already reached 0.113 uncalibrated; calibrated, does demographics plus story beat history alone? | -0.015 vs 0944, still above 1021 | 0.7 | 12 | 3 | not run |
| B9 | llm-raw-history | 0941 | The person's purchases of each asked category as a dated list (no prose); a 2026 study found raw history beat a narrative summary in every cell | -0.002 vs B1 | 1.2 | 15 | 2 | failed by rule: [1537](2026-12-02-1537-llm-raw-history.html) (real -0.0030); calibrated child [1539](2026-12-02-1539-llm-raw-history-calibrated.html) failed (-0.0002 [-0.0005, +0.0001] vs 1536; DSC +0.0002 [-0.0001, +0.0005], AUC per category -0.0053 [-0.0087, -0.0022]); raw_history stopped |
| B10 | llm-counts-demographics-calibrated | 1536 | Same calibration as 1536: do the person's survey demographics added to the counts persona lower Brier? | about 0 (-0.0003 to +0.0003) | 1.45 | - | - | failed: [1550](2026-12-02-1550-llm-counts-demographics-calibrated.html) (-0.0000 [-0.0002, +0.0002] vs 1536, bar 0.001; MCB -0.0000 [-0.0001, +0.0001], DSC +0.0000 [-0.0002, +0.0002], AUC per category -0.0018 [-0.0043, +0.0006]: nothing moved) |

## C. Bigger model and open weights (only where A/B show a gain)

| # | name | parent | question | expected | cost | min | prio | status |
|---|---|---|---|---|---|---|---|---|
| C1 | best-B-sonnet-500 | best B node on test-500 | Does Sonnet read the per-category persona better (1031: +0.0018 on the summary)? | -0.002 | 2.5 | 10 | 3 | done: Haiku reference [1552](2026-12-02-1552-llm-counts-calibrated500-test500.html) (1536's setup on test-500, 500-person fit, 0 USD) held: +0.0001 [-0.0000, +0.0003] vs 1536 on the same 500, MCB -0.0001 [-0.0003, +0.0001], DSC -0.0002 [-0.0004, +0.0000], AUC per category +0.0001 [-0.0003, +0.0004]; Sonnet: failed by rule [1553](2026-12-02-1553-llm-counts-calibrated500-test500-sonnet.html) (-0.0009 [-0.0015, -0.0003] vs 1552, bar 0.0021; MCB +0.0001 [-0.0003, +0.0005], DSC +0.0010 [+0.0003, +0.0017], AUC per category +0.0055 [-0.0006, +0.0115]: a real gain, all ranking; 2.96 USD) |
| C4 | opus-500 | [1552](2026-12-02-1552-llm-counts-calibrated500-test500.html) | Does Opus 5.5 read the counts persona better than Haiku and Sonnet (test-500, 500-person fit)? | -0.002 | 6 | 15 | 3 | inconclusive at bar 0.0021: [0710](2026-12-03-0710-llm-counts-calibrated500-test500-opus.html) -0.0018 [-0.0026, -0.0010] vs 1552 on the same 500; MCB +0.0001 [-0.0003, +0.0004], DSC +0.0018 [+0.0010, +0.0027], AUC per category +0.0139 [+0.0072, +0.0211], log loss -0.0059 [-0.0085, -0.0034]: a real gain, all ranking; 5.95 USD. Diagnostic: vs Sonnet 1553 -0.0009 [-0.0014, -0.0003], DSC +0.0008 [+0.0003, +0.0015], AUC per category +0.0084 [+0.0022, +0.0153]; vs LightGBM 1110 on the same 500 -0.0006 [-0.0015, +0.0002] n.s., DSC +0.0004 [-0.0005, +0.0013] n.s., AUC per category +0.0016 [-0.0061, +0.0091] n.s.: the first LLM node level with or ahead of LightGBM on its point, not significant |
| C3 | ensemble-haiku-sonnet-qwen | best calibrated B node | Trimmed mean in logit space of Haiku, Sonnet (500) and Qwen, then Platt (Wisdom of the Silicon Crowd 2024) | -0.001 | 0 if C1/C2 ran | 5 | 3 | not run |
| C2 | numbers-as-text-history-counts | 0830 | Base model (Qwen3-1.7B, GPU, free) reading the B1 persona, calibrated | ~0.090 | 0 (GPU) | 45 | 3 | failed: [1549](2026-12-02-1549-llm-counts-calibrated-qwen.html) (parent 1536: 0.0851, +0.0019 [+0.0015, +0.0023], bar 0.001; MCB +0.0003 [+0.0002, +0.0005], DSC -0.0015 [-0.0020, -0.0012], AUC per category -0.0132 [-0.0168, -0.0099]: the small local model ranks worse; 0 USD) |
| C5 | [0700](2026-12-03-0700-llm-counts-calibrated-qwen8b.html) | [1549](2026-12-02-1549-llm-counts-calibrated-qwen.html) | Qwen3-8B-Base instead of Qwen3-1.7B-Base (open weights, counts persona, 1536's calibration) | - | 0.82 | - | - | failed at bar 0.001: -0.0004 [-0.0006, -0.0003]; DSC +0.0005 [+0.0003, +0.0008], AUC per category -0.0001 n.s.; Brier 0.0847, still above Haiku 1536 (0.0832) |
| C6 | [0701](2026-12-03-0701-lora-counts-calibrated-qwen8b.html) | [0700](2026-12-03-0700-llm-counts-calibrated-qwen8b.html) | LoRA fine-tune of Qwen3-8B-Base on open people at earlier fake cutoffs (Centaur style), same persona and calibration | - | 3.38 (GPU, L4, 3.9 h) | - | - | **held**: -0.0023 [-0.0028, -0.0019]; DSC +0.0021 [+0.0017, +0.0025], AUC per category +0.028 [+0.023, +0.033], MCB -0.0002. Brier 0.0824. Diagnostics: vs Haiku 1536 -0.0009 [-0.0012, -0.0006]; vs LightGBM 1110 -0.0006 [-0.0010, -0.0002] (DSC +0.0008, AUC per category +0.0065 [+0.0027, +0.0101]); vs Opus 0722 +0.0003 [+0.0001, +0.0006]: a fine-tuned open 8B model beats LightGBM and Haiku, short of Opus |

## D. 3 Dec push: bigger models on all test people, and how many labelled people (M2)

Each row: verdict by the plan's own bar, Brier vs parent with gap.py's split (paired people bootstrap, all 2,223 test people unless said), and the diagnostic against LightGBM 1110.

| # | node | parent | question | bar | status |
|---|---|---|---|---|---|
| D1 | [0722](2026-12-03-0722-llm-counts-calibrated-opus.html) | 1536 | Opus 5.5 instead of Haiku, same persona and calibration | 0.001 | **held**: -0.0012 [-0.0015, -0.0009]; MCB +0.0002 [+0.0001, +0.0003], DSC +0.0014 [+0.0010, +0.0017], AUC per category +0.0177 [+0.0142, +0.0217]. Pre-registered vs LightGBM 1110: **-0.0009 [-0.0013, -0.0005], holds** (0.0820 vs 0.0829; DSC +0.0011, AUC per category +0.0097 [+0.0062, +0.0136]): the first node below LightGBM on all test people; 26.91 USD |
| D2 | [0711](2026-12-03-0711-llm-counts-calibrated-sonnet.html) | 1536 | Sonnet 5.5 instead of Haiku | 0.001 | failed by rule: -0.0005 [-0.0008, -0.0003]; DSC +0.0007, AUC per category +0.0047 [+0.0013, +0.0082]. vs 1110: -0.0003 [-0.0007, +0.0002] n.s.: level with LightGBM. Opus - Sonnet: -0.0007 [-0.0009, -0.0004]; 13.39 USD |
| D3 | [0726](2026-12-03-0726-llm-ensemble-haiku-sonnet-opus-calibrated-rerun.html) (rerun of [0725](2026-12-03-0725-llm-ensemble-haiku-sonnet-opus-calibrated.html) on the committed predictor, identical predictions) | 1536 | Mean in logit space of Haiku, Sonnet and Opus answers, calibrated | 0.001 | inconclusive: -0.0009 [-0.0011, -0.0007]; DSC +0.0010, AUC per category +0.0121. Pre-registered vs 1110: -0.0006 [-0.0010, -0.0002], holds; but vs Opus alone (0722) +0.0003 [+0.0001, +0.0005], AUC per category -0.0057: the ensemble is worse than Opus alone; 0 USD new (reused answers) |
| D4 | [0723](2026-12-03-0723-lightgbm-plus-llm-counts-opus.html) | 1544 | Stacking: LightGBM plus the Opus answer as a feature | 0.001 | failed by rule: -0.0005 [-0.0007, -0.0003]; DSC +0.0005, AUC per category +0.0083 [+0.0057, +0.0111]. vs 1110: -0.0006 [-0.0009, -0.0004], AUC per category +0.0095 [+0.0070, +0.0124] (0 USD new) |
| D5 | [0712](2026-12-03-0712-lightgbm-plus-llm-counts-sonnet.html) | 1544 | Stacking with the Sonnet answer | 0.001 | failed: -0.0000 [-0.0002, +0.0002]. vs 1110: -0.0002 [-0.0004, +0.0000] n.s., AUC per category +0.0028 [+0.0009, +0.0049] (0 USD new) |
| D6 | [0720](2026-12-03-0720-llm-counts-calibrated500-test500-sonnet-effort-medium.html) | 1553 | Sonnet at effort medium instead of low (test-500) | 0.0021 | failed: +0.0002 [-0.0000, +0.0005]; AUC per category -0.0017 n.s.: more thinking does not help |
| D7 | [0721](2026-12-03-0721-llm-counts-calibrated500-test500-sonnet-effort-high.html) | 1553 | Sonnet at effort high | 0.0021 | failed: +0.0001 [-0.0001, +0.0004]; AUC per category +0.0002 n.s. |
| D8 | [0724](2026-12-03-0724-llm-anthology-calibrated.html) | 1536 | Anthology backstory persona with 1536's calibration | 0.001 | failed: +0.0014 [+0.0010, +0.0018] worse; DSC -0.0012, though AUC per category +0.0047 [+0.0015, +0.0081] |
| M2 | 0601-0654 | 1110 / 1536 | With n labelled open people, does the calibrated LLM beat a model fitted on the same n (the better of LightGBM and simple_logit at each n)? | - | the calibrated Haiku LLM wins at every n from 25 to 500 on every draw; LLM - better bar: n=25 -0.0060 (sd 0.0024, vs simple), n=100 -0.0030 (sd 0.0006, vs simple), n=500 -0.0018 [-0.0025, -0.0012] (vs LightGBM); at all 2,298 labelled people level (1536 - 1110 +0.0003 [-0.0002, +0.0007]). **Below n = 2,298 labelled people the calibrated LLM beats both.** Full table below |


### M2: how many labelled people a fitted model needs to catch the calibrated LLM

Brier difference on all test people (below 0 = the first is better). n = 25, 50, 100: mean over 5 draws of n people (sd over draws; every draw has the same sign). n = 250, 500, all: one draw, 95% people-bootstrap interval. simple = simple_logit. The last three columns: LLM minus the better of LightGBM and simple at that n.

| n labelled | LLM - LightGBM | LLM - simple | LightGBM - simple | better bar | LLM - better bar | DSC | AUC per category |
|---|---|---|---|---|---|---|---|
| 25 | -0.0200 (sd 0.0041) | -0.0060 (sd 0.0024) | +0.0140 (sd 0.0044) | simple | **-0.0060** | +0.0057 | +0.086 |
| 50 | -0.0133 (sd 0.0024) | -0.0044 (sd 0.0017) | +0.0089 (sd 0.0019) | simple | **-0.0044** | +0.0041 | +0.078 |
| 100 | -0.0087 (sd 0.0016) | -0.0030 (sd 0.0006) | +0.0057 (sd 0.0018) | simple | **-0.0030** | +0.0028 | +0.064 |
| 250 | -0.0032 [-0.0039, -0.0026] | -0.0025 [-0.0032, -0.0019] | +0.0007 [-0.0001, +0.0015] | simple | **-0.0025** | +0.0023 [+0.0018, +0.0030] | +0.069 [+0.062, +0.077] |
| 500 | -0.0018 [-0.0025, -0.0012] | -0.0019 [-0.0025, -0.0014] | -0.0001 [-0.0008, +0.0006] | LightGBM | **-0.0018** | +0.0014 [+0.0009, +0.0019] | +0.003 [-0.002, +0.008] |
| all 2,298 | +0.0003 [-0.0002, +0.0007] | -0.0015 [-0.0021, -0.0011] | -0.0018 [-0.0024, -0.0013] | LightGBM | +0.0003 (level) | -0.0003 [-0.0007, +0.0001] | -0.008 [-0.013, -0.004] |

The calibrated LLM beats both fitted models at every n up to 500, on every draw. Only LightGBM on all 2,298 labelled people catches it (level on Brier, slightly better on AUC per category). simple_logit never catches it. LightGBM is worse than simple_logit up to n = 100 and better only with all labelled people. The LLM's calibration learns labels from the same n people (same draw as the fitted models, so each pair is matched); history-only inputs use all 2,298 open people.

### M3: how few labelled people the calibrated LLM needs to match LightGBM trained on all of them (the company question)

Grid fixed from the M2 table before any run (plans 1ab5dab); all answers cached, 0 USD. Only the calibration's labels come from n open people. Pre-registered checks (verification/m3.py, saved gaps): Amazon, this node - LightGBM 1110 with all 2,298 labelled people, "match" = upper end of the Brier interval at most +0.0005. REES46: the LLM against LightGBM fitted on the same n (interval below 0) and against persistence 0742 (interval contains 0).

| Node | Data, model | n labelled (draw) | vs parent (all labels), bar 0.001 worse | Check | Brier | DSC | AUC per category | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1401-1405 | Amazon, Opus | 100 (draws 0-4) | 4 held, 1 inconclusive (draw 3: +0.0011) | vs LightGBM-all 1110 | -0.0006, -0.0005, -0.0007, +0.0002, -0.0001 (upper ends -0.0002 to +0.0007) | +0.0005 to +0.0008, all above 0 | +0.007 to +0.009, all above 0 | **4 of 5 draws match** (draw 3 fails: +0.0002 [-0.0003, +0.0007]) |
| 1406 | Amazon, Opus | 250 | held, +0.0003 | vs 1110 | -0.0006 [-0.0010, -0.0002] | +0.0008 [+0.0004, +0.0013] | +0.0093 [+0.0057, +0.0129] | **held, beats** |
| 1407 | Amazon, Opus | 500 | held, +0.0003 | vs 1110 | -0.0009 [-0.0013, -0.0004] | +0.0009 [+0.0005, +0.0013] | +0.0097 [+0.0061, +0.0135] | **held, beats** |
| 1408 | Amazon, Opus | 1000 | held, +0.0000 | vs 1110 | -0.0009 [-0.0013, -0.0005] | +0.0010 [+0.0006, +0.0015] | +0.0096 [+0.0060, +0.0134] | **held, beats** |
| 1400 | Amazon, Haiku | 1000 | held, +0.0000 | vs 1110 | +0.0003 [-0.0001, +0.0007] | -0.0003 [-0.0008, +0.0001] | -0.0082 [-0.0127, -0.0041] | failed (upper end +0.0007; Haiku with all labels is the same, 1536) |
| 1412 | REES46, Haiku | 250 | held, -0.0001 | vs LightGBM same n 1410 | -0.0004 [-0.0007, -0.0001] | +0.0005 [+0.0003, +0.0007] | +0.309 [+0.223, +0.403] | **held** |
| 1412 | | | | vs persistence 0742 | -0.0001 [-0.0003, +0.0001] | +0.0003 [+0.0002, +0.0004] | +0.179 [+0.128, +0.229] | held (level) |
| 1413 | REES46, Haiku | 500 | held, -0.0000 | vs LightGBM same n 1411 | -0.0002 [-0.0005, +0.0001] | +0.0003 [+0.0001, +0.0004] | +0.240 [+0.156, +0.329] | failed (level) |
| 1413 | | | | vs persistence 0742 | -0.0000 [-0.0002, +0.0002] | +0.0003 [+0.0002, +0.0005] | +0.179 [+0.128, +0.229] | held (level) |
| 1410 / 1411 | REES46, LightGBM | 250 / 500 | held | vs persistence 0742 | +0.0003 [+0.0001, +0.0005] / +0.0002 [-0.0000, +0.0004] | -0.0002 / +0.0000 | -0.130 / -0.061 | reported (LightGBM on few labels is worse than persistence) |

**The company answer: Opus calibrated on 250 labelled customers beats LightGBM trained on all 2,298** (-0.0006 [-0.0010, -0.0002]); on 100 it matches on 4 of 5 draws. Haiku needs all the labels just to draw level, so the gain comes from the bigger model. On REES46, with 250 labels the LLM beats LightGBM fitted on the same 250 people; with 500 it is level; persistence (no labels) stays level with both.

### Few labels: one draw is not a result

Every interval on an M2 or M3 node resamples test people only. It leaves out which n labelled people were drawn, and that choice moves Brier more:
on Amazon the sd across draws is 1.5 to 5 times the people half-width. At 25 labels, Haiku's 5 draws run from +0.0005 to +0.0035 against 1536, with 2 held and 3 failed.
So a single draw's verdict, held or failed, is not a result. Read the spread below, and run at least 5 draws per n before calling one.

Brier per model and n across draws (all 2,223 test people; half-width = the mean half of a draw's people interval against its parent):

| model | n labelled | draws (nodes) | Brier, lowest to highest | sd across draws | people half-width | verdicts |
|---|---|---|---|---|---|---|
| LightGBM | 25 | 5 (0601-0605) | 0.0982 to 0.1103 | 0.0051 | 0.0014 | 5 failed |
| LightGBM | 50 | 5 (0606-0610) | 0.0936 to 0.1020 | 0.0032 | 0.0012 | 5 failed |
| LightGBM | 100 | 5 (0611-0615) | 0.0902 to 0.0940 | 0.0015 | 0.0010 | 5 failed |
| Haiku, calibrated | 25 | 5 (0618-0622) | 0.0837 to 0.0867 | 0.0012 | 0.0003 | 2 held, 3 failed |
| Haiku, calibrated | 50 | 5 (0623-0627) | 0.0837 to 0.0862 | 0.0010 | 0.0002 | 3 held, 1 failed, 1 inconclusive |
| Haiku, calibrated | 100 | 5 (0628-0632) | 0.0836 to 0.0847 | 0.0005 | 0.0002 | 3 held, 1 failed, 1 inconclusive |
| simple_logit | 25 | 5 (0636-0640) | 0.0892 to 0.0952 | 0.0025 | 0.0014 | 5 held |
| simple_logit | 50 | 5 (0641-0645) | 0.0872 to 0.1023 | 0.0066 | 0.0012 | 4 held, 1 inconclusive (draw 3, before the fit fix) |
| simple_logit | 100 | 5 (0646-0650) | 0.0859 to 0.1246 | 0.0170 | 0.0011 | 4 held, 1 failed (draw 3, before the fit fix) |
| Opus, calibrated | 100 | 5 (1401-1405) | 0.0823 to 0.0832 | 0.0004 | 0.0002 | 4 held, 1 inconclusive |
| one draw only, spread unknown | 250, 500, 1000 | 1 each: LightGBM 0616, 0617; Haiku 0633, 0634, 1400; simple_logit 0651, 0652; Opus 1406-1408; REES46 1410-1413 | - | - | - | - |

This touches the headline "Opus calibrated on 250 labels beats LightGBM-all" (1406). It is one draw. At 100 labels Opus's draws spread with sd 0.0004, the same size as its -0.0006 lead.
Before it counts as a result it needs 5 draws at n = 250. 0653 and 0654 rerun only draw 3 of simple_logit after the fix, so the fixed model has no spread either.

## E. REES46: a second store (open e-commerce events, cutoff 1 Nov 2019, 2,486 test people, base rate 0.0064)

Bar 0.0002 (base rate 0.0064). Item rows are not republished (CONTRACT): no persona examples or API calls on the site.

| # | Node | Parent | Change | Bar | Result |
|---|---|---|---|---|---|
| E1 | [0741](2026-12-03-0741-rees46-lightgbm.html) | 0740 constant | LightGBM on purchase counts | 0.0002 | held: 0.0058, -0.0004 [-0.0007, -0.0001] vs the constant |
| E2 | [0742](2026-12-03-0742-rees46-persistence.html) | 0740 constant | Persistence: each person's own past rate per category | 0.0002 | held: 0.0056, -0.0006 [-0.0008, -0.0004]; the best purchases-only bar so far |
| E3 | [0743](2026-12-03-0743-rees46-llm-store-counts-calibrated.html) | 0742 | Haiku, purchases-only counts persona (store wording), 1536's calibration | 0.0002 | inconclusive: +0.0000 [-0.0002, +0.0003], as expected before the run. Ranks much better: DSC +0.0003 [+0.0002, +0.0005], AUC per category 0.761 vs 0.582, +0.179 [+0.128, +0.229], top-10% hit rate +0.0048 [+0.0030, +0.0066]; calibration worse, MCB +0.0003 [+0.0002, +0.0005] (few positives per category for the Platt fit); 0.63 USD |
| E4 | [0744](2026-12-03-0744-rees46-llm-store-behaviour-calibrated.html) | 0743 | Adds browsing (views, carts) to the persona | 0.0002 | failed: +0.0002 [+0.0001, +0.0003] worse; DSC -0.0000 [-0.0001, +0.0000], AUC per category -0.002 [-0.052, +0.050] n.s., MCB +0.0001 [+0.0001, +0.0002]: browsing adds no ranking signal and costs calibration. vs persistence 0742: +0.0002 [-0.0001, +0.0005] n.s., AUC per category +0.177 [+0.121, +0.234]; 0.77 USD |
| E5 | [0746](2026-12-03-0746-rees46-llm-store-counts-isotonic.html) | 0743 | Isotonic instead of per-category Platt on the same Haiku answers (pooled, fitted on the 2,514 open people at the fake cutoff). Not blind: suggested by a test-people diagnostic (0743 vs 0742 after isotonic) | 0.0002 | failed: -0.0000 [-0.0001, +0.0000]. MCB -0.0001 [-0.0001, -0.0000] better, but DSC -0.0000, AUC pooled -0.017 [-0.027, -0.008] and top-10% -0.0028 worse (33 knots merge the ranking); log loss +0.0010 [+0.0004, +0.0017] (18 cells at exactly 1.0). vs persistence 0742: +0.0000 [-0.0002, +0.0002], MCB still +0.0003: calibration fitted at the fake cutoff does not carry to the test window. 0 USD (cached answers) |
| E6 | [0745](2026-12-03-0745-rees46-lightgbm-behaviour.html) | 0741 | LightGBM with views and cart adds as features | 0.0002 | inconclusive: -0.0002 [-0.0004, -0.0000]; browsing helps the trained model rank: AUC per category +0.126 [+0.064, +0.185], AUC pooled +0.057, top-10% +0.0032 [+0.0014, +0.0054]; MCB -0.0001, DSC +0.0000 n.s. (unlike the LLM, 0744). 0 USD |
| E7 | [0747](2026-12-03-0747-rees46-llm-store-counts-persistence-level.html) | 0743 | 0746's isotonic map, shifted in logit space so the mean prediction matches persistence's (0.0061, history only). Not blind: a second try after 0746's test diagnostic; the shift was chosen on open people (the buy rate falls week by week after the fit window) | 0.0002 | **held**: -0.0002 [-0.0004, -0.0001]; all from calibration: MCB -0.0003 [-0.0004, -0.0001], DSC -0.0000, AUC per category -0.0002 n.s. (0746's ranking). vs persistence 0742 (diagnostic): -0.0002 [-0.0004, -0.0000], DSC +0.0003 [+0.0001, +0.0004], AUC per category +0.179, MCB +0.0001: the first REES46 LLM node below persistence, at the edge of the interval; repeat on a fresh cutoff before calling it a finding. 0 USD Blind repeat at 15 Nov (E11, 0751): failed. |

Blind repeat of 0747 at a new cutoff (15 Nov 2019, window 15-28 Nov, fake cutoff 1 Nov, 2,463 test people); all four plans written before any run at this cutoff (2a3d98b).

| # | Node | Parent | Change | Bar | Result |
|---|---|---|---|---|---|
| E8 | [0748](2026-12-03-0748-rees46-1115-constant.html) | - | Constant (root at 15 Nov) | - | Brier 0.0075 |
| E9 | [0749](2026-12-03-0749-rees46-1115-persistence.html) | 0748 | Persistence | 0.0002 | held: 0.0069, -0.0006 [-0.0007, -0.0005]; DSC +0.0008, AUC per category 0.535 (many ties); the bar for 0751 |
| E10 | [0750](2026-12-03-0750-rees46-1115-llm-store-counts-calibrated.html) | 0749 | Haiku counts persona, calibrated as 0743 | 0.0002 | inconclusive: -0.0001 [-0.0003, +0.0001]; ranks better again (AUC per category 0.652 vs 0.535, +0.117 [+0.052, +0.165], top-10% +0.0032 [+0.0014, +0.0057]), DSC +0.0000 n.s.; 0.61 USD |
| E11 | [0751](2026-12-03-0751-rees46-1115-llm-store-counts-persistence-level.html) | 0750 | 0747's isotonic-persistence-level on 0750's answers (the blind test) | 0.0002 | **failed**: +0.0000 [-0.0000, +0.0001]; MCB -0.0001 n.s., but AUC pooled -0.033 [-0.043, -0.023] and log loss +0.0023 (the isotonic steps again). vs persistence 0749: -0.0001 [-0.0002, +0.0000] n.s. **0747 does not repeat blind**: on REES46 the calibrated LLM ranks far better than persistence but is level on Brier. 0 USD |

## F. Search loop: the single test confirmation

157 prompt variants tried on open people at a fake cutoff (gens 1-4, [search.html](search.html)); the winner on VALID was scored once on test people. Two checks pre-registered in its plan.json.

| # | Node | Parent | Change | Bar | Result |
|---|---|---|---|---|---|
| F1 | [3 Dec 1200](2026-12-03-1200-llm-search-winner-calibrated.html) | 1536 | The search loop's best prompt on VALID (title-word variant excluded: titles stay off the site), same Haiku and calibration | 0.001 | Brier failed: +0.0002 [-0.0001, +0.0006]. **Pre-registered AUC per category vs 1536: held**, +0.0100 [+0.0071, +0.0134] (expected +0.010): the search found a prompt that ranks better within categories, but calibration got worse (MCB +0.0003 [+0.0001, +0.0004]) and ate the gain. **Pre-registered vs LightGBM 1110:** AUC per category +0.0019 [-0.0018, +0.0055], level as expected (1536 was -0.0080 below); Brier +0.0005 [+0.0000, +0.0010], level to slightly worse. 0.82 USD (cached) |

## From the literature (links opened and checked)

- Rich self-reports beat demographics for individual prediction (Park et al. 2024, [arXiv 2411.10109](https://arxiv.org/abs/2411.10109): 60.4% demographics vs 72.8% combined). Our demographic and backstory personas agree: worse than the constant.
- Rich personas alone move individual accuracy little (Toubia et al. 2025, [2509.19088](https://arxiv.org/abs/2509.19088): r = 0.20 over 164 outcomes). Expect small gains from text; the bigger lever is combining with a statistical model.
- Raw item history beat a narrative summary in every model cell ([2606.04592](https://arxiv.org/abs/2606.04592), 2026): B1 and B9.
- Blending a model forecast with a stronger baseline beat both (Halawi et al. 2024, [2402.18563](https://arxiv.org/abs/2402.18563): .146 vs .149 crowd, .179 model); isotonic did not help them: A3 is low priority, A5/A7 high.
- An LLM score as the GBDT's starting point or feature beats either alone (LLM-Boost 2025, [2502.02672](https://arxiv.org/abs/2502.02672)): A5, A8.
- Stated probabilities: calibrate in logit space with temperature or Platt ([2410.06707](https://arxiv.org/abs/2410.06707)): our Platt already does this.

## Order and stop rules

Run in this order: A1, A2, A4, B1, A5, A7, B2, then B9, A6, B3, B4, B6, then the rest.
Stop a branch when two children in a row are inconclusive or failed. Stop everything at 40 USD and report.
Whole list: about 15 USD and 4 to 5 hours of wall-clock if run one after another.
