# Model training cutoffs against our data (3 Dec 2026)

Every LLM we have scored was trained after our data windows and after both datasets were public. So an LLM may have seen
the raw rows, or papers and notebooks built on them. Nothing so far rules memorization out. The memorization probe (PLAN rule 6)
has not run yet; it is the first planned item of every plane.

## The LLMs we scored

Scored runs = experiment folders with a result.json, on test people.

| Model | Stated training cutoff | Source | Scored runs (Amazon 2022 / REES46 1 Nov / REES46 15 Nov) |
|---|---|---|---|
| claude-haiku-5-5 | training data Jun 2026, reliable knowledge Jun 2026 | [models overview](https://platform.claude.com/docs/en/about-claude/models/overview), [help center](https://support.claude.com/en/articles/8114494-how-up-to-date-is-claudes-training-data) | 59 (5 by claude -p, 54 by API) / 6 / 2 |
| claude-sonnet-5-5 | training data Jun 2026, reliable knowledge Jun 2026 | same two pages | 9 / 0 / 0 |
| claude-opus-5-5 | training data Jun 2026, reliable knowledge Jun 2026 | same two pages | 13 / 0 / 0 |
| Qwen/Qwen3-1.7B-Base | not stated. The weights are from before the Qwen3 report (arXiv v1, 14 May 2025) | [Qwen3 report](https://arxiv.org/abs/2505.09388), [model card](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | 7 / 0 / 0 |
| Qwen/Qwen3-8B-Base | not stated. Same as 1.7B | [Qwen3 report](https://arxiv.org/abs/2505.09388), [model card](https://huggingface.co/Qwen/Qwen3-8B-Base) | 2 / 0 / 0 (0700, 0701; 0702 never ran) |

The 2 ensemble runs (Haiku + Sonnet + Opus) count once under each of the three models.
The event encoder (0703), LightGBM, simple_logit, persistence and constant runs use no LLM.

## Our data windows and when each dataset became public

| Dataset | History the model sees | Target window | Public since | Source |
|---|---|---|---|---|
| Open E-Commerce 1.0 (Amazon) | 2018 to 30 Jun 2022 | 84 days from 1 Jul 2022 | 2024 (Scientific Data 11, 491). The data itself was collected Nov 2022 - Mar 2023 | [Berke et al. 2024](https://doi.org/10.1038/s41597-024-03329-6), [Harvard Dataverse](https://doi.org/10.7910/DVN/YGLYDY) |
| REES46 multi-category store, cutoff 1 Nov 2019 | Oct 2019 | 1-14 Nov 2019 | by 2020 at the latest (a 2020 IEEE paper is built on it). The Kaggle page shows no date to a script | [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store), [IEEE 2020](https://ieeexplore.ieee.org/document/9238344) |
| REES46, cutoff 15 Nov 2019 | 1 Oct - 14 Nov 2019 | 15-28 Nov 2019 | same | same |
| KuaiRand-Pure (retention, planned) | 9 Apr - 30 Apr 2022 | 1-8 May 2022 (random exposures) | Aug 2022 (arXiv v1 18 Aug 2022, CIKM 2022) | [Gao et al.](https://arxiv.org/abs/2208.08696) |
| KuaiRec small matrix (insight, planned) | 4 Jul - 21 Aug 2020 | 22 Aug - 5 Sep 2020 | Feb 2022 (arXiv v1 22 Feb 2022, CIKM 2022) | [Gao et al.](https://arxiv.org/abs/2202.10842) |

Gap between the end of the target window and the LLM cutoff: about 4 years for Amazon and about 6.5 years for REES46.
For Qwen3 the gap is at least 2.5 and 5 years.
The planned Kuai planes are the same: both datasets were public about 4 years before the Claude 5.5 cutoff (Jun 2026).

## LOOKS: how often each test set has been used

One look = one scored run on that test set's people. test-500 and test-100 draw from the same fixed test people as test-all.
Comparing saved predictions with gap.py, or running search trials on open people, is not a look.
Each new look makes the best result on that test set a little more optimistic. Read a "beats" result against the number of looks
before it. Counted by `verification/looks.py`, which writes [LOOKS.json](LOOKS.json). Rerun it after each new result.

| Test set | Looks | With an LLM | By sample | First, last |
|---|---|---|---|---|
| Amazon x cutoff 2022-07-01 | 134 | 86 | test-all 118, test-500 15, test-100 1 | 2 Dec 0027, 3 Dec 1408 |
| REES46 x cutoff 2019-11-01 | 12 | 6 | test-all 12 | 3 Dec 0740, 3 Dec 1413 |
| REES46 x cutoff 2019-11-15 | 4 | 2 | test-all 4 | 3 Dec 0748, 3 Dec 0751 |
| Amazon x cutoff 2022-09-23 (planned, Sales' next paid node) | 0 | 0 | - | - |
| KuaiRand-Pure x cutoff 2022-05-01 (planned, retention) | 0 | 0 | - | - |
| KuaiRec x cutoff 2020-08-22 (planned, insight) | 0 | 0 | - | - |

The two REES46 test sets are chosen by the same rule from the events before each fake cutoff: 2,486 and 2,463 people. They overlap,
but the overlap is not counted here, so a REES46 test person has been looked at 4, 12 or 16 times.
