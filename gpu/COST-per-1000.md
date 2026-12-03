# Cost and time per 1,000 customers (Amazon test-all)

omega-gpu, 3 Dec. Built from existing records only, with no new runs and no API calls. The same numbers are in `COST-per-1000.json`.

**Setup:** open-ecommerce, cutoff 2022-07-01. 2,223 test people × 20 categories; one prediction is "buys in this category in the next 84 days".

**Where the numbers come from:**
- **Brier and AUC per category:** point values from each node's saved predictions (`verification.gap.measures`), unweighted.
- **USD per 1,000:** one API call per person (20 questions) at the token prices billed in `api-cost.jsonl`. Calls average 1,332 input tokens, plus 326–358 output tokens.
- **Token prices (USD per million tokens, input / output):** Haiku 0.10 / 0.50, Sonnet 2 / 10, Opus 4 / 20. The Message Batches API costs half.
- **Prompt caching:** no predictor call used it; 0 of 276k logged calls have cache tokens.
- **GPU:** USD per L4 hour = 0.86, the rate in `numbers_as_text.USD_PER_HOUR`. This is not a billed figure: the spot bill is not in our records.
- **CPU times:** a timed rerun at OMP_NUM_THREADS=1, median of 3 runs.

| method | node | Brier | AUC per cat. | USD per 1,000 scored | wall per 1,000 | one-off (fit) | labels needed |
|---|---|---|---|---|---|---|---|
| constant (base rate) | 0027 | 0.1003 | 0.500 | 0 | ~0 | 0 | base rate only |
| **LightGBM** | 1110 | **0.0830** | 0.770 | 0 | 0.3 CPU s | ~1 CPU s | 2,298 open people |
| simple_logit | 0635 | 0.0848 | 0.708 | 0 | 0.2 CPU s | <1 CPU s | 2,298 open people |
| Haiku, uncalibrated | 1533 | 0.0879 | 0.749 | 0.31 (batch 0.16) | 247 s | 0 | **none** |
| Haiku calibrated | 1536 | 0.0832 | 0.762 | 0.31 (batch 0.16) | 247 s | 0.72 USD | 2,298 open people |
| Sonnet calibrated | 0711 | 0.0827 | 0.766 | 2.96 batch (5.92 not) | 447 s* | 6.80 USD | 2,298 open people |
| **Opus calibrated** | 0722 | **0.0820** | **0.779** | 5.95 batch (11.91 not) | 375 s* | 13.67 USD | 2,298 open people |
| Haiku + Sonnet + Opus ensemble | 0725 | 0.0824 | 0.774 | 9.23 | as its parts | 21.19 USD | 2,298 open people |
| LightGBM + Haiku answer | 1544 | 0.0828 | 0.771 | 0.31 | 247 s | 0.72 USD | 2,298 open people |
| LightGBM + Sonnet answer | 0712 | 0.0827 | 0.773 | 2.96 | 447 s* | 6.80 USD | 2,298 open people |
| LightGBM + Opus answer | 0723 | 0.0823 | 0.779 | 5.95 | 375 s* | 13.67 USD | 2,298 open people |
| Qwen3-1.7B frozen, calibrated (local RTX 3060) | 1549 | 0.0851 | 0.748 | 0 (own GPU) | 421 GPU s | ~16 GPU min | 2,298 open people |
| Qwen3-8B frozen, calibrated (AWS L4) | 0700 | 0.0847 | 0.748 | 0.18 | 759 GPU s | 0.42 USD (~29 GPU min) + ~10 min setup | 2,298 open people |
| **Qwen3-8B + LoRA, calibrated (AWS L4)** | 0701 | **0.0824** | 0.776 | 0.19 | 806 GPU s | 2.95 USD (2.9 L4 h of LoRA training + the open answers); whole run 3.38 USD incl. scoring the 2,223 test people | 2,298 open people at 3 fake cutoffs (2 for training, 1 for the calibrator) |

\* Batch rows: the whole run's wall time spread over its 4,519 calls. Batch turnaround is roughly fixed (tens of minutes per batch), so it does not scale linearly.

The one-off for calibrated LLMs is the same model answering for 2,296 open people at the fake cutoff (2022-04-08); fitting the calibrator itself takes seconds. Wall times for API calls depend on the concurrency used: Haiku's 247 s per 1,000 comes from 1533's live calls.

**Few labels (M2):** each model learns its labels from n open people; history-only inputs still use all of them. Each row is the mean (± sd) over 5 draws, or one draw at n = 500. simple_logit's n = 100 draw 3 uses the fixed rerun 0654. The LLM's one-off is n Haiku calls.

| method | n = 25 Brier | AUC | n = 100 Brier | AUC | n = 500 Brier | AUC | USD per 1,000 | one-off |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.1049 ± 0.0051 | 0.667 ± 0.042 | 0.0927 ± 0.0015 | 0.699 ± 0.011 | 0.0852 | 0.759 | 0 | ~1 CPU s |
| simple_logit | 0.0909 ± 0.0025 | 0.672 ± 0.030 | 0.0870 ± 0.0010 | 0.697 ± 0.010 | 0.0853 | 0.707 | 0 | <1 CPU s |
| **Haiku calibrated** | **0.0849 ± 0.0012** | **0.758 ± 0.004** | **0.0840 ± 0.0005** | **0.760 ± 0.003** | **0.0833** | **0.762** | 0.31 | 0.008 / 0.03 / 0.16 USD |

**Reading:**
- With all 2,298 open people labelled, LightGBM is the cheapest good model: Brier 0.0830 at about 0 USD and a second of CPU.
- Only Opus beats it clearly: −0.0009 [−0.0013, −0.0005] Brier, paired, in PLAN.md D1, at 6 USD per 1,000 with batch. Sonnet is level with it (D2: −0.0003, n.s.). LightGBM + the Opus answer gains −0.0006 (D4) at the same API cost.
- With 25–100 labelled people, calibrated Haiku clearly beats both trained models (Brier 0.0849 vs 0.0909 and 0.1049 at n = 25) for 0.31 USD per 1,000, or 0.16 with batch. This is the product case.
- The frozen open-weights 8B costs less per 1,000 than Haiku (0.18 vs 0.31 USD) but ranks no better than the 1.7B, and worse than Haiku.
- After the LoRA fine-tune (0701), the same 8B beats LightGBM: −0.0006 [−0.0010, −0.0002] Brier and +0.0065 AUC per category, paired. It also beats Haiku (−0.0009) and comes within +0.0003 of Opus. That costs 0.19 USD per 1,000 scored and about 3 USD once for training, against Opus's 5.95 per 1,000. Unlike the LLM rows, it needs the full set of labels.
