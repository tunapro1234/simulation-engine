# User-LLM node: design only (omega-gpu, 3 Dec; revised after reading the full paper)

Source: Ning, Liu et al., "User-LLM: Efficient LLM Contextualization with User Embeddings", arXiv 2402.13598 v2 (9 Sep 2024), 15 pages; section, table and figure numbers below are from that version.
Why here: on REES46, browsing helped LightGBM rank (0745 vs 0741: AUC per category +0.126 [+0.064, +0.185]) but did not help Haiku when written as text (0744: Brier +0.0002, AUC per category -0.002 n.s.). An encoder learns from data what a view is worth, so the LLM no longer has to guess.

**What the paper does (and what we take)**
- **Encoder (§3.2, §4.2, App. C):** an autoregressive (causal) transformer, 6 layers, d = 128, 8 heads. Each event is embedded per feature; the feature embeddings are concatenated and projected to d ("early fusion"). The encoder outputs one embedding per event. It beat a dual encoder in every cell of Table 9. Inputs were 50 items, with 100 and 200 in Table 12, where User-LLM stays flat (R@1 0.055 / 0.055 / 0.055).
- **Pretraining (§3.3):** next-event prediction, with a cross-entropy per feature at every position, averaged over features. A pretrained encoder beats a random one (Table 6/9: Amazon next-item R@1 0.037 vs 0.023), most on the sparse Amazon data. Hyperparameters (Table 7, App. B):
  - pretraining: lr 1e-4, weight decay 0.1, batch 12.8k–32k sequences, 7k–10k steps;
  - fine-tuning: lr 1e-3, cosine decay, 10% warmup.
- **Integration:** Flamingo-style cross-attention after the LLM's self-attention layers (eq. 1–3), optionally gated by tanh(α), with α starting at 0 (eq. 4). The converged gates are largest in the upper layers (Fig. 4).
  - **Soft prompt vs cross-attention (Table 11):** with full fine-tuning the two are close (MovieLens next-item R@1 0.051 vs 0.055). With the LLM frozen ("Enc"), the soft prompt collapses: MovieLens next-item 0.0047 vs 0.050, Amazon 0.003 vs 0.028, Google favourite category 0.694 vs 0.844.
  - **Our change:** we use cross-attention, not the soft prompt of my first draft.
- **Frozen LLM vs LoRA vs full (Table 3, 12):**
  - Encoder + projection tuned with the LLM frozen ("Enc") nearly matches full fine-tuning (MovieLens next-item R@1 0.050 vs 0.055) and LoRA rank 8 (0.051).
  - At sequence length 200, the frozen User-LLM (0.053) beats a LoRA-tuned text prompt (0.015).
- **Perceiver (Table 5):** compressing 50 event embeddings to 16 tokens loses almost nothing (0.054 vs 0.055). That matters only for context length, so we skip it.
- **Embeddings plus short text (Table 8/10):** 50 events as embeddings plus the 10 latest as text beats either alone (MovieLens R@1 0.059 vs 0.055 and 0.049). Our counts persona plays the text part.
- **Limits:**
  - The LLM is PaLM-2 XXS, a small model.
  - The tasks are next-item recall, favourite category (the most frequent one in the history) and review ROUGE. There are no calibrated probabilities.
  - The text baseline is also fine-tuned, and non-LLM user models are out of scope (§2.4).
  - Gains are mixed: Google next-item −8.8%, MovieLens favourite genre 0%; the 16.33% headline is Google favourite category.
  - So the paper says nothing about beating a trained ranker like LightGBM; R1 vs 0745 tests exactly that.

**Smallest version**
- **Encoder:** the paper's (6 layers, d 128, 8 heads, causal). Event features: type (view / cart / purchase), category (the 20 asked categories + other), log-price bucket, log time-to-cutoff bucket and a new-session flag. It reads the last 200 events. About 1.2 M parameters.
- **Integration:** gated cross-attention blocks after the top 8 of Qwen3-8B's 36 layers (Fig. 4: the upper layers use the encoder). Each block has 8 heads × 64: the query comes from the 4096-dim LLM state, and the keys and values come from the 128-dim event embeddings. That is about 4 M parameters a block, 34 M in all.
  - α starts at 0, so the untrained node equals its parent exactly.
  - The gradient flows only through the top 8 layers.
  - The LLM stays frozen ("Enc"). The same counts persona, the same yes/no reading (yes − no logit) and the same percategory-own-rate calibrator are used as in 0700/0701.
- **Training, open people only, history only:**
  - Step 1: next-event pretraining (§3.3) on the open half of all REES46 users. The split is by an ID hash, so users outside the 5,000-person sample count too: tens of thousands of sequences, with no LLM, in minutes.
  - Step 2: the encoder and cross-attention are trained on the yes/no loss through the frozen 8B, packed as in 0701, with lr 1e-3, cosine decay and 10% warmup.
  - REES46 has only October before the 1 Nov cutoff, so step 2 is cross-fitted on 2 folds of open people, and the calibrator is fitted on out-of-fold answers.

**Nodes (one change each)**

| node | data | change | parent | L4 hours |
|---|---|---|---|---|
| R0 | REES46 | Qwen3-8B frozen, store_counts persona, calibrated (needed as a parent: no 8B node on REES46 yet) | 0743 (Haiku → 8B) | 0.5 |
| R1 | REES46 | + gated cross-attention to the encoder over views, carts and purchases | R0 | 1.0 (pretrain 0.1, step 2 0.5, answers 0.4) |
| R1c | REES46 | control: the same encoder fed purchases only | R0 | 1.0 |
| A1 | Amazon | + the same, on the purchase sequence (Amazon has no views) | 0700 | 2.0 (1 cutoff; answers 0.8) |

About 4.5 L4 hours and 4 USD in all; R0 + R1 alone, the question that matters, is 1.5 h.

**What each comparison says**
- R1 vs R0: the main test. The learned gates α show whether the 8B uses the encoder at all.
- R1 vs R1c: does any gain come from browsing, or only from the encoder path?
- R1 vs 0745 (LightGBM + browsing) and vs 0744 (Haiku reading browsing as text), with gap.py: does the LLM path reach the trained model?
- A1 vs 0700: the same path on purchases only, against the frozen 8B that already sees the counts as text.
- A1 vs 0701 (LoRA: 0.0824, -0.0023 vs 0700, AUC per category +0.028; beats LightGBM 1110 by -0.0006): is an encoder worth more than tuning the reader? This is the paper's Table 12 question, on our task, and 0701 sets a high bar.

**Why the earlier soft-token node failed, and why this differs**
- 0526 was a frozen Qwen3-1.7B reading one soft token: a linear map from 21 log counts, with no pretraining and no text persona.
- That is the paper's weakest cell: a soft prompt into a frozen LLM, with only a projection trained (Table 11: MovieLens next-item R@1 0.0025–0.0047 vs 0.050 for cross-attention).
- The token carried the person (swap control 0527: top-10% hit rate 28% → 12%). But calibrated, it ranked no better than the same counts as text (0830: 0.093 vs 0.096). It held nothing the text did not.
- R1 differs on every point the paper found mattered:
  - cross-attention, not a soft prompt;
  - a pretrained sequence encoder;
  - the text persona kept alongside (Table 8);
  - inputs the text carries badly: order, timing, sessions, and items viewed but not bought.

**Risks**
- REES46 test has only about 309 positive cells (rate 0.0062), so the Brier bar is about 0.0002 and the AUC-per-category intervals are about ±0.06. Persistence (0742), LightGBM + browsing (0745) and the Haiku counts persona (0743) all sit at 0.0056.
- So judge first on the search loop's fake cutoff (open people, 18 Oct). Spend test only if R1 beats R0 there on AUC per category.
- Gated cross-attention needs forward hooks on the top 8 Qwen3 layers; the persona KV cache stays per person, as now.
- Code: about 150 lines in a new predictor folder (encoder, pretraining, hooks and the step-2 loop, reusing lora_yesno.packed). After 12:30, and only if omega-data's behaviour table is the one `data/rees46` already gives (`behaviour` key).
