# User-LLM node: design only (omega-gpu, 3 Dec)

User-LLM (Ning et al. 2024, arXiv 2402.13598): a small encoder turns a person's event sequence into embeddings that the LLM reads, through cross-attention or as soft-prompt tokens. The encoder is pretrained on next-event prediction; the LLM is frozen or LoRA-tuned.
Why here: on REES46, browsing helped LightGBM rank (0745 vs 0741: AUC per category +0.126 [+0.064, +0.185]) but hurt Haiku when written as text (0744: Brier +0.0002, AUC per category -0.002 n.s.). An encoder learns from data what a view is worth, so the LLM no longer has to guess.

**Smallest version**
- **Encoder:** one embedding per event = event type (view / cart / purchase) + category (the 20 asked categories + "other") + log price bucket + log time-to-cutoff bucket + a new-session flag. It reads the last 256 events with 2 transformer layers (d = 256, 4 heads); 4 learned queries pool them into **4 soft tokens**, and a linear layer maps each into Qwen3-8B's 4096-dim input space. About 3 M parameters.
- **Reader:** Qwen3-8B frozen, reading the 4 soft tokens in front of the same counts persona and the same 20 questions. P(yes) comes from the yes − no logit, and the percategory-own-rate calibrator is unchanged, as in 0700/0701. A soft prompt, not cross-attention: cross-attention needs new layers inside the LLM, while a soft prompt keeps the local_yesno reading as it is (inputs_embeds).
- **Training, open people only, history only:**
  - Step 1: next-event pretraining (predict the next event's category and type; no LLM, minutes). REES46 splits people by an ID hash, so the open half of *all* REES46 users, outside the 5,000-person sample, can be used. That is tens of thousands of sequences, which is where User-LLM gets its strength.
  - Step 2: train encoder + projector through the frozen 8B on the yes/no loss, packed exactly as 0701.
  - REES46 has only October before the 1 Nov cutoff, so no label window can end before the calibrator's fake cutoff (18 Oct). Step 2 is therefore cross-fitted: 2 folds of open people, and the calibrator is fitted on out-of-fold answers.

**Nodes (one change each)**

| node | data | change | parent | L4 hours |
|---|---|---|---|---|
| R0 | REES46 | Qwen3-8B frozen, store_counts persona, calibrated (needed as a parent: no 8B node on REES46 yet) | 0743 (Haiku → 8B) | 0.5 |
| R1 | REES46 | + 4 encoder tokens from views, carts and purchases | R0 | 1.0 (pretrain 0.1, step 2 0.5, answers 0.4) |
| R1c | REES46 | control: the same encoder fed purchases only | R0 | 1.0 |
| A1 | Amazon | + 4 encoder tokens from the purchase sequence (Amazon has no views) | 0700 | 2.0 (1 cutoff; answers 0.8) |

About 4.5 L4 hours, about 4 USD in all. R0 + R1 alone (the question that matters) is 1.5 h.

**What each comparison says**
- R1 vs R0: the main test.
- R1 vs R1c: whether the gain comes from browsing or only from the encoder path.
- R1 vs 0745 (LightGBM + browsing) and vs 0744 (Haiku reading browsing as text), with gap.py: whether the LLM path reaches the trained model.
- A1 vs 0700: the same path on purchases only, against the frozen 8B that already sees the same counts as text.
- A1 vs 0701 (LoRA, result pending): is an encoder worth more than tuning the reader?

**Why the earlier soft-token nodes failed, and why this differs**
- 0526 was one token made by a linear map from 21 log counts into Qwen3-1.7B, trained on one window. The token carried the person (swap control 0527: top-10% hit rate 28% → 12%), but it ranked no better than the same counts as text once calibrated (0830: 0.093 vs 0.096). It held no information the text did not already have, and its gain was calibration only.
- Here the encoder sees what text carries badly (order, timing, sessions, items viewed but not bought), is pretrained on many more open users than the 2,300 the reader could ever see, and feeds a 5× larger model with 4 tokens instead of 1.
- A1 is the honest repeat of 0526 on Amazon. If it fails while R1 holds, the gain is browsing, not the soft-token path.

**Risks**
- REES46 test has only about 309 positive cells (rate 0.0062): the Brier bar is about 0.0002 and AUC-per-category intervals are about ±0.06. Persistence (0742), LightGBM + browsing (0745) and the Haiku counts persona (0743) all sit at 0.0056.
- So judge first on the search loop's fake cutoff (open people, 18 Oct), not on test. Spend test only if R1 beats R0 there on AUC per category.
- Code: about 100 lines in a new predictor folder (encoder + pretrain + the step-2 loop, with the same packing and block mask as lora_yesno.packed, on embeddings instead of ids). After 12:30, and only if omega-data's behaviour table is the one `data/rees46` already gives (`behaviour` key).
