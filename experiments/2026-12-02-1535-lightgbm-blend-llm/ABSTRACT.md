We expected a blend in logit space, w x LightGBM + (1 - w) x Platt-calibrated Haiku (history summary), to beat LightGBM by 0.001 to 0.002, because on 500 open people at the fake cutoff the blend had beaten both parts with w = 0.45.
On all 2,298 open people the fit put w = 0.8 on LightGBM, and on test the blend scored 0.0829, the same as LightGBM (-0.0001 [-0.0002, +0.0001] against 1110); the hypothesis failed.
The 500-person check overstated the LLM's share because its out-of-fold LightGBM was trained on only 400 people; with full training data the trees already hold what the LLM knows. No new API cost.
Together with 1534 this says Haiku with the history summary adds nothing to LightGBM; the remaining chance is a persona that carries information the counts lack.
