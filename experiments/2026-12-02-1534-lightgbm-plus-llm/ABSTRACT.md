We expected Haiku's answer (history summary persona), added as one more LightGBM feature, to lower LightGBM's Brier by about 0.001, at the bar, because the LLM sees the same history the trees see.
It changed nothing: Brier 0.0830 against 0.0829 (+0.0000 [-0.0001, +0.0002] against 1110); the hypothesis failed.
The trees did use the feature (6% of the total gain, about as much as category_buyer_share), so the LLM's answer is a reworded copy of the purchase counts, not new information. No new API cost: training used 1530's open answers and test used 0941's.
This is the key no of the push so far: with this persona, Haiku adds nothing LightGBM does not know; the blend (1535) and a persona with information the counts lack (titles, B5) are the remaining ways to show otherwise.
