We expected LightGBM on purchase history to beat the one shared rate, because people re-buy the categories they bought before.
On all 2,223 test people Brier fell from 0.100 to 0.083, so the hypothesis (at least 0.010 lower) held.
This is the bar the LLM and base-model methods now have to reach.
Made with the sample-dependent category_buyer_share feature (fixed in ffc7d1a); see the fixed node 1110 (Brier 0.0829).
