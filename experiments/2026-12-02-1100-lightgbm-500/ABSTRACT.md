We expected LightGBM to score exactly as in its full-test parent on the 500 test people the Haiku and Sonnet nodes use, since it is trained on open people only; this node records that number.
Brier is 0.0816 with a top-10% hit rate of 0.458 (base 0.114); against the parent on the same people the difference is +0.00004 [-0.00015, +0.00022], so the runs are not bit-for-bit identical but equal for any purpose here.
The hypothesis held. The best LLM node on these people (calibrated Sonnet, 0.0870, top-10% 0.393) is still well behind on both counts.
Made with the sample-dependent category_buyer_share feature (fixed in ffc7d1a); see the fixed node 1111 (Brier 0.0816).
