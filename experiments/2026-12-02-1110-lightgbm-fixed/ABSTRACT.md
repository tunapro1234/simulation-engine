We expected LightGBM to score about the same after fixing its sample-dependent feature (category_buyer_share was averaged over everyone in the sample; ffc7d1a measures it on open people), at most 0.002 worse than 0030.
Brier is 0.0829 against 0.0830 (-0.00004 [-0.00011, +0.00002]); category share error improved slightly (-0.0017), top-10% hit rate 0.432.
The hypothesis held: the bug made predictions depend on the sample but barely moved the score. This node replaces 0030 as the LightGBM reference.
